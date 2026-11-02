//===-- LGGPUNativeGroupLoop.cpp - one dispatch covers many work-groups ---===//
//
// The launcher submits one KCD packet per work-group, and a packet costs
// 131-239 us of round-trip latency while the wave itself runs for about 13 us
// (2026-11-01 measurements, journal/lg200/lacm-vs-native-20261101.md). Throughput
// is therefore fixed by "32 work-items per submission", not by the GPU.
//
// Give the shader the loop instead: the launcher keeps sending one dispatch,
// reports the number of work-groups in the geometry record it already writes,
// and the same wave visits every group in turn. Only the work-group offsets
// move: every other record field (global size, local size, work_dim) is
// identical for all groups of one launch, so `global_id` recomputed from
// `group_offset + g` is exactly the id a per-group dispatch produced.
//
// The loop is emitted for every native kernel and runs once when the record
// says one group, so a launcher that still submits per group is unaffected.
//
//===----------------------------------------------------------------------===//

#include "LGGPU.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicsLGGPU.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Support/CommandLine.h"

using namespace llvm;

namespace {

// Geometry record slots; keep in sync with the Words[] table in
// LGGPUISelDAGToDAG.cpp and with the 100-byte v5 record in lggpu_native.h.
enum {
  SlotGroupOffsetX = 6,
  SlotGroupOffsetY = 7,
  SlotGroupOffsetZ = 8,
  SlotNumGroupsX = 15,
  // word 84 carries work_dim in its low byte and the number of work-groups
  // this submission carries in bits 8..23; the frontend fills both per launch.
  SlotPackedGeometry = 22,
  SlotWorkDim = 18,
};


// Move pure instructions of the loop body into the preheader. Only the block
// that used to be the entry is considered: it dominates the whole region, so
// its instructions execute once per dispatch either way, and moving them up
// cannot introduce a value that is undefined on some path.
static void HoistLoopInvariants(BasicBlock &Body, BasicBlock *Preheader) {
  bool Changed = true;
  while (Changed) {
    Changed = false;
    for (Instruction &I : make_early_inc_range(Body)) {
      if (isa<PHINode>(I) || I.isTerminator() || isa<AllocaInst>(I))
        continue;
      // A call that may write memory (a store builtin, a fence) has to stay
      // where it is; so does anything that reads memory the loop just wrote.
      // The lane number is per-wave state: it is constant for every group in
      // this loop, so reading it once before the loop is both cheaper (the
      // lane -> lane % wg / wg expansion costs about forty instructions, the
      // ISA has no integer divide) and more faithful than re-reading it inside
      // a possibly narrowed mask. Every other side-effecting instruction stays.
      if (auto *Call = dyn_cast<CallInst>(&I))
        if (Function *Callee = Call->getCalledFunction())
          if (Callee->getIntrinsicID() == Intrinsic::lggpu_thread_id) {
            I.moveBefore(Preheader->getTerminator());
            Changed = true;
            continue;
          }
      if (I.mayHaveSideEffects() || I.mayReadFromMemory())
        continue;
      // The group-offset reads are the one thing in this block that does vary
      // with the loop counter; they are rewritten below, and their consumer
      // names the loop index, so they must stay in the body.
      if (auto *Call = dyn_cast<CallInst>(&I))
        if (Function *Callee = Call->getCalledFunction())
          if (Callee->getIntrinsicID() == Intrinsic::lggpu_opencl_geometry)
            continue;
      bool Invariant = true;
      for (Value *Operand : I.operands()) {
        auto *OperandInst = dyn_cast<Instruction>(Operand);
        if (!OperandInst)
          continue; // argument or constant
        if (OperandInst->getParent() != Preheader) {
          Invariant = false;
          break;
        }
      }
      if (!Invariant)
        continue;
      I.moveBefore(Preheader->getTerminator());
      Changed = true;
    }
  }
}


// How many work-groups one iteration of the fast path covers. Four is sized by
// the completion CHECK: each one drains the wave's memory pipeline, so a body
// with four independent loads amortises that drain over four groups while the
// unrolled block stays small enough to keep in the instruction cache.
// Off by default: inlining four groups does produce one block with four loads,
// but the fence pass still emits one CHECK per load, because the store of each
// group sits between two loads and a store ends a load run. Making that pay off
// needs the loads batched ahead of the stores, which requires proving the
// buffers do not alias (journal section 78). Keep the code so the measurement
// can be repeated with -lggpu-native-group-unroll=4 once that exists.
static llvm::cl::opt<unsigned> GroupUnroll(
    "lggpu-native-group-unroll",
    llvm::cl::desc("Work-groups inlined per iteration of the native group loop"),
    llvm::cl::init(0));

// Move every store in the block behind every load, when alias analysis says no
// store can be seen by a later load.
//
// This is what makes the inlined groups pay: LGGPUFlatLoadFence fuses a run of
// flat loads into one completion CHECK, but a store ends the run, so the shape
// "load, check, store, load, check, store" costs one drain per group. With the
// loads adjacent, the late-fence scan reaches over the pure address arithmetic
// and drains once for the whole batch.
static bool BatchLoadsBeforeStores(BasicBlock &Block, AAResults &AA,
                                  bool AssumeDisjoint) {
  SmallVector<LoadInst *, 8> Loads;
  SmallVector<StoreInst *, 8> Stores;
  for (Instruction &I : Block) {
    if (auto *L = dyn_cast<LoadInst>(&I))
      Loads.push_back(L);
    else if (auto *S = dyn_cast<StoreInst>(&I))
      Stores.push_back(S);
  }
  if (Loads.size() < 2 || Stores.empty())
    return false;
  // Already batched?
  if (Loads.back()->comesBefore(Stores.front()))
    return true;
  for (StoreInst *S : Stores) {
    MemoryLocation StoreLoc = MemoryLocation::get(S);
    for (LoadInst *L : Loads) {
      if (!S->comesBefore(L))
        continue; // this load is already ahead of the store
      MemoryLocation LoadLoc = MemoryLocation::get(L);
      if (!AssumeDisjoint && !AA.isNoAlias(StoreLoc, LoadLoc))
        return false;
    }
  }
  Instruction *Terminator = Block.getTerminator();
  for (StoreInst *S : Stores)
    S->moveBefore(Terminator);
  return true;
}

// Rewrite the loop so a whole K-group body runs in one block.
//
//   head:  if (index + K <= count) -> fast else -> body
//   fast:  <K inlined bodies>; -> latch (step K)
//   body:  <original body>;    -> latch (step 1)
//
// Only a single-block body is inlined: with a branch inside it the copies would
// land in different blocks and the fence fusion this is for would not happen
// anyway.
static void UnrollGroupBody(Function &F, BasicBlock &Body, BasicBlock &Preheader,
                            Instruction *GroupOffset, BasicBlock *Header,
                            BasicBlock *Latch, PHINode *Group, PHINode *Step,
                            Value *Groups, Value *BatchAllowed, AAResults &AA) {
  const unsigned K = GroupUnroll;
  if (K < 2)
    return;
  Instruction *BodyEnd = Body.getTerminator();
  if (!BodyEnd || BodyEnd->getNumSuccessors() != 1 ||
      BodyEnd->getSuccessor(0) != Latch)
    return; // the body branches somewhere else; leave the shape alone
  for (BasicBlock *Pred : predecessors(Latch))
    if (Pred != &Body)
      return; // several paths into the latch: leave the shape alone
  // A huge body would turn into K huge bodies; the win is latency, not width.
  unsigned Size = 0;
  for (Instruction &I : Body)
    if (!I.isTerminator())
      ++Size;
  if (Size > 40)
    return;

  LLVMContext &C = F.getContext();
  Type *I32 = Type::getInt32Ty(C);
  BasicBlock *Fast = BasicBlock::Create(C, "groups.fast", Latch->getParent(),
                                        Latch);

  IRBuilder<> H(Header->getTerminator());
  Value *PlusK = H.CreateAdd(Group, H.getInt32(K), "groups.next.k");
  Value *Fits = H.CreateICmpULE(PlusK, Groups, "groups.fits");
  // The batched path moves every store behind every load, which is only sound
  // when no later load can observe an earlier store. Alias analysis cannot see
  // that from two generic pointers; the driver proves it per dispatch and
  // publishes the answer in bit 24 of the packed geometry word. Take the fast
  // path only when it says so.
  if (!BatchAllowed)
    return; // nothing proved this dispatch disjoint: keep the plain loop
  Fits = H.CreateAnd(Fits, BatchAllowed, "groups.batch.fits");

  IRBuilder<> B(Fast);
  DenseMap<Value *, Value *> VMap;
  for (unsigned J = 0; J < K; ++J) {
    Value *Index = J ? B.CreateAdd(Group, B.getInt32(J), "groups.index.fast") : Group;
    for (Instruction &I : Body) {
      if (I.isTerminator())
        continue;
      if (&I == GroupOffset) {
        Value *Copy = B.CreateAdd(I.getOperand(0), Index, "groups.offset.fast");
        VMap[&I] = Copy;
        continue;
      }
      Instruction *Copy = I.clone();
      for (Use &Op : Copy->operands()) {
        auto It = VMap.find(Op.get());
        if (It != VMap.end())
          Op.set(It->second);
      }
      B.Insert(Copy);
      VMap[&I] = Copy;
    }
  }
  B.CreateBr(Latch);
  Step->addIncoming(H.getInt32(K), Fast);
  BatchLoadsBeforeStores(*Fast, AA, true);

  // Header now chooses the fast path, and the body is the scalar tail.
  Header->getTerminator()->eraseFromParent();
  IRBuilder<> H2(Header);
  H2.CreateCondBr(Fits, Fast, &Body);
  (void)Preheader;
}


class LGGPUNativeGroupLoop : public FunctionPass {
public:
  static char ID;
  LGGPUNativeGroupLoop() : FunctionPass(ID) {}
  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<AAResultsWrapperPass>();
  }

  bool runOnFunction(Function &F) override {
    // Only the native OpenCL entry has a geometry record to step through.
    if (F.isDeclaration() || !F.hasFnAttribute("lggpu-opencl-geometry-base"))
      return false;
    if (F.hasFnAttribute("lggpu-opencl-group-loop"))
      return false;

    Instruction *GroupOffset = nullptr;
    SmallVector<CallInst *, 8> Geometry;
    for (Instruction &I : instructions(F))
      if (auto *Call = dyn_cast<CallInst>(&I))
        if (Function *Callee = Call->getCalledFunction())
          if (Callee->getIntrinsicID() == Intrinsic::lggpu_opencl_geometry)
            Geometry.push_back(Call);
    if (Geometry.empty())
      return false;

    LLVMContext &C = F.getContext();
    Type *I32 = Type::getInt32Ty(C);
    // The geometry intrinsic is not overloaded: passing a type list here
    // trips the name builder's arity assertion.
    Function *Geom = Intrinsic::getOrInsertDeclaration(
        F.getParent(), Intrinsic::lggpu_opencl_geometry);

    BasicBlock *OldEntry = &F.getEntryBlock();
    BasicBlock *Preheader = BasicBlock::Create(C, "groups.entry", &F, OldEntry);
    BasicBlock *Header = BasicBlock::Create(C, "groups.head", &F, OldEntry);
    BasicBlock *Latch = BasicBlock::Create(C, "groups.latch", &F, OldEntry);
    BasicBlock *Exit = BasicBlock::Create(C, "groups.exit", &F, OldEntry);

    IRBuilder<> B(Preheader);
    // The loop bound is the group count of THIS submission, not the API grid:
    // rusticl splits a large grid into submissions of max_grid_size groups and
    // the shader must stop at the end of its own chunk. The packed word keeps
    // get_num_groups() reporting the API grid, which the CTS exercises.
    Value *Packed =
        B.CreateCall(Geom, {B.getInt32(SlotPackedGeometry)}, "groups.geometry");
    Value *ChunkField = B.CreateAnd(
        B.CreateLShr(Packed, B.getInt32(8), "groups.chunk.shift"),
        B.getInt32(0xffff), "groups.chunk");
    Value *ChunkEmpty =
        B.CreateICmpEQ(ChunkField, B.getInt32(0), "groups.chunk.empty");
    Value *Groups = B.CreateSelect(ChunkEmpty, B.getInt32(1), ChunkField,
                                   "groups.count");
    B.CreateBr(Header);

    B.SetInsertPoint(Header);
    PHINode *Group = B.CreatePHI(I32, 2, "groups.index");
    Group->addIncoming(B.getInt32(0), Preheader);
    B.CreateBr(OldEntry);

    // Every return leaves the body and moves on to the next work-group.
    SmallVector<ReturnInst *, 4> Returns;
    for (BasicBlock &BB : F) {
      // The loop blocks above are still empty at this point.
      Instruction *Terminator = BB.getTerminator();
      if (auto *Ret = Terminator ? dyn_cast<ReturnInst>(Terminator) : nullptr)
        Returns.push_back(Ret);
    }
    for (ReturnInst *Ret : Returns) {
      IRBuilder<> R(Ret);
      R.CreateBr(Latch);
      Ret->eraseFromParent();
    }

    // The record is written once per dispatch, so every field except the group
    // offsets is loop invariant. The intrinsic is not speculatable, so nothing
    // hoists these reads out of the new loop, and each one costs a flat-load
    // completion CHECK (~1.9 us measured per load in a 32-lane wave).
    // Kernel argument reads go the same way: the record is host-written and
    // read-only for the whole dispatch, so one read in the preheader serves
    // every work-group (journal section 60).
    SmallVector<CallInst *, 8> Kernargs;
    for (Instruction &I : instructions(F)) {
      auto *Call = dyn_cast<CallInst>(&I);
      if (!Call)
        continue;
      Function *Callee = Call->getCalledFunction();
      if (Callee && Callee->getIntrinsicID() == Intrinsic::lggpu_opencl_kernarg)
        Kernargs.push_back(Call);
    }
    for (CallInst *Call : Kernargs)
      Call->moveBefore(Preheader->getTerminator());

    for (CallInst *Call : Geometry) {
      unsigned Slot = cast<ConstantInt>(Call->getArgOperand(0))->getZExtValue();
      // The x offset is the base this dispatch starts from, constant for the
      // whole chunk; only its consumers change (see the rewrite below). y and z
      // stay because the launcher refuses grids that would need them.
      if (Slot == SlotGroupOffsetY || Slot == SlotGroupOffsetZ)
        continue;
      Call->moveBefore(Preheader->getTerminator());
    }

    // Everything the record reads feed is invariant too, and the body block is
    // the old entry block, so the whole index computation would be re-executed
    // for every work-group. That computation is not cheap: `local_id` is
    // `thread_id % local_size` and the ISA has no integer divide, so the
    // lowering expands it into a trial-subtraction chain of about forty
    // instructions (journal section 77). Hoist pure instructions out of the
    // body until nothing moves: the lane number, its remainder and quotient
    // then cost one expansion per dispatch instead of one per work-group.
    B.SetInsertPoint(Latch);
    // One is the plain loop; the unrolled fast path (below) makes it K.
    PHINode *Step = B.CreatePHI(I32, 2, "groups.step");
    Step->addIncoming(B.getInt32(1), OldEntry);
    Value *Next = B.CreateAdd(Group, Step, "groups.next");
    Group->addIncoming(Next, Latch);
    B.CreateCondBr(B.CreateICmpULT(Next, Groups), Header, Exit);

    B.SetInsertPoint(Exit);
    B.CreateRetVoid();

    // A work-group offset becomes `record + index`; the existing lowering has
    // already turned it into `group_id * local_size + local_id`, so group g
    // computes exactly the ids a per-group dispatch would have produced.
    for (CallInst *Call : Geometry) {
      auto *Slot = dyn_cast<ConstantInt>(Call->getArgOperand(0));
      if (!Slot)
        continue;
      uint64_t Index = Slot->getZExtValue();
      // Only x varies: the launcher refuses grid[1] or grid[2] other than one,
      // and adding the loop index to y/z would hand a kernel that reads
      // get_group_id(1) an address that was never in the launch.
      if (Index != SlotGroupOffsetX)
        continue;
      // The read now lives in the preheader while the index is a loop value, so
      // the add belongs at the top of the body: it dominates every use there.
      IRBuilder<> R(&*OldEntry->getFirstInsertionPt());
      Value *Offset = R.CreateAdd(Call, Group, "groups.offset");
      GroupOffset = cast<Instruction>(Offset);
      Call->replaceAllUsesWith(Offset);
      // The add itself was rewritten into a self-reference; point it back at
      // the record read so the loop index is the only varying operand.
      cast<Instruction>(Offset)->setOperand(0, Call);
    }

    // The packed word above shares its storage with work_dim, so mask every
    // work_dim read back down to the low byte the frontend writes.
    for (CallInst *Call : Geometry) {
      auto *Slot = dyn_cast<ConstantInt>(Call->getArgOperand(0));
      if (!Slot || Slot->getZExtValue() != SlotWorkDim)
        continue;
      IRBuilder<> R(Call->getNextNode());
      Value *Dim = R.CreateAnd(Call, R.getInt32(0xff), "groups.workdim");
      Call->replaceAllUsesWith(Dim);
      cast<Instruction>(Dim)->setOperand(0, Call);
    }

    // Do this last: the rewrites above are what makes the group index reach
    // the address computation, so anything hoisted before them would look
    // invariant while it is not. Whatever is still pure after the rewrites --
    // the lane number and the remainder/quotient the lowering derives from it
    // -- then moves to the preheader once per dispatch instead of per group.
    HoistLoopInvariants(*OldEntry, Preheader);

    // One work-group per iteration leaves the wave waiting: a flat load costs
    // its full latency because nothing else is in flight, and the completion
    // CHECK that follows can only drain what has been issued. Inline several
    // groups into one basic block so the machine scheduler can issue their
    // loads back to back; LGGPUFlatLoadFence then fuses them into one CHECK
    // (it already fuses independent loads within a block), which is where the
    // latency hiding comes from. The tail keeps the plain loop, so the unrolled
    // path only runs when a whole K-group body fits.
    if (GroupOffset) {
      IRBuilder<> F2(Preheader->getTerminator());
      // i1, so it can be and-ed with the "a whole K-group body fits" compare.
      Value *BatchBit = F2.CreateAnd(
          F2.CreateLShr(Packed, F2.getInt32(24), "groups.batch.shift"),
          F2.getInt32(1), "groups.batch.bit");
      Value *BatchAllowed = F2.CreateICmpNE(BatchBit, F2.getInt32(0),
                                           "groups.batch.allowed");
      UnrollGroupBody(F, *OldEntry, *Preheader, GroupOffset, Header, Latch,
                      Group, Step, Groups, BatchAllowed,
                      getAnalysis<AAResultsWrapperPass>().getAAResults());
    }
    HoistLoopInvariants(*OldEntry, Preheader);

    F.addFnAttr("lggpu-opencl-group-loop");
    return true;
  }
};
} // namespace

char LGGPUNativeGroupLoop::ID = 0;
INITIALIZE_PASS(LGGPUNativeGroupLoop, "lggpu-native-group-loop",
                "LGGPU native OpenCL work-group loop", false, false)

FunctionPass *llvm::createLGGPUNativeGroupLoopPass() {
  return new LGGPUNativeGroupLoop();
}
