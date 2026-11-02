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

class LGGPUNativeGroupLoop : public FunctionPass {
public:
  static char ID;
  LGGPUNativeGroupLoop() : FunctionPass(ID) {}

  bool runOnFunction(Function &F) override {
    // Only the native OpenCL entry has a geometry record to step through.
    if (F.isDeclaration() || !F.hasFnAttribute("lggpu-opencl-geometry-base"))
      return false;
    if (F.hasFnAttribute("lggpu-opencl-group-loop"))
      return false;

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
    Value *Next = B.CreateAdd(Group, B.getInt32(1), "groups.next");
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
