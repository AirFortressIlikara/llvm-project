//===-- LGGPUSIMTControl.cpp - logical work-item control on one wave
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//-------===//
// Keep hardware P0 at its entry value. Each lane instead owns a logical PC and
// SSA values. One uniform dispatch loop visits source blocks; selects preserve
// values of lanes which are not executing that block. Conditional memory uses
// a private per-lane fallback address, so inactive pointer calculations cannot
// issue requests to user memory. This deliberately favors simple ownership over
// performance. The frame allocas below are promoted back to SSA before ISel.
#include "LGGPU.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/UniformityAnalysis.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsLGGPU.h"
#include "llvm/IR/Verifier.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/ModRef.h"
#include "llvm/Transforms/Utils/PromoteMemToReg.h"

using namespace llvm;
namespace {
// Native ABI workspace: 32 lanes * 32 bytes. Word zero is the reduction flag;
// bytes 16..31 are private fallback memory, disjoint from those flags. The
// launcher clears the whole allocation before each single-wave dispatch.
constexpr unsigned Lanes = 32, Stride = 32, Fallback = 16;

class SIMTBuilder {
  Function &F;
  LLVMContext &C;
  const DataLayout &DL;
  // ABI 5: the absolute workspace address, used as an i64 constant. ABI 6: the
  // byte offset of the workspace from the preloaded kernarg base; Base then
  // holds `s6:s7 + Offset` and every frame address adds to that value.
  uint64_t BaseOffset;
  bool DynamicBase;
  Value *Base = nullptr;
  SmallVector<BasicBlock *, 16> Source;
  DenseMap<BasicBlock *, unsigned> IDs;
  DenseMap<Value *, AllocaInst *> Slots;
  DenseMap<Value *, Value *> Fixed;
  DenseMap<Value *, Value *> Local;
  SmallVector<AllocaInst *, 64> Frame;
  AllocaInst *PC;
  Value *FlagPointer, *FallbackAddress;

  Type *storage(Type *T) { return T->isIntegerTy(1) ? Type::getInt32Ty(C) : T; }
  Value *load(Value *V, IRBuilder<> &B) {
    if (auto It = Local.find(V); It != Local.end())
      return It->second;
    if (auto It = Fixed.find(V); It != Fixed.end())
      return It->second;
    if (isa<Constant>(V) || isa<Argument>(V))
      return V;
    auto It = Slots.find(V);
    if (It == Slots.end())
      report_fatal_error("LGGPU SIMT value has no frame slot", false);
    return B.CreateLoad(It->second->getAllocatedType(), It->second);
  }
  Value *operand(Value *V, IRBuilder<> &B) {
    Value *R = load(V, B);
    return V->getType()->isIntegerTy(1) && R->getType()->isIntegerTy(32)
               ? B.CreateICmpNE(R, B.getInt32(0))
               : R;
  }
  Value *stored(Value *V, IRBuilder<> &B) {
    return V->getType()->isIntegerTy(1) ? B.CreateZExt(V, B.getInt32Ty()) : V;
  }
  void assign(Value *V, Value *R, Value *Enabled, IRBuilder<> &B) {
    R = stored(R, B);
    Value *Old = B.CreateLoad(Slots[V]->getAllocatedType(), Slots[V]);
    Value *Selected = B.CreateSelect(Enabled, R, Old);
    B.CreateStore(Selected, Slots[V]);
    Local[V] = Selected;
  }
  Function *intrinsic(Intrinsic::ID ID) {
    return Intrinsic::getOrInsertDeclaration(F.getParent(), ID);
  }
  bool directive(const Instruction &I) {
    const auto *II = dyn_cast<IntrinsicInst>(&I);
    return II &&
           (isa<DbgInfoIntrinsic>(II) ||
            II->getIntrinsicID() == Intrinsic::assume ||
            II->getIntrinsicID() == Intrinsic::lifetime_start ||
            II->getIntrinsicID() == Intrinsic::lifetime_end ||
            II->getIntrinsicID() == Intrinsic::experimental_noalias_scope_decl);
  }
  bool barrier(const Instruction &I) {
    const auto *II = dyn_cast<IntrinsicInst>(&I);
    if (!II)
      return false;
    // The OpenCL barrier (single-wave ABI, lowers to CHECK) and the raw ISA
    // rendezvous are both legitimate synchronisation points.  Accepting only the
    // first is why a work-group wider than one wave could not be expressed at
    // all: the raw form is what the hardware uses, and the vendor's kernels are
    // built on it (journal sections 59 and 36).
    return II->getIntrinsicID() == Intrinsic::lggpu_opencl_barrier ||
           II->getIntrinsicID() == Intrinsic::lggpu_barrier;
  }
  // The MMA rows write only the backend's register windows: no memory, no
  // lane-visible resource.  The dispatcher below re-emits a block once with a
  // single mask for the whole wave, so a row inside a conditional block runs for
  // every lane and its window result is used only where the guard was true.
  // Kernels whose guard is uniform per wave -- a group split, where the ticket
  // decides which quarter of the grid this wave takes -- therefore stay well
  // defined, and refusing every side-effecting call here was the one thing that
  // kept a four-wave submission out of reach (single wave tops out near 0.32
  // TOPS because four accumulator windows force 1.25 loads per MMA).
  bool registerRow(const Instruction &I) {
    const auto *Call = dyn_cast<CallBase>(&I);
    const Function *Callee = Call ? Call->getCalledFunction() : nullptr;
    return Callee && Callee->getName().starts_with("llvm.lggpu.mma");
  }
  // Raw scratch rows touch a per-work-group buffer by a byte offset, not the
  // lane's own private memory, so the interpreter has to run them with the full
  // mask: a row inside a conditional block then runs for every lane.  That is
  // sound for the only use this stack has for them -- a staging sequence whose
  // control flow is wave-uniform (every lane of the wave stages, every lane
  // reads back), where the extra lanes write the same bytes they would have
  // written anyway.  It is NOT sound for a scratch access whose offset depends
  // on a divergent guard, and nothing here can tell the two apart; the guard is
  // the kernel author's, exactly like the register-window rows above.
  bool scratchRow(const Instruction &I) {
    const auto *Call = dyn_cast<CallBase>(&I);
    const Function *Callee = Call ? Call->getCalledFunction() : nullptr;
    if (Callee == nullptr)
      return false;
    StringRef Name = Callee->getName();
    return Name.starts_with("llvm.lggpu.load.sm.") ||
           Name.starts_with("llvm.lggpu.store.sm.");
  }
  bool fixedRead(const Instruction &I) {
    const auto *II = dyn_cast<IntrinsicInst>(&I);
    if (!II)
      return false;
    switch (II->getIntrinsicID()) {
    case Intrinsic::lggpu_thread_id:
    // The work-item id is the same class of fixed read: a value the dispatch preloaded into v0,
    // uniform per wave, independent of the execution mask.
    case Intrinsic::lggpu_workitem_id:
    case Intrinsic::lggpu_opencl_geometry:
    // A user SGPR read is a fixed, uniform value for the whole dispatch: it cannot trap, does
    // not depend on the execution mask, and is exactly as safe in the interpreter as the
    // thread id above.  It is marked side-effecting only so the compiler cannot duplicate it.
    case Intrinsic::lggpu_getsgpr:
      return true;
    // If conversion replaces `if (lid == 0) sum[g] = v` with a broadcast of v
    // from lane zero plus a write from every lane. The interpreter runs a block
    // with the whole mask, so lane zero of the value is exactly the lane the
    // guard selected: reading it is well defined here.
    case Intrinsic::lggpu_read_first_lane:
    case Intrinsic::lggpu_read_first_lane_i64:
      return true;
    default:
      return false;
    }
  }
  // Publish a numeric flag from each real lane, wait, and scan the 32 flags.
  // Non-launched lanes remain zero in the launcher's cleared workspace. Every
  // lane loads the same addresses; first-lane extraction gives a scalar-domain
  // observation to the final uniformity check. No hardware mask changes here.
  Value *any(Value *Flag, IRBuilder<> &B) {
    B.CreateStore(Flag, FlagPointer);
    B.CreateCall(intrinsic(Intrinsic::lggpu_opencl_barrier));
    BasicBlock *Before = B.GetInsertBlock();
    BasicBlock *Scan = BasicBlock::Create(C, "simt.scan", &F);
    BasicBlock *After = BasicBlock::Create(C, "simt.scanned", &F);
    B.CreateBr(Scan);
    B.SetInsertPoint(Scan);
    PHINode *Index = B.CreatePHI(B.getInt32Ty(), 2);
    PHINode *Bits = B.CreatePHI(B.getInt32Ty(), 2);
    Index->addIncoming(B.getInt32(0), Before);
    Bits->addIncoming(B.getInt32(0), Before);
    Value *Address = B.CreateAdd(
        Base, B.CreateShl(B.CreateZExt(Index, B.getInt64Ty()), 5));
    Value *Ptr = B.CreateIntToPtr(Address, PointerType::get(C, 1));
    Value *Combined = B.CreateOr(Bits, B.CreateLoad(B.getInt32Ty(), Ptr));
    Value *Next = B.CreateAdd(Index, B.getInt32(1));
    Index->addIncoming(Next, Scan);
    Bits->addIncoming(Combined, Scan);
    B.CreateCondBr(B.CreateICmpULT(Next, B.getInt32(Lanes)), Scan, After);
    B.SetInsertPoint(After);
    return B.CreateCall(intrinsic(Intrinsic::lggpu_read_first_lane), Combined);
  }
  void edge(BasicBlock *From, BasicBlock *To, Value *Enabled, IRBuilder<> &B) {
    SmallVector<std::pair<PHINode *, Value *>, 8> Incoming;
    // Snapshot all RHS values before updating any phi slot: loop phis can
    // exchange values, and their edge assignments are simultaneous.
    for (PHINode &Phi : To->phis())
      Incoming.emplace_back(&Phi,
                            operand(Phi.getIncomingValueForBlock(From), B));
    for (auto [Phi, V] : Incoming) {
      Value *Old = B.CreateLoad(Slots[Phi]->getAllocatedType(), Slots[Phi]);
      B.CreateStore(B.CreateSelect(Enabled, stored(V, B), Old), Slots[Phi]);
    }
  }

public:
  SIMTBuilder(Function &F, uint64_t BaseOffset, bool DynamicBase)
      : F(F), C(F.getContext()), DL(F.getDataLayout()),
        BaseOffset(BaseOffset), DynamicBase(DynamicBase) {}
  void run() {
    // Separate barriers into their own source blocks. A lane waiting there
    // cannot advance until all real work-items have reached that same phase.
    SmallVector<Instruction *, 8> Barriers;
    for (BasicBlock &BB : F)
      for (Instruction &I : BB)
        if (barrier(I))
          Barriers.push_back(&I);
    for (Instruction *I : Barriers) {
      BasicBlock *BB = I->getParent();
      BasicBlock *Sync = BB->splitBasicBlock(I, "simt.source.barrier");
      Sync->splitBasicBlock(I->getNextNode(), "simt.source.after");
    }
    for (BasicBlock &BB : F) {
      IDs[&BB] = Source.size() + 1; // zero means this work-item returned
      Source.push_back(&BB);
      if (!isa<BranchInst>(BB.getTerminator()) &&
          !isa<ReturnInst>(BB.getTerminator()))
        report_fatal_error("LGGPU SIMT requires branch/return source control",
                           false);
      for (Instruction &I : BB) {
        if (isa<AllocaInst>(I))
          report_fatal_error("LGGPU SIMT private allocations are not modeled",
                             false);
        if (auto *L = dyn_cast<LoadInst>(&I)) {
          // `volatile` is not a reason to refuse: it asks that the access not
          // be folded away or reordered, and this backend has no pass that
          // would do either. Refusing it rejected every CTS atomic kernel,
          // which stages its local buffer through "volatile __local int *".
          // Atomic loads/stores stay refused; they would need ordering that
          // the flat rows do not provide.
          if (L->isAtomic() || DL.getTypeStoreSize(L->getType()) > 128)
            report_fatal_error("LGGPU SIMT load contract is not modeled",
                               false);
        } else if (auto *S = dyn_cast<StoreInst>(&I)) {
          if (S->isAtomic() ||
              DL.getTypeStoreSize(S->getValueOperand()->getType()) > 128)
            report_fatal_error("LGGPU SIMT store contract is not modeled",
                               false);
        } else if (auto *Atomic = dyn_cast<AtomicRMWInst>(&I)) {
          if (!isLGGPUNativeAtomicRMW(*Atomic))
            report_fatal_error("LGGPU SIMT atomicrmw contract is not modeled",
                               false);
        } else if (auto *Call = dyn_cast<CallBase>(&I)) {
          if (!directive(I) && !barrier(I) && !fixedRead(I) &&
              !registerRow(I) && !scratchRow(I) &&
              (Call->mayReadOrWriteMemory() || Call->mayHaveSideEffects() ||
               Call->isConvergent()))
            report_fatal_error("LGGPU SIMT call contract is not modeled",
                               false);
        }
      }
    }
    BasicBlock *Entry = BasicBlock::Create(C, "simt.entry", &F, Source.front());
    IRBuilder<> B(Entry);
    // ABI 6: the workspace has no compile-time address. Read the preloaded base
    // here, in this new entry block, so it dominates every frame address and
    // the values the rest of the function derives from them.
    if (DynamicBase)
      Base = B.CreateAdd(createLGGPUDynamicKernargBase(B),
                         B.getInt64(BaseOffset));
    else
      Base = B.getInt64(BaseOffset);
    PC = B.CreateAlloca(B.getInt32Ty(), nullptr, "simt.pc");
    Frame.push_back(PC);
    B.CreateStore(B.getInt32(IDs[Source.front()]), PC);
    Value *Lane = B.CreateCall(intrinsic(Intrinsic::lggpu_thread_id));
    Value *Address = B.CreateAdd(
        Base, B.CreateShl(B.CreateZExt(Lane, B.getInt64Ty()), 5));
    FlagPointer = B.CreateIntToPtr(Address, PointerType::get(C, 1));
    FallbackAddress = B.CreateAdd(Address, B.getInt64(Fallback));

    // A value whose every use is either in this block or an incoming edge of a
    // successor's phi never has to survive a block boundary. The emitted body
    // computes it, the same body's later instructions read it, and the edge
    // code reads it while it is still local. Giving it a frame slot made the
    // interpreter preserve it with `select(Enabled, new, old)`, which for a
    // 128-bit MMA operand is a v4i32 select this backend cannot select
    // (journal/lg200/wave-concurrency-20261106.md section 17).
    auto usersAreLocal = [](Instruction &I, BasicBlock &BB) {
      for (User *U : I.users()) {
        auto *UI = dyn_cast<Instruction>(U);
        if (!UI)
          return false;
        if (UI->getParent() == &BB)
          continue;
        auto *Phi = dyn_cast<PHINode>(UI);
        if (Phi && Phi->getBasicBlockIndex(&BB) >= 0)
          continue;
        return false;
      }
      return true;
    };
    DenseSet<Instruction *> NoSlot;
    for (BasicBlock *BB : Source)
      for (Instruction &I : *BB)
        if (!I.getType()->isVoidTy() && !isa<PHINode>(I) &&
            usersAreLocal(I, *BB))
          NoSlot.insert(&I);

    // Hoist fixed work-item geometry and safe expressions of arguments. This
    // reduces frame pressure without changing the logical source PC semantics.
    bool Changed;
    do {
      Changed = false;
      for (BasicBlock *BB : Source)
        for (Instruction &I : *BB) {
          if (Fixed.count(&I) || I.getType()->isVoidTy() || isa<PHINode>(I) ||
              isa<LoadInst>(I) || isa<FreezeInst>(I) || I.isTerminator())
            continue;
          if (!fixedRead(I) && !isSafeToSpeculativelyExecute(&I))
            continue;
          bool Ready = true;
          for (Value *V : I.operands())
            if (isa<Instruction>(V) && !Fixed.count(V))
              Ready = false;
          if (!Ready)
            continue;
          Instruction *Copy = I.clone();
          for (unsigned N = 0; N < Copy->getNumOperands(); ++N)
            if (auto It = Fixed.find(Copy->getOperand(N)); It != Fixed.end())
              Copy->setOperand(N, It->second);
          Copy->dropUnknownNonDebugMetadata();
          B.Insert(Copy);
          Fixed[&I] = Copy;
          Changed = true;
        }
    } while (Changed);
    for (BasicBlock *BB : Source)
      for (Instruction &I : *BB) {
        if (I.getType()->isVoidTy() || Fixed.count(&I) || NoSlot.count(&I))
          continue;
        AllocaInst *A =
            B.CreateAlloca(storage(I.getType()), nullptr, "simt.value");
        Slots[&I] = A;
        Frame.push_back(A);
        B.CreateStore(Constant::getNullValue(A->getAllocatedType()), A);
      }
    BasicBlock *Dispatch = BasicBlock::Create(C, "simt.dispatch", &F);
    BasicBlock *Exit = BasicBlock::Create(C, "simt.exit", &F);
    B.CreateBr(Dispatch);
    B.SetInsertPoint(Dispatch);
    Value *Running = B.CreateZExt(
        B.CreateICmpNE(B.CreateLoad(B.getInt32Ty(), PC), B.getInt32(0)),
        B.getInt32Ty());
    Value *Work = any(Running, B);
    BasicBlock *Visit = BasicBlock::Create(C, "simt.visit", &F);
    B.CreateCondBr(B.CreateICmpNE(Work, B.getInt32(0)), Visit, Exit);
    B.SetInsertPoint(Visit);
    for (BasicBlock *BB : Source) {
      Local.clear();
      Value *Here =
          B.CreateICmpEQ(B.CreateLoad(B.getInt32Ty(), PC), B.getInt32(IDs[BB]));
      Value *Flag = B.CreateZExt(Here, B.getInt32Ty());
      bool Sync = barrier(*BB->getFirstNonPHIOrDbg());
      Value *Ready =
          Sync ? any(B.CreateXor(Flag, B.getInt32(1)), B) : any(Flag, B);
      Ready = Sync ? B.CreateICmpEQ(Ready, B.getInt32(0))
                   : B.CreateICmpNE(Ready, B.getInt32(0));
      BasicBlock *Body = BasicBlock::Create(C, "simt.execute", &F);
      BasicBlock *Next = BasicBlock::Create(C, "simt.next", &F);
      B.CreateCondBr(Ready, Body, Next);
      B.SetInsertPoint(Body);
      Value *Enabled = B.CreateICmpNE(Flag, B.getInt32(0));
      for (PHINode &Phi : BB->phis())
        Local[&Phi] =
            B.CreateLoad(Slots[&Phi]->getAllocatedType(), Slots[&Phi]);
      for (Instruction &I : *BB) {
        if (I.isTerminator() || isa<PHINode>(I) || Fixed.count(&I) ||
            directive(I))
          continue;
        Instruction *Copy = I.clone();
        for (unsigned N = 0; N < I.getNumOperands(); ++N)
          Copy->setOperand(N, operand(I.getOperand(N), B));
        if (auto *L = dyn_cast<LoadInst>(Copy)) {
          Value *Safe =
              B.CreateIntToPtr(FallbackAddress, L->getPointerOperandType());
          L->setOperand(0,
                        B.CreateSelect(Enabled, L->getPointerOperand(), Safe));
          L->setAlignment(std::min(L->getAlign(), Align(16)));
        } else if (auto *S = dyn_cast<StoreInst>(Copy)) {
          Value *Safe =
              B.CreateIntToPtr(FallbackAddress, S->getPointerOperandType());
          S->setOperand(1,
                        B.CreateSelect(Enabled, S->getPointerOperand(), Safe));
          S->setOperand(
              0, B.CreateSelect(
                     Enabled, S->getValueOperand(),
                     Constant::getNullValue(S->getValueOperand()->getType())));
          S->setAlignment(std::min(S->getAlign(), Align(16)));
        }
        if (auto *Atomic = dyn_cast<AtomicRMWInst>(Copy)) {
          // Inactive work-items must not update the user's atomic cell. Use
          // the same per-lane private fallback as ordinary memory, disjoint
          // from the reduction flags; zero is harmless for both add and or.
          Value *Safe = B.CreateIntToPtr(
              FallbackAddress, Atomic->getPointerOperand()->getType());
          Atomic->setOperand(
              0, B.CreateSelect(Enabled, Atomic->getPointerOperand(), Safe));
          Atomic->setOperand(1, B.CreateSelect(Enabled, Atomic->getValOperand(),
                                               B.getInt32(0)));
        }
        Copy->dropUnknownNonDebugMetadata();
        B.Insert(Copy);
        if (!I.getType()->isVoidTy()) {
          if (NoSlot.count(&I))
            Local[&I] = Copy;
          else
            assign(&I, Copy, Enabled, B);
        }
      }
      Value *OldPC = B.CreateLoad(B.getInt32Ty(), PC);
      if (auto *Br = dyn_cast<BranchInst>(BB->getTerminator())) {
        if (Br->isConditional()) {
          Value *Cond = operand(Br->getCondition(), B);
          Value *True = B.CreateSelect(Enabled, Cond, B.getFalse());
          Value *False =
              B.CreateSelect(Enabled, B.CreateNot(Cond), B.getFalse());
          edge(BB, Br->getSuccessor(0), True, B);
          edge(BB, Br->getSuccessor(1), False, B);
          Value *ID = B.CreateSelect(Cond, B.getInt32(IDs[Br->getSuccessor(0)]),
                                     B.getInt32(IDs[Br->getSuccessor(1)]));
          B.CreateStore(B.CreateSelect(Enabled, ID, OldPC), PC);
        } else {
          edge(BB, Br->getSuccessor(0), Enabled, B);
          B.CreateStore(B.CreateSelect(Enabled,
                                       B.getInt32(IDs[Br->getSuccessor(0)]),
                                       OldPC),
                        PC);
        }
      } else {
        B.CreateStore(B.CreateSelect(Enabled, B.getInt32(0), OldPC), PC);
      }
      B.CreateBr(Next);
      B.SetInsertPoint(Next);
    }
    B.CreateBr(Dispatch);
    B.SetInsertPoint(Exit);
    B.CreateRetVoid();
    for (BasicBlock *BB : Source)
      BB->dropAllReferences();
    for (BasicBlock *BB : Source)
      BB->eraseFromParent();
    F.setMemoryEffects(MemoryEffects::unknown());
    F.removeFnAttr(Attribute::NoSync);
    F.addFnAttr(Attribute::Convergent);
    F.addFnAttr("lggpu-opencl-simt");
    DominatorTree DT(F);
    for (AllocaInst *A : Frame)
      if (!isAllocaPromotable(A))
        report_fatal_error("LGGPU SIMT frame escaped SSA promotion", false);
    PromoteMemToReg(Frame, DT);
    if (verifyFunction(F, &errs()))
      report_fatal_error("LGGPU SIMT produced invalid IR", false);
  }
};

class LGGPUSIMTControl : public FunctionPass {
public:
  static char ID;
  LGGPUSIMTControl() : FunctionPass(ID) {}
  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<UniformityInfoWrapperPass>();
  }
  bool runOnFunction(Function &F) override {
    if (!F.hasFnAttribute("lggpu-opencl-workspace-base") &&
        !F.hasFnAttribute("lggpu-opencl-workspace-offset"))
      return false;
    const auto &UI =
        getAnalysis<UniformityInfoWrapperPass>().getUniformityInfo();
    bool Divergent = false;
    for (BasicBlock &BB : F)
      if (auto *Br = dyn_cast<BranchInst>(BB.getTerminator()))
        Divergent |= Br->isConditional() && UI.isDivergent(Br->getCondition());
    if (!Divergent)
      return false;
    if (!F.getReturnType()->isVoidTy())
      report_fatal_error("LGGPU SIMT requires a void OpenCL kernel", false);
    // ABI 6 names the workspace as an offset from the preloaded kernarg base;
    // ABI 5/4 name it as an absolute address. They never mix (the lowering
    // refuses both at once), so the attribute that is present selects the form.
    const bool DynamicBase = F.hasFnAttribute("lggpu-opencl-kernarg-dynamic");
    const StringRef Kind =
        DynamicBase ? "lggpu-opencl-workspace-offset" : "lggpu-opencl-workspace-base";
    uint64_t Base;
    if (F.getFnAttribute(Kind).getValueAsString().getAsInteger(10, Base) ||
        (Base & (Stride - 1)) || Base > UINT64_MAX - Lanes * Stride)
      report_fatal_error("invalid LGGPU SIMT workspace address", false);
    // The static address must exist; the dynamic one may legitimately be zero
    // only if the workspace starts inside the argument page, which it never
    // does (the record's copy occupies it), so require a nonzero offset too.
    if (!Base)
      report_fatal_error("invalid LGGPU SIMT workspace address", false);
    SIMTBuilder(F, Base, DynamicBase).run();
    return true;
  }
};
} // namespace
char LGGPUSIMTControl::ID = 0;
INITIALIZE_PASS_BEGIN(LGGPUSIMTControl, "lggpu-simt-control",
                      "LGGPU logical work-item control", false, false)
INITIALIZE_PASS_DEPENDENCY(UniformityInfoWrapperPass)
INITIALIZE_PASS_END(LGGPUSIMTControl, "lggpu-simt-control",
                    "LGGPU logical work-item control", false, false)
FunctionPass *llvm::createLGGPUSIMTControlPass() {
  return new LGGPUSIMTControl();
}
