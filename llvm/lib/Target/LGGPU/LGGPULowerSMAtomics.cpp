//===-- LGGPULowerSMAtomics.cpp - simple raw-SM CAS expansions ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "LGGPU.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/IntrinsicsLGGPU.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"

using namespace llvm;
#define DEBUG_TYPE "lggpu-lower-sm-atomics"

namespace {
// The flat compare-swap row answers with the old word only; the second field of
// the IR result is defined as "the old word equalled the compare word", so it
// can be computed from the answer instead of needing a second machine result.
// CTS writes its atomic_cmpxchg as a retry loop that branches on exactly this
// flag, so leaving it unhandled refused the whole kernel.
static bool expandCmpXchgSuccessBit(Function &F) {
  SmallVector<ExtractValueInst *, 4> Flags;
  for (Instruction &I : instructions(F)) {
    auto *CAS = dyn_cast<AtomicCmpXchgInst>(&I);
    if (!CAS)
      continue;
    unsigned AS = CAS->getPointerAddressSpace();
    if ((AS != 1 && AS != 3) || !CAS->getCompareOperand()->getType()->isIntegerTy(32) ||
        CAS->getSyncScopeID() != SyncScope::System ||
        CAS->getSuccessOrdering() != AtomicOrdering::Monotonic)
      continue;
    for (User *U : CAS->users())
      if (auto *EV = dyn_cast<ExtractValueInst>(U))
        if (EV->getIndices().size() == 1 && EV->getIndices()[0] == 1)
          Flags.push_back(EV);
  }
  for (ExtractValueInst *EV : Flags) {
    auto *CAS = cast<AtomicCmpXchgInst>(EV->getAggregateOperand());
    Type *I1 = EV->getType();
    IRBuilder<> B(EV);
    B.SetCurrentDebugLocation(EV->getDebugLoc());
    Value *Old = B.CreateExtractValue(CAS, 0, "cmpxchg.old");
    // Materialise the flag as a zero-extended i32. The state-machine lowering
    // turns branch conditions into selects, and a select whose arms are i1 has
    // no row in the selector ("Cannot select: i1 = select_cc"), while the
    // zero-extended form does.
    Value *Success = B.CreateZExt(
        B.CreateICmpEQ(Old, CAS->getCompareOperand(), "cmpxchg.success"),
        B.getInt32Ty(), "cmpxchg.success32");
    Value *Flag = Success;
    if (I1->isIntegerTy(1))
      Flag = B.CreateICmpNE(Success, B.getInt32(0), "cmpxchg.flag");
    EV->replaceAllUsesWith(Flag);
    EV->eraseFromParent();
  }
  return !Flags.empty();
}

class LGGPULowerSMAtomics final : public FunctionPass {
public:
  static char ID;
  LGGPULowerSMAtomics() : FunctionPass(ID) {}

  bool runOnFunction(Function &F) override {
    bool Changed = expandCmpXchgSuccessBit(F);
    // The current branch lowering exits a whole wave when any lane succeeds.
    // It cannot implement independent retries of multiple active lanes. This
    // opt-in execution contract must hold for the whole function; never infer
    // it from scalar-looking operands or from the address being uniform.
    if (!F.hasFnAttribute("lggpu-single-active-lane"))
      return Changed;
    SmallVector<CallInst *, 4> Calls;
    for (Instruction &I : instructions(F))
      if (auto *Call = dyn_cast<CallInst>(&I))
        if (Function *Callee = Call->getCalledFunction())
          if (Callee->getIntrinsicID() == Intrinsic::lggpu_atomic_sm_rsub_i32)
            Calls.push_back(Call);
    for (CallInst *Call : Calls) {
      Value *Address = Call->getArgOperand(0);
      Value *Data = Call->getArgOperand(1);
      BasicBlock *Entry = Call->getParent();
      BasicBlock *Done = Entry->splitBasicBlock(Call, "sm.rsub.done");
      BasicBlock *Retry = BasicBlock::Create(F.getContext(), "sm.rsub.retry",
                                             &F, Done);
      Entry->getTerminator()->eraseFromParent();
      IRBuilder<> Before(Entry);
      Before.SetCurrentDebugLocation(Call->getDebugLoc());
      Before.CreateBr(Retry);
      IRBuilder<> B(Retry);
      B.SetCurrentDebugLocation(Call->getDebugLoc());
      // Any initial guess is correct: a failed CAS returns the real old word.
      // Starting with zero avoids a separate atomic read; old==0 succeeds on
      // the first attempt, otherwise the returned old word seeds the retry.
      PHINode *Old = B.CreatePHI(B.getInt32Ty(), 2, "sm.rsub.expected");
      Old->addIncoming(B.getInt32(0), Entry);
      Value *Desired = B.CreateSub(Data, Old, "sm.rsub.desired");
      Function *CAS = Intrinsic::getOrInsertDeclaration(
          F.getParent(), Intrinsic::lggpu_atomic_sm_cmpswap_i32);
      CallInst *Observed = B.CreateCall(CAS, {Address, Old, Desired},
                                       "sm.rsub.observed");
      Old->addIncoming(Observed, Retry);
      Value *Success = B.CreateICmpEQ(Observed, Old, "sm.rsub.success");
      B.CreateCondBr(Success, Done, Retry);
      // On success Observed==Old, so Old is the return value of this atomic
      // RMW. The plain sub intentionally wraps; no nsw/nuw may be invented.
      Call->replaceAllUsesWith(Old);
      Call->eraseFromParent();
    }
    // CFG and dominance change. Do not claim to preserve any old analyses.
    return Changed || !Calls.empty();
  }
};
} // namespace

char LGGPULowerSMAtomics::ID = 0;
INITIALIZE_PASS(LGGPULowerSMAtomics, DEBUG_TYPE,
                "Expand raw SM atomics through compare-exchange", false, false)
FunctionPass *llvm::createLGGPULowerSMAtomicsPass() {
  return new LGGPULowerSMAtomics();
}
