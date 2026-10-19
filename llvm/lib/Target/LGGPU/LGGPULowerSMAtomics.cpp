//===-- LGGPULowerSMAtomics.cpp - simple raw-SM CAS expansions ------------===//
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
class LGGPULowerSMAtomics final : public FunctionPass {
public:
  static char ID;
  LGGPULowerSMAtomics() : FunctionPass(ID) {}

  bool runOnFunction(Function &F) override {
    // The current branch lowering exits a whole wave when any lane succeeds.
    // It cannot implement independent retries of multiple active lanes. This
    // opt-in execution contract must hold for the whole function; never infer
    // it from scalar-looking operands or from the address being uniform.
    if (!F.hasFnAttribute("lggpu-single-active-lane"))
      return false;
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
    return !Calls.empty();
  }
};
} // namespace

char LGGPULowerSMAtomics::ID = 0;
INITIALIZE_PASS(LGGPULowerSMAtomics, DEBUG_TYPE,
                "Expand raw SM atomics through compare-exchange", false, false)
FunctionPass *llvm::createLGGPULowerSMAtomicsPass() {
  return new LGGPULowerSMAtomics();
}
