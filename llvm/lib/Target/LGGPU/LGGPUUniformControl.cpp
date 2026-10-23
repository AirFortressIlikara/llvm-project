//===-- LGGPUUniformControl.cpp - native wave-uniform control checks ------===//
// Reuse LLVM's cycle/dominator-aware uniformity analysis. A textual SSA scan
// cannot correctly classify loop PHIs or divergence induced by control flow.
// This is an admission check, not SIMT reconvergence lowering: current branch
// instructions decide for the whole wave and do not change the execution mask.
#include "LGGPU.h"
#include "LGGPUTargetMachine.h"
#include "llvm/Analysis/UniformityAnalysis.h"
#include "llvm/CodeGen/BasicTTIImpl.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsLGGPU.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Support/ErrorHandling.h"

using namespace llvm;

namespace {
class LGGPUUniformTTI final : public BasicTTIImpl {
  const Function &F;

public:
  LGGPUUniformTTI(const TargetMachine *TM, const Function &F)
      : BasicTTIImpl(TM, F), F(F) {}

  bool hasBranchDivergence(const Function *Fn = nullptr) const override {
    const Function *Query = Fn ? Fn : &F;
    return Query->hasFnAttribute("lggpu-opencl-kernarg-base");
  }

  InstructionUniformity getInstructionUniformity(const Value *V) const override {
    if (!F.hasFnAttribute("lggpu-opencl-kernarg-base"))
      return BasicTTIImpl::getInstructionUniformity(V);
    // The native launcher supplies one argument record shared by this group.
    // Ordinary llc arguments have no such promise, so keep this mode explicit.
    if (isa<Argument>(V))
      return InstructionUniformity::AlwaysUniform;
    // Freeze may choose a different value in each invocation. Unknown memory
    // and target state reads must not inherit uniformity from an empty input
    // list or a common address alone.
    if (isa<LoadInst>(V) || isa<AtomicRMWInst>(V) || isa<AtomicCmpXchgInst>(V) ||
        isa<FreezeInst>(V))
      return InstructionUniformity::NeverUniform;
    if (const auto *II = dyn_cast<IntrinsicInst>(V)) {
      if (II->getIntrinsicID() == Intrinsic::lggpu_opencl_geometry ||
          II->getIntrinsicID() == Intrinsic::lggpu_read_first_lane)
        return InstructionUniformity::AlwaysUniform;
      if (II->getCalledFunction()->getName().starts_with("llvm.lggpu."))
        return InstructionUniformity::NeverUniform;
      // Pure arithmetic intrinsics inherit operand divergence. Unknown calls
      // cannot establish uniformity merely because their operands are uniform.
      return II->doesNotAccessMemory() && !II->mayHaveSideEffects() && !II->isConvergent()
                 ? InstructionUniformity::Default
                 : InstructionUniformity::NeverUniform;
    }
    if (isa<CallBase>(V))
      return InstructionUniformity::NeverUniform;
    return InstructionUniformity::Default;
  }
};

class LGGPUUniformControl : public FunctionPass {
public:
  static char ID;
  LGGPUUniformControl() : FunctionPass(ID) {}

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesAll();
    AU.addRequired<UniformityInfoWrapperPass>();
  }

  bool runOnFunction(Function &F) override {
    if (!F.hasFnAttribute("lggpu-opencl-kernarg-base"))
      return false;
    const UniformityInfo &UI =
        getAnalysis<UniformityInfoWrapperPass>().getUniformityInfo();
    for (const BasicBlock &BB : F) {
      if (const auto *Branch = dyn_cast<BranchInst>(BB.getTerminator())) {
        if (Branch->isConditional() && UI.isDivergent(Branch->getCondition()))
          report_fatal_error("LGGPU OpenCL divergent control flow is not implemented", false);
      } else if (!isa<ReturnInst>(BB.getTerminator())) {
        report_fatal_error("LGGPU OpenCL requires branch/return control flow", false);
      }
    }
    return false;
  }
};
} // namespace

char LGGPUUniformControl::ID = 0;
INITIALIZE_PASS_BEGIN(LGGPUUniformControl, "lggpu-uniform-control",
                      "LGGPU native uniform control admission", false, false)
INITIALIZE_PASS_DEPENDENCY(UniformityInfoWrapperPass)
INITIALIZE_PASS_END(LGGPUUniformControl, "lggpu-uniform-control",
                    "LGGPU native uniform control admission", false, false)

FunctionPass *llvm::createLGGPUUniformControlPass() {
  return new LGGPUUniformControl();
}

TargetTransformInfo llvm::getLGGPUTargetTransformInfo(const TargetMachine *TM,
                                                    const Function &F) {
  return TargetTransformInfo(std::make_unique<LGGPUUniformTTI>(TM, F));
}
