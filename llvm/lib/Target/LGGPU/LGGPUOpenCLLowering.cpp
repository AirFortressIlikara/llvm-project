//===-- LGGPUOpenCLLowering.cpp - bounded OpenCL execution ABI -------------===//
// The native KCD runtime currently launches one one-dimensional work-group
// with global offset zero. Under this explicit contract global_id.x equals
// local_id.x, group_id is zero, and work_dim is one. This does not implement
// arbitrary grid geometry or SIMT reconvergence. The runtime must enforce the
// contract before submitting a kernel compiled with this option.

#include "LGGPU.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicsLGGPU.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/ErrorHandling.h"

using namespace llvm;

static cl::opt<bool> OneGroup("lggpu-opencl-one-group", cl::Hidden,
    cl::desc("OpenCL ABI: one 1D work-group with global offset zero"));

namespace {
class LGGPUOpenCLLowering : public FunctionPass {
public:
  static char ID;
  LGGPUOpenCLLowering() : FunctionPass(ID) {}

  bool runOnFunction(Function &F) override {
    if (!OneGroup)
      return false;
    SmallVector<CallInst *, 8> Calls;
    for (Instruction &I : instructions(F)) {
      auto *Call = dyn_cast<CallInst>(&I);
      if (!Call || !Call->getCalledFunction())
        continue;
      StringRef Name = Call->getCalledFunction()->getName();
      if (Name == "_Z13get_global_idj" || Name == "_Z12get_local_idj" ||
          Name == "_Z12get_group_idj" || Name == "_Z12get_work_dimv")
        Calls.push_back(Call);
      else if (!Call->getCalledFunction()->isIntrinsic())
        // This backend has no general call ABI. Refuse before SelectionDAG
        // tries to construct an unsupported libcall and reaches an assertion.
        report_fatal_error(Twine("LGGPU OpenCL call is not implemented: ") + Name,
                           /*GenCrashDiag=*/false);
    }
    for (CallInst *Call : Calls) {
      StringRef Name = Call->getCalledFunction()->getName();
      bool WorkDim = Name == "_Z12get_work_dimv";
      if (!Call->getType()->isIntegerTy(WorkDim ? 32 : 64) ||
          Call->arg_size() != (WorkDim ? 0u : 1u) ||
          (!WorkDim && !Call->getArgOperand(0)->getType()->isIntegerTy(32)))
        report_fatal_error("LGGPU OpenCL builtin has an unsupported signature", false);
      unsigned Dim = 0;
      if (!WorkDim) {
        auto *Value = dyn_cast<ConstantInt>(Call->getArgOperand(0));
        if (!Value || Value->getZExtValue() > 2)
          report_fatal_error("LGGPU OpenCL builtin requires dimension 0, 1 or 2", false);
        Dim = Value->getZExtValue();
      }
      IRBuilder<> B(Call);
      Value *Result = ConstantInt::get(Call->getType(), WorkDim ? 1 : 0);
      if (!WorkDim && Dim == 0 && Name != "_Z12get_group_idj") {
        // Use the existing convergent, chained target intrinsic so the lane
        // observation cannot be moved across execution-mask changes.
        Function *ThreadID = Intrinsic::getOrInsertDeclaration(
            F.getParent(), Intrinsic::lggpu_thread_id);
        Result = B.CreateZExt(B.CreateCall(ThreadID), Call->getType());
      }
      Call->replaceAllUsesWith(Result);
      Call->eraseFromParent();
    }
    return !Calls.empty();
  }
};
} // namespace

char LGGPUOpenCLLowering::ID = 0;
INITIALIZE_PASS(LGGPUOpenCLLowering, "lggpu-opencl-lowering",
                "LGGPU OpenCL one-group builtin lowering", false, false)
FunctionPass *llvm::createLGGPUOpenCLLoweringPass() {
  return new LGGPUOpenCLLowering();
}
