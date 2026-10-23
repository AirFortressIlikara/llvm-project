//===-- LGGPUOpenCLLowering.cpp - bounded OpenCL execution ABI -------------===//
// Native OpenCL executes a one-dimensional NDRange as serial single-wave groups.
// The runtime supplies uniform geometry in reserved v120-v126 before entry;
// only local_id comes from hardware. See the geometry slot map below. This
// deliberately avoids depending on undocumented hardware group-ID selectors.
// IR admission and final wave-uniform control checks are separate steps.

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

bool llvm::isLGGPUNativeAtomicRMW(const AtomicRMWInst &I) {
  const Function *F = I.getFunction();
  return F->hasFnAttribute("lggpu-opencl-kernarg-base") &&
         F->hasFnAttribute("lggpu-opencl-workspace-base") &&
         I.getPointerAddressSpace() == 1 && I.getType()->isIntegerTy(32) &&
         I.getAlign() >= Align(4) && !I.isVolatile() &&
         I.getOrdering() == AtomicOrdering::Monotonic &&
         I.getSyncScopeID() == SyncScope::System &&
         (I.getOperation() == AtomicRMWInst::Add ||
          I.getOperation() == AtomicRMWInst::Or);
}

static cl::opt<bool> OneGroup("lggpu-opencl-one-group", cl::Hidden,
    cl::desc("OpenCL ABI: one 1D work-group with global offset zero"));

static cl::opt<bool> NativeGeometry("lggpu-opencl-native", cl::Hidden,
    cl::desc("OpenCL native v3: 1D groups with runtime-supplied geometry"));

// The launcher owns this GPU buffer. An explicit address keeps the compiler
// independent of Mesa's allocation policy and leaves ordinary llc ABI intact.
static cl::opt<uint64_t> KernelArgumentBase("lggpu-opencl-kernarg-base", cl::Hidden,
    cl::desc("Native OpenCL argument-buffer GPU address"), cl::init(0));

static cl::opt<uint64_t> WorkspaceBase("lggpu-opencl-workspace-base", cl::Hidden,
    cl::desc("Native OpenCL per-lane control workspace GPU address"), cl::init(0));

namespace {
class LGGPUOpenCLLowering : public FunctionPass {
public:
  static char ID;
  LGGPUOpenCLLowering() : FunctionPass(ID) {}

  bool runOnFunction(Function &F) override {
    if (!OneGroup && !NativeGeometry)
      return false;
    if (OneGroup && NativeGeometry)
      report_fatal_error("select exactly one LGGPU OpenCL ABI", false);
    bool AddedGeometry = NativeGeometry && !F.hasFnAttribute("lggpu-opencl-geometry");
    if (NativeGeometry)
      F.addFnAttr("lggpu-opencl-geometry");
    if (KernelArgumentBase) {
      if (!NativeGeometry || F.getCallingConv() != CallingConv::SPIR_KERNEL)
        report_fatal_error("buffer arguments require a native OpenCL kernel", false);
      F.addFnAttr("lggpu-opencl-kernarg-base", Twine(KernelArgumentBase).str());
      AddedGeometry = true;
      if (WorkspaceBase)
        F.addFnAttr("lggpu-opencl-workspace-base", Twine(WorkspaceBase).str());
    }
    SmallVector<CallInst *, 8> Calls;
    for (Instruction &I : instructions(F)) {
      auto *Call = dyn_cast<CallInst>(&I);
      if (!Call || !Call->getCalledFunction())
        continue;
      StringRef Name = Call->getCalledFunction()->getName();
      if (NativeGeometry && (Name == "_Z7barrierj" ||
          Name == "_Z18work_group_barrierj" ||
          Name == "_Z18work_group_barrierj12memory_scope"))
        Calls.push_back(Call);
      else if (Name == "_Z13get_global_idj" || Name == "_Z12get_local_idj" ||
          Name == "_Z12get_group_idj" || Name == "_Z12get_work_dimv" ||
          (NativeGeometry && (Name == "_Z15get_global_sizej" ||
           Name == "_Z14get_local_sizej" || Name == "_Z14get_num_groupsj" ||
           Name == "_Z17get_global_offsetj")))
        Calls.push_back(Call);
      else if (!Call->getCalledFunction()->isIntrinsic())
        // This backend has no general call ABI. Refuse before SelectionDAG
        // tries to construct an unsupported libcall and reaches an assertion.
        report_fatal_error(Twine("LGGPU OpenCL call is not implemented: ") + Name,
                           /*GenCrashDiag=*/false);
    }
    for (CallInst *Call : Calls) {
      StringRef Name = Call->getCalledFunction()->getName();
      if (Name == "_Z7barrierj" || Name.starts_with("_Z18work_group_barrierj")) {
        unsigned Args = Name.ends_with("12memory_scope") ? 2 : 1;
        if (!Call->getType()->isVoidTy() || Call->arg_size() != Args ||
            !Call->getArgOperand(0)->getType()->isIntegerTy(32))
          report_fatal_error("LGGPU OpenCL barrier has an unsupported signature", false);
        if (Args == 2) {
          auto *Scope = dyn_cast<ConstantInt>(Call->getArgOperand(1));
          if (!Scope || !Scope->getType()->isIntegerTy(32) || Scope->getZExtValue() != 1)
            report_fatal_error("LGGPU OpenCL barrier currently requires work-group memory scope", false);
        }
        // Flags may be a run-time value. Waiting for all supported memory is
        // stronger than each valid subset, including flags=0. Keep convergence
        // and conservative memory effects through the remaining IR passes.
        // Final uniformity admission rejects divergent branches around it.
        IRBuilder<> B(Call);
        B.CreateCall(Intrinsic::getOrInsertDeclaration(
            F.getParent(), Intrinsic::lggpu_opencl_barrier));
        Call->eraseFromParent();
        continue;
      }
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
      if (!WorkDim && Dim == 0 && (Name == "_Z13get_global_idj" || Name == "_Z12get_local_idj")) {
        // Use the existing convergent, chained target intrinsic so the lane
        // observation cannot be moved across execution-mask changes.
        Function *ThreadID = Intrinsic::getOrInsertDeclaration(
            F.getParent(), Intrinsic::lggpu_thread_id);
        Result = B.CreateZExt(B.CreateCall(ThreadID), Call->getType());
      }
      if (NativeGeometry && !WorkDim) {
        // Slots: offset low/high, group ID, local size, global size low/high,
        // group count. Rusticl splits the API grid into single-group launches.
        auto Geometry = [&](unsigned Slot) -> Value * {
          Function *Read = Intrinsic::getOrInsertDeclaration(
              F.getParent(), Intrinsic::lggpu_opencl_geometry);
          return B.CreateZExt(B.CreateCall(Read, B.getInt32(Slot)), B.getInt64Ty());
        };
        auto Pair = [&](unsigned Low) -> Value * {
          return B.CreateOr(Geometry(Low), B.CreateShl(Geometry(Low + 1), 32));
        };
        if (Dim != 0) {
          bool Size = Name == "_Z15get_global_sizej" ||
                      Name == "_Z14get_local_sizej" || Name == "_Z14get_num_groupsj";
          Result = B.getInt64(Size ? 1 : 0);
        } else if (Name == "_Z13get_global_idj") {
          Result = B.CreateAdd(Pair(0), B.CreateAdd(Result,
                       B.CreateMul(Geometry(2), Geometry(3))));
        } else if (Name == "_Z12get_group_idj") {
          Result = Geometry(2);
        } else if (Name == "_Z14get_local_sizej") {
          Result = Geometry(3);
        } else if (Name == "_Z15get_global_sizej") {
          Result = Pair(4);
        } else if (Name == "_Z14get_num_groupsj") {
          Result = Geometry(6);
        } else if (Name == "_Z17get_global_offsetj") {
          Result = Pair(0);
        }
      }
      Call->replaceAllUsesWith(Result);
      Call->eraseFromParent();
    }
    return AddedGeometry || !Calls.empty();
  }
};
} // namespace

char LGGPUOpenCLLowering::ID = 0;
INITIALIZE_PASS(LGGPUOpenCLLowering, "lggpu-opencl-lowering",
                "LGGPU OpenCL builtin lowering", false, false)
FunctionPass *llvm::createLGGPUOpenCLLoweringPass() {
  return new LGGPUOpenCLLowering();
}
