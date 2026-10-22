//===-- LGGPUTargetMachine.h - Define TargetMachine for LGGPU ---*- C++ -*-===//
#ifndef LLVM_LIB_TARGET_LGGPU_LGGPUTARGETMACHINE_H
#define LLVM_LIB_TARGET_LGGPU_LGGPUTARGETMACHINE_H

#include "LGGPUSubtarget.h"
#include "llvm/CodeGen/CodeGenTargetMachineImpl.h"
#include <optional>

namespace llvm {

class LGGPUTargetMachine : public CodeGenTargetMachineImpl {
  LGGPUSubtarget Subtarget;
  std::unique_ptr<TargetLoweringObjectFile> TLOF;

public:
  LGGPUTargetMachine(const Target &T, const Triple &TT, StringRef CPU,
                     StringRef FS, const TargetOptions &Options,
                     std::optional<Reloc::Model> RM,
                     std::optional<CodeModel::Model> CM,
                     CodeGenOptLevel OL, bool JIT);

  const LGGPUSubtarget *getSubtargetImpl(const Function &) const override {
    return &Subtarget;
  }

  TargetTransformInfo getTargetTransformInfo(const Function &F) const override;

  TargetPassConfig *createPassConfig(PassManagerBase &PM) override;

  TargetLoweringObjectFile *getObjFileLowering() const override {
    return TLOF.get();
  }

  bool isMachineVerifierClean() const override { return false; }
};

} // namespace llvm

#endif
