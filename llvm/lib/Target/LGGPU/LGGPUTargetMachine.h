//===-- LGGPUTargetMachine.h - Define TargetMachine for LGGPU ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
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
                     std::optional<CodeModel::Model> CM, CodeGenOptLevel OL,
                     bool JIT);

  const LGGPUSubtarget *getSubtargetImpl(const Function &) const override {
    return &Subtarget;
  }

  TargetTransformInfo getTargetTransformInfo(const Function &F) const override;

  TargetPassConfig *createPassConfig(PassManagerBase &PM) override;

  /// Supplies the per-function register budget the scheduling strategy
  /// consults.  Returning nullptr would leave the scheduler with no notion of
  /// how much a wave may use, which is the state this target was in before.
  MachineFunctionInfo *
  createMachineFunctionInfo(BumpPtrAllocator &Allocator, const Function &F,
                            const TargetSubtargetInfo *STI) const override;

  /// Selects a machine scheduler for one function.  This is the seam a per-chip
  /// scheduling difference has to go through: the decision belongs to the
  /// machine function (its subtarget and its attributes), not to a global
  /// command-line flag, which is how the other GPU backend in this tree does
  /// it.  Returning nullptr keeps the generic scheduler, and that is the
  /// default here -- no chip opts in until there is a measurement saying it
  /// should.
  ScheduleDAGInstrs *
  createMachineScheduler(MachineSchedContext *C) const override;
  ScheduleDAGInstrs *
  createPostMachineScheduler(MachineSchedContext *C) const override;

  TargetLoweringObjectFile *getObjFileLowering() const override {
    return TLOF.get();
  }

  bool isMachineVerifierClean() const override { return false; }
};

} // namespace llvm

#endif
