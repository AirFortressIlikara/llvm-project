//===-- LGGPUSubtarget.h - Define Subtarget for LGGPU -----------*- C++ -*-===//
#ifndef LLVM_LIB_TARGET_LGGPU_LGGPUSUBTARGET_H
#define LLVM_LIB_TARGET_LGGPU_LGGPUSUBTARGET_H

#include "LGGPUFrameLowering.h"
#include "LGGPUISelLowering.h"
#include "LGGPUInstrInfo.h"
#include "LGGPUSelectionDAGInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/Target/TargetMachine.h"

#define GET_SUBTARGETINFO_HEADER
#include "LGGPUGenSubtargetInfo.inc"

namespace llvm {

class LGGPUTargetMachine;

class LGGPUSubtarget : public LGGPUGenSubtargetInfo {
  bool HasLG200 = false;
  bool HasLG210 = false;

  LGGPUInstrInfo InstrInfo;
  LGGPURegisterInfo RegInfo;
  LGGPUFrameLowering FrameLowering;
  LGGPUTargetLowering TLInfo;
  LGGPUSelectionDAGInfo TSInfo;
  const LGGPUTargetMachine &TM;

public:
  LGGPUSubtarget(const Triple &TT, StringRef CPU, StringRef FS,
                 const LGGPUTargetMachine &TM, const TargetOptions &Options,
                 CodeModel::Model CM, CodeGenOptLevel OL);

  void ParseSubtargetFeatures(StringRef CPU, StringRef TuneCPU, StringRef FS);

  // The base class returns false and this target never overrode it, so the machine scheduler's
  // runOnMachineFunction returned immediately and the scheduling model was never consulted.  With this the pass
  // runs; whether the model then changes the schedule is a separate question (see LGGPUSchedule.td).
  bool enableMachineScheduler() const override { return true; }

  const LGGPUInstrInfo *getInstrInfo() const override { return &InstrInfo; }
  const LGGPURegisterInfo *getRegisterInfo() const override {
    return &RegInfo;
  }
  const TargetFrameLowering *getFrameLowering() const override {
    return &FrameLowering;
  }
  const TargetLowering *getTargetLowering() const override {
    return &TLInfo;
  }
  const SelectionDAGTargetInfo *getSelectionDAGInfo() const override {
    return &TSInfo;
  }

  bool hasLG200() const { return HasLG200; }
  bool hasLG210() const { return HasLG210; }

  const LGGPUTargetMachine &getTargetMachine() const { return TM; }
};

} // namespace llvm

#endif
