//===-- LGGPURegisterInfo.h - LGGPU Register Information --------*- C++ -*-===//
#ifndef LLVM_LIB_TARGET_LGGPU_LGGPUREGISTERINFO_H
#define LLVM_LIB_TARGET_LGGPU_LGGPUREGISTERINFO_H

#include "llvm/CodeGen/TargetRegisterInfo.h"

#define GET_REGINFO_HEADER
#include "LGGPUGenRegisterInfo.inc"

namespace llvm {

class LGGPUSubtarget;

struct LGGPURegisterInfo : public LGGPUGenRegisterInfo {
  LGGPURegisterInfo();

  // No callee-saved registers in the GPU execution model.
  const MCPhysReg *getCalleeSavedRegs(const MachineFunction *) const override {
    static const MCPhysReg CSR[] = {0};
    return CSR;
  }

  BitVector getReservedRegs(const MachineFunction &MF) const override;

  bool requiresRegisterScavenging(const MachineFunction &) const override {
    return false;
  }

  bool trackLivenessAfterRegAlloc(const MachineFunction &) const override {
    return true;
  }

  // Eliminate frame indices: phase 2 has no stack frame.
  bool eliminateFrameIndex(MachineBasicBlock::iterator MI, int SPAdj,
                           unsigned FIOperandNum,
                           RegScavenger *RS = nullptr) const override;

  Register getFrameRegister(const MachineFunction &MF) const override {
    return Register(0); // no frame register
  }
};

} // namespace llvm

#endif
