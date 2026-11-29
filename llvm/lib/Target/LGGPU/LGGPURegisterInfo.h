//===-- LGGPURegisterInfo.h - LGGPU Register Information --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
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

  /// Cap the VGPR pressure sets at the per-wave budget the machine function
  /// carries.
  ///
  /// The scheduler's excess computation reads the per-set limit through this
  /// hook, so this is where the budget becomes part of the target's own notion
  /// of pressure rather than a number a strategy happens to hold.  What it does
  /// NOT do is cap the allocator: allocation draws from the register class's
  /// physical registers, and a smaller pressure limit changes the heuristics'
  /// accounting, not the pool.  Measured, with occupancy raised so the budget
  /// became 64 while a kernel uses 127 VGPRs, the emitted code was unchanged
  /// (39774 bytes) -- so this constrains scheduling, not allocation, and the
  /// comment says so rather than implying a hard ceiling it does not provide.
  ///
  /// Every other pressure set keeps the generated limit.
  unsigned getRegPressureSetLimit(const MachineFunction &MF,
                                  unsigned Idx) const override;
};

} // namespace llvm

#endif
