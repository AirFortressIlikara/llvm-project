//===-- LGGPUFrameLowering.h - Frame lowering for LGGPU ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef LLVM_LIB_TARGET_LGGPU_LGGPUFRAMELOWERING_H
#define LLVM_LIB_TARGET_LGGPU_LGGPUFRAMELOWERING_H

#include "llvm/CodeGen/TargetFrameLowering.h"

namespace llvm {

class LGGPUSubtarget;

class LGGPUFrameLowering : public TargetFrameLowering {
public:
  explicit LGGPUFrameLowering(const LGGPUSubtarget &STI)
      : TargetFrameLowering(StackGrowsDown,
                            /*StackAlignment=*/Align(8),
                            /*LocalAreaOffset=*/0) {}

  // This backend does not implement a stack frame or stack arguments; register
  // spilling uses per-lane scratch slots in LGGPUInstrInfo.cpp.
  // This is an implementation boundary, not a general GPU/LLVM restriction.
  bool hasReservedCallFrame(const MachineFunction &MF) const override {
    return true;
  }
  bool canSimplifyCallFramePseudos(const MachineFunction &) const override {
    return true;
  }

  void emitPrologue(MachineFunction &MF,
                    MachineBasicBlock &MBB) const override {
    // No stack setup in the supported register-only ABI.
  }

  void emitEpilogue(MachineFunction &MF,
                    MachineBasicBlock &MBB) const override {
    // No stack teardown; return lowering emits CHECK plus EXIT.
  }

protected:
  bool hasFPImpl(const MachineFunction & /*MF*/) const override {
    return false;
  }
};

} // namespace llvm

#endif
