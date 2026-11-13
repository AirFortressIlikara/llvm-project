//===-- LGGPUMachineFunctionInfo.h - LGGPU machine function info -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Per-machine-function information for LGGPU, carrying the one quantity the scheduler needs and cannot currently derive:
// how much register budget a wave has, given how many waves the target wants resident per SIMD.
//
// Why this is a machine function property at all: the budget is not a constant of the ISA, it is a consequence of the
// residency target.  A SIMD holds 256 VGPRs; asking for two resident waves means each may use at most 128, asking for one
// means 256.  Measured on this target: a wave at ~209 VGPRs admits only one wave per SIMD, and the record in
// loonggpu-re/journal/lg200/wave-concurrency-20261106.md:1411 states the inverse -- to stack latency behind more waves,
// a wave must be held at or below 128.
//
// The shape follows the other GPU backend in this tree (AMDGPU's SIMachineFunctionInfo, which carries Occupancy and the
// derived register limits); the numbers and the fields are this target's own.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_LGGPU_LGGPUMACHINEFUNCTIONINFO_H
#define LLVM_LIB_TARGET_LGGPU_LGGPUMACHINEFUNCTIONINFO_H

#include "llvm/CodeGen/MachineFunction.h"

namespace llvm {

class LGGPUSubtarget;

class LGGPUMachineFunctionInfo : public MachineFunctionInfo {
  /// The chip this function is being compiled for.  Held so that the budget can be recomputed if the residency target
  /// changes, without the caller having to pass the subtarget in again.
  const LGGPUSubtarget *Subtarget = nullptr;

  /// Waves the target wants resident on one SIMD.  Two is the value that forces the tightest budget this target is known
  /// to sustain; one is what a kernel gets when it uses more than half the register file.
  unsigned Occupancy;

  /// VGPRs a single wave may use and still meet Occupancy: 256 / Occupancy.
  unsigned VGPRBudget;

public:
  LGGPUMachineFunctionInfo(const Function &F, const TargetSubtargetInfo *STI);

  MachineFunctionInfo *
  clone(BumpPtrAllocator &Allocator, MachineFunction &DestMF,
        const DenseMap<MachineBasicBlock *, MachineBasicBlock *> &Src2DstMBB)
      const override {
    return DestMF.cloneInfo<LGGPUMachineFunctionInfo>(*this);
  }

  unsigned getOccupancy() const { return Occupancy; }
  unsigned getVGPRBudget() const { return VGPRBudget; }

  /// Change the residency target and recompute the per-wave budget with it.
  void setOccupancy(unsigned Waves);
};

} // namespace llvm

#endif // LLVM_LIB_TARGET_LGGPU_LGGPUMACHINEFUNCTIONINFO_H
