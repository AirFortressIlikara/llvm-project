//===-- LGGPUSchedStrategy.h - Occupancy-aware scheduling for LGGPU --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A machine-scheduler strategy that treats the per-wave VGPR count as the binding constraint.
//
// Why this exists: on this target a wave using more than 128 VGPRs leaves room for only one resident wave per SIMD, and
// using all 256 leaves no margin at all.  The generic strategy balances latency and pressure without knowing that a single
// register over the boundary costs half the machine's ability to hide latency, so it will happily trade a resident wave for
// a shorter schedule.  The measurement says that trade is the wrong way round here: the shipping path pins source order
// precisely to avoid it.
//
// The shape is taken from AMDGPU's GCNSchedStrategy, which solves the same problem: derive from GenericScheduler, put the
// register-excess comparison ahead of every other heuristic, and fall through to the generic machinery for the rest.  What
// is deliberately NOT taken from AMDGPU is its SGPR/VGPR partition, its dynamic-VGPR-block accounting and its
// multi-stage build-and-revert machinery -- those are specific to that target, and copying them without the accompanying
// measurements would be inventing.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_LGGPU_LGGPUSCHEDSTRATEGY_H
#define LLVM_LIB_TARGET_LGGPU_LGGPUSCHEDSTRATEGY_H

#include "llvm/CodeGen/MachineScheduler.h"

namespace llvm {

/// Machine-scheduler strategy for LGGPU: register excess outranks latency.
class LGGPUSchedStrategy : public GenericScheduler {
public:
  LGGPUSchedStrategy(const MachineSchedContext *C) : GenericScheduler(C) {}

protected:
  bool tryCandidate(SchedCandidate &Cand, SchedCandidate &TryCand,
                    SchedBoundary *Zone) const override;
};

} // end namespace llvm

#endif // LLVM_LIB_TARGET_LGGPU_LGGPUSCHEDSTRATEGY_H
