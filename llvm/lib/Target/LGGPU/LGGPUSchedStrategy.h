//===-- LGGPUSchedStrategy.h - Occupancy-aware scheduling for LGGPU
//--------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A machine scheduler that treats the per-wave VGPR count as the binding
// constraint, and that keeps a schedule only when it did not cost anything.
//
// Why: on this target a wave using more than 128 VGPRs leaves room for only one
// resident wave per SIMD, and using all 256 leaves no margin at all.  The
// generic strategy balances latency and pressure without knowing that a single
// register over the boundary costs half the machine's ability to hide latency.
//
// The shape is AMDGPU's, and both halves of it are taken:
//
//   * the strategy derives from GenericScheduler and puts the register-excess
//   comparison ahead of every other heuristic
//     (GCNMaxILPSchedStrategy, GCNSchedStrategy.cpp);
//   * the DAG derives from ScheduleDAGMILive and overrides schedule() so the
//   region can be measured after it is scheduled
//     and put back when the schedule lost a resident wave or would spill
//     (GCNScheduleDAGMILive::schedule, GCNSchedStage::shouldRevertScheduling at
//     GCNSchedStrategy.cpp:1667, GCNSchedStage::revertScheduling at :1778).
//
// The second half is not optional.  Without it, turning this target's scheduler
// on turned the 112-block int8 kernel from 215 VGPR and no spilling into 256
// VGPR and twenty-five shared-memory instructions -- 2100x slower on the board,
// because on this ISA a spill costs a shared-memory round trip plus a
// completion wait. A candidate ordering cannot prevent that: at the
// register-class limit the allocator has already lost, so the check has to
// happen on the finished region.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_LGGPU_LGGPUSCHEDSTRATEGY_H
#define LLVM_LIB_TARGET_LGGPU_LGGPUSCHEDSTRATEGY_H

#include "llvm/CodeGen/MachineScheduler.h"
#include <vector>

namespace llvm {

/// Machine-scheduler strategy for LGGPU: register excess outranks latency.
class LGGPUSchedStrategy : public GenericScheduler {
public:
  LGGPUSchedStrategy(const MachineSchedContext *C) : GenericScheduler(C) {}

protected:
  bool tryCandidate(SchedCandidate &Cand, SchedCandidate &TryCand,
                    SchedBoundary *Zone) const override;
};

/// The scheduling DAG that decides whether to keep what it just scheduled.
///
/// The hook is here rather than in the strategy because the strategy interface
/// has no "the region is finished" callback
/// -- the scheduling driver is ScheduleDAGMILive::schedule().  AMDGPU reaches
/// the same conclusion with GCNScheduleDAGMILive (GCNSchedStrategy.h:239),
/// which is the file this class is modelled on.
class LGGPUScheduleDAGMILive final : public ScheduleDAGMILive {
public:
  LGGPUScheduleDAGMILive(MachineSchedContext *C,
                         std::unique_ptr<MachineSchedStrategy> S)
      : ScheduleDAGMILive(C, std::move(S)) {}

  void schedule() override;

private:
  unsigned peakVGPR(const IntervalPressure &Pressure) const;
  /// Peak pressure of the region in its current order, measured the way the DAG
  /// measures it (a fresh tracker over the region), because getRegPressure()
  /// reports the region's entry pressure rather than its peak.
  unsigned measurePeak();
  bool shouldRevert(unsigned Before, unsigned After) const;
  void revertTo(MachineInstr *Unused);

  /// The region as it stood before scheduling.  Kept by value because the
  /// scheduler moves the instructions themselves and the saved order is the
  /// only record of where they were (AMDGPU keeps the same list,
  /// GCNSchedStrategy.cpp:1364).
  std::vector<MachineInstr *> SavedOrder;
};

} // end namespace llvm

#endif // LLVM_LIB_TARGET_LGGPU_LGGPUSCHEDSTRATEGY_H
