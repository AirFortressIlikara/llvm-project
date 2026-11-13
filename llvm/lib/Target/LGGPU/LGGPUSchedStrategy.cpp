//===-- LGGPUSchedStrategy.cpp - Occupancy-aware scheduling for LGGPU ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "LGGPUSchedStrategy.h"
#include "LGGPUMachineFunctionInfo.h"
#include "LGGPURegisterInfo.h"
#include "LGGPUSubtarget.h"

using namespace llvm;

#define DEBUG_TYPE "machine-scheduler"

/// Pressure-set index the wave's VGPR usage is reported under.
///
/// The generic heuristic compares each candidate against the register class's own limit (256 here), which is the point at
/// which allocation becomes impossible -- not the point at which a resident wave is lost.  The budget from the machine
/// function info is that second, tighter number, and to use it the pressure has to be read for the class that carries it.
static unsigned vgprPressureSet(const TargetRegisterInfo *TRI) {
  const int *PSets = TRI->getRegClassPressureSets(&LGGPU::VGPRRegClass);
  // A class with no pressure set cannot be tracked; the caller then keeps the generic comparison.
  return PSets && PSets[0] >= 0 ? static_cast<unsigned>(PSets[0]) : ~0u;
}

/// Compare two candidates, with register excess ahead of everything else.
///
/// The order of the comparisons is the whole content of this strategy, and it is copied from AMDGPU's
/// GCNMaxILPSchedStrategy::tryCandidate for the same reason it is written that way there: a schedule that needs one more
/// register than a wave may have does not merely run slower, it loses a resident wave, and no amount of latency hiding from
/// a shorter schedule makes that back.  Everything after the pressure test is the generic strategy, unchanged.
bool LGGPUSchedStrategy::tryCandidate(SchedCandidate &Cand,
                                      SchedCandidate &TryCand,
                                      SchedBoundary *Zone) const {
  // Initialize the candidate if needed.
  if (!Cand.isValid()) {
    TryCand.Reason = NodeOrder;
    return true;
  }

  // The comparison below measures excess against the register class limit, which is where allocation fails.  The budget
  // from the machine function info is a tighter number: at or above it a wave stops sharing its SIMD, and the latency hiding
  // that costs cannot be bought back by a shorter schedule.  So the budget decides whether the pressure comparison leads:
  //
  //   region at the budget   pressure first, everything else after it
  //   region below budget    the generic order, where latency is considered without the pressure term jumping the queue
  //
  // What can be read here is the region's maximum pressure per set (ScheduleDAGMILive::getRegPressure()), not a per-candidate
  // projection: RegPressureTracker::getPressureAfterInst mutates the tracker and this hook is const.  Hence a region-level
  // gate rather than a per-node one.  Without a budget to consult, the pressure-first order is kept, which is the behaviour
  // this strategy had before the machine function info existed.
  const auto *MFI = DAG->MF.getInfo<LGGPUMachineFunctionInfo>();
  bool AtBudget = true;
  if (MFI) {
    const unsigned PSet = vgprPressureSet(TRI);
    const std::vector<unsigned> &MaxP = DAG->getRegPressure().MaxSetPressure;
    if (PSet != ~0u && PSet < MaxP.size())
      AtBudget = MaxP[PSet] >= MFI->getVGPRBudget();
  }

  if (AtBudget && DAG->isTrackingPressure() &&
      tryPressure(TryCand.RPDelta.Excess, Cand.RPDelta.Excess, TryCand, Cand,
                  RegExcess, TRI, DAG->MF))
    return TryCand.Reason != NoCand;

  return GenericScheduler::tryCandidate(Cand, TryCand, Zone);
}
