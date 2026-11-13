//===-- LGGPUSchedStrategy.cpp - Occupancy-aware scheduling for LGGPU ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "LGGPUSchedStrategy.h"
#include "LGGPUSubtarget.h"

using namespace llvm;

#define DEBUG_TYPE "machine-scheduler"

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

  // Avoid spilling by exceeding the register limit.
  if (DAG->isTrackingPressure() &&
      tryPressure(TryCand.RPDelta.Excess, Cand.RPDelta.Excess, TryCand, Cand,
                  RegExcess, TRI, DAG->MF))
    return TryCand.Reason != NoCand;

  return GenericScheduler::tryCandidate(Cand, TryCand, Zone);
}
