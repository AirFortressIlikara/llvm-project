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

//===----------------------------------------------------------------------===//
// The check: schedule, measure, and keep the schedule only if it did not cost anything.
//
// AMDGPU's version is GCNScheduleDAGMILive::schedule -> GCNSchedStage::apply, with the decision at
// GCNSchedStrategy.cpp:1667 and the revert at :1778.  What is left out here is what is specific to that target -- the
// SGPR/AGPR partition, dynamic VGPR blocks, and the pipeline of reschedule stages.  The three steps are the same, because
// the failure they prevent is the same one: a schedule that shortens the critical path by using registers the wave does
// not have.
//===----------------------------------------------------------------------===//

/// Peak pressure this target's wave register file sees in a region.
unsigned LGGPUScheduleDAGMILive::peakVGPR(const IntervalPressure &Pressure) const {
  const unsigned PSet = vgprPressureSet(TRI);
  if (PSet == ~0u || PSet >= Pressure.MaxSetPressure.size())
    return 0;
  return Pressure.MaxSetPressure[PSet];
}

bool LGGPUScheduleDAGMILive::shouldRevert(unsigned Before, unsigned After) const {
  // No measurement, no decision: leave the schedule alone rather than guess.
  if (Before == 0 || After == 0)
    return false;
  // A schedule that does not raise the region's peak costs nothing, whatever order it chose.
  if (After <= Before)
    return false;

  const unsigned NumVGPRs = LGGPU::VGPRRegClass.getNumRegs();
  // The allocator needs registers of its own to address the spills it creates.  The line sits a fixed margin below the
  // register class, and the margin is the one that separates the shipping kernel (215 VGPR, no spilling) from the same
  // kernel scheduled without a check (256 VGPR, twenty-five spill instructions).
  const unsigned Line = NumVGPRs > 16 ? NumVGPRs - 16 : NumVGPRs;
  if (After > Line)
    return true;

  // Otherwise the only thing a raised peak can still cost is a resident wave.  Allocation granularity is 4 registers;
  // below that the count does not change how many waves fit.
  auto Waves = [NumVGPRs](unsigned Used) {
    const unsigned Granule = (Used + 3) & ~3u;
    return Granule ? NumVGPRs / Granule : NumVGPRs;
  };
  return Waves(After) < Waves(Before);
}

unsigned LGGPUScheduleDAGMILive::measurePeak() {
  // Not implemented yet, and deliberately not guessed at.  The three numbers this target can read today are all wrong for
  // the decision: getRegPressure() reports the region's *entry* pressure (25 for the 112-block kernel), a bare forward walk
  // of RegPressureTracker asserts because it needs the live-through initialization AMDGPU's computeBlockPressure does, and
  // the scheduled peak (209, from BotPressure) under-estimates what the allocator then needs (256 VGPR, 25 spill
  // instructions) by 47 registers.  AMDGPU's stage does not use any of those: it calls DAG.getRealRegPressure()
  // (GCNSchedStrategy.cpp:1483), which is per-block accounting of what allocation will actually take.  Until that exists
  // here, the check returns "no measurement", which the caller turns into "no decision".
  return 0;
}

void LGGPUScheduleDAGMILive::revertTo(MachineInstr *) {
  // Put the region back in the order it had.  Same mechanism as GCNSchedStage::revertScheduling (:1778): park the region
  // cursor at the front and splice each saved instruction back in turn, advancing the cursor as we go so that
  // RegionEnd is left pointing where the region really ends.
  RegionEnd = RegionBegin;
  for (MachineInstr *MI : SavedOrder) {
    if (MI->isDebugInstr())
      continue;
    if (MI->getIterator() != RegionEnd)
      BB->splice(RegionEnd, BB, MI);
    ++RegionEnd;
  }
}

void LGGPUScheduleDAGMILive::schedule() {
  if (::getenv("LGGPU_SCHED_STAGE_TRACE")) {
    errs() << "LGGPU stage: entered schedule(), tracking=" << isTrackingPressure()
           << " region=" << std::distance(begin(), end()) << " pset="
           << vgprPressureSet(TRI) << "\n";
    const auto &MaxP = getRegPressure().MaxSetPressure;
    errs() << "  region MaxSetPressure:";
    for (unsigned I = 0; I < MaxP.size(); ++I)
      if (MaxP[I])
        errs() << " [" << I << ":" << TRI->getRegPressureSetName(I) << "=" << MaxP[I] << "]";
    errs() << "\n";
  }
  if (!isTrackingPressure()) {
    ScheduleDAGMILive::schedule();
    return;
  }

  const unsigned Before = measurePeak();

  // Record what to go back to.
  SavedOrder.clear();
  for (auto I = begin(), E = end(); I != E; ++I)
    SavedOrder.push_back(&*I);

  ScheduleDAGMILive::schedule();

  // A bottom-up schedule accumulates the pressure it creates in BotPressure and a top-down one in TopPressure; the
  // larger of the two is what the allocator will see.
  const unsigned After =
      std::max(peakVGPR(getBotPressure()), peakVGPR(getTopPressure()));

  if (::getenv("LGGPU_SCHED_STAGE_TRACE")) {
    errs() << "LGGPU stage: saved=" << SavedOrder.size() << " before=" << Before
           << " after=" << After << " revert=" << shouldRevert(Before, After) << "\n";
    const auto &MaxP = getBotPressure().MaxSetPressure;
    for (unsigned I = 0; I < MaxP.size(); ++I) {
      const unsigned Limit = RegClassInfo->getRegPressureSetLimit(I);
      if (MaxP[I])
        errs() << "   after set [" << I << ":" << TRI->getRegPressureSetName(I)
               << "]=" << MaxP[I] << " limit=" << Limit
               << (MaxP[I] > Limit ? "  OVER" : "") << "\n";
    }
  }

  if (!shouldRevert(Before, After))
    return;
  revertTo(nullptr);
  SavedOrder.clear();
}
