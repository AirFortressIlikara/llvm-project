//===-- LGGPUSchedStrategy.cpp - Occupancy-aware scheduling for LGGPU
//------===//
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
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/RegisterPressure.h"

using namespace llvm;

#define DEBUG_TYPE "machine-scheduler"

/// Pressure-set index the wave's VGPR usage is reported under.
///
/// The generic heuristic compares each candidate against the register class's
/// own limit (256 here), which is the point at which allocation becomes
/// impossible -- not the point at which a resident wave is lost.  The budget
/// from the machine function info is that second, tighter number, and to use it
/// the pressure has to be read for the class that carries it.
static unsigned vgprPressureSet(const TargetRegisterInfo *TRI) {
  const int *PSets = TRI->getRegClassPressureSets(&LGGPU::VGPRRegClass);
  // A class with no pressure set cannot be tracked; the caller then keeps the
  // generic comparison.
  return PSets && PSets[0] >= 0 ? static_cast<unsigned>(PSets[0]) : ~0u;
}

/// Compare two candidates, with register excess ahead of everything else.
///
/// The order of the comparisons is the whole content of this strategy, and it
/// is copied from AMDGPU's GCNMaxILPSchedStrategy::tryCandidate for the same
/// reason it is written that way there: a schedule that needs one more register
/// than a wave may have does not merely run slower, it loses a resident wave,
/// and no amount of latency hiding from a shorter schedule makes that back.
/// Everything after the pressure test is the generic strategy, unchanged.
bool LGGPUSchedStrategy::tryCandidate(SchedCandidate &Cand,
                                      SchedCandidate &TryCand,
                                      SchedBoundary *Zone) const {
  // Initialize the candidate if needed.
  if (!Cand.isValid()) {
    TryCand.Reason = NodeOrder;
    return true;
  }

  // The comparison below measures excess against the register class limit,
  // which is where allocation fails.  The budget from the machine function info
  // is a tighter number: at or above it a wave stops sharing its SIMD, and the
  // latency hiding that costs cannot be bought back by a shorter schedule.  So
  // the budget decides whether the pressure comparison leads:
  //
  //   region at the budget   pressure first, everything else after it
  //   region below budget    the generic order, where latency is considered
  //   without the pressure term jumping the queue
  //
  // What can be read here is the region's maximum pressure per set
  // (ScheduleDAGMILive::getRegPressure()), not a per-candidate projection:
  // RegPressureTracker::getPressureAfterInst mutates the tracker and this hook
  // is const.  Hence a region-level gate rather than a per-node one.  Without a
  // budget to consult, the pressure-first order is kept, which is the behaviour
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
// The check: schedule, measure, and keep the schedule only if it did not cost
// anything.
//
// AMDGPU's version is GCNScheduleDAGMILive::schedule -> GCNSchedStage::apply,
// with the decision at GCNSchedStrategy.cpp:1667 and the revert at :1778.  What
// is left out here is what is specific to that target -- the SGPR/AGPR
// partition, dynamic VGPR blocks, and the pipeline of reschedule stages.  The
// three steps are the same, because the failure they prevent is the same one: a
// schedule that shortens the critical path by using registers the wave does not
// have.
//===----------------------------------------------------------------------===//

/// Peak pressure this target's wave register file sees in a region.
unsigned
LGGPUScheduleDAGMILive::peakVGPR(const IntervalPressure &Pressure) const {
  const unsigned PSet = vgprPressureSet(TRI);
  if (PSet == ~0u || PSet >= Pressure.MaxSetPressure.size())
    return 0;
  return Pressure.MaxSetPressure[PSet];
}

unsigned LGGPUScheduleDAGMILive::measurePeak() {
  // The peak of the region *before* scheduling, which is what ScheduleDAGMILive
  // computes while building the DAG
  // ("Register pressure for the entire scheduling region before scheduling",
  // MachineScheduler.h).  For the 112-block int8 kernel this reads 25 -- the
  // source order keeps a load next to its use, so very few values are ever live
  // at once -- against 209 after the generic scheduler has hoisted the loads
  // across the region.
  return peakVGPR(getRegPressure());
}

bool LGGPUScheduleDAGMILive::shouldRevert(unsigned Before,
                                          unsigned After) const {
  // No measurement, no decision: leave the schedule alone rather than guess.
  if (Before == 0 || After == 0)
    return false;
  // A schedule that does not raise the region's peak costs nothing, whatever
  // order it chose.
  if (After <= Before)
    return false;

  const unsigned NumVGPRs = LGGPU::VGPRRegClass.getNumRegs();
  // The allocator needs registers of its own to address the spills it creates.
  // The line sits a fixed margin below the register class, and the margin is
  // the one that separates the shipping kernel (215 VGPR, no spilling) from the
  // same kernel scheduled without a check (256 VGPR, twenty-five spill
  // instructions).
  const unsigned Line = NumVGPRs > 16 ? NumVGPRs - 16 : NumVGPRs;
  if (After > Line)
    return true;

  // The rest is AMDGPU's rule (GCNSchedStage::shouldRevertScheduling,
  // GCNSchedStrategy.cpp:1667): a schedule that drops the region below the
  // occupancy the machine function is being compiled for is not worth its
  // shorter critical path. The target occupancy comes from
  // LGGPUMachineFunctionInfo, not from the register class -- the class says how
  // many registers exist (256), the machine function says how many the chip
  // wants to keep resident (two waves here, so 128 per wave).  Those are
  // different numbers and only the second one is a decision.
  const auto *MFI = MF.getInfo<LGGPUMachineFunctionInfo>();
  const unsigned TargetWaves = MFI ? MFI->getOccupancy() : 1;

  // Allocation granularity is 4 registers; below that the count does not change
  // how many waves fit.  Waves are counted against the register file, then
  // capped at the target: a region that fits two waves is as good as one that
  // fits nine, because the machine will not keep nine.
  auto Waves = [NumVGPRs](unsigned Used) {
    const unsigned Granule = (Used + 3) & ~3u;
    return Granule ? NumVGPRs / Granule : NumVGPRs;
  };
  const unsigned WavesBefore = std::min(TargetWaves, Waves(Before));
  const unsigned WavesAfter = std::min(TargetWaves, Waves(After));
  return WavesAfter < WavesBefore;
}

void LGGPUScheduleDAGMILive::revertTo(MachineInstr *) {
  // Put the region back in the order it had, and repair everything the schedule
  // changed on the way: LiveIntervals (handleMove), the undef flags on
  // definitions, and the dead-def flags.  Splicing alone leaves LiveIntervals
  // describing the scheduled order, and the register allocator then dies on the
  // interference it can see in the split editor -- measured:
  // `SplitEditor::splitLiveThroughBlock` "Interference" assertion on this
  // kernel.  AMDGPU's revert does the same four things
  // (GCNSchedStrategy.cpp:1778-1830); the debug-value reshuffling at the end of
  // that function is not reproduced here because this target's kernels carry no
  // DBG_VALUE instructions in the region.
  RegionEnd = RegionBegin;
  for (MachineInstr *MI : SavedOrder) {
    if (MI->isDebugInstr())
      continue;
    if (MI->getIterator() != RegionEnd) {
      BB->splice(RegionEnd, BB, MI);
      LIS->handleMove(*MI, true);
    }
    // Reset read-undef flags; the recompute below puts back the ones that are
    // real.  restoreLivenessFlags clears the stale flags on the defs, then
    // adjustLaneLiveness recomputes both read-undef and the dead/kill flags
    // from LIS at the instruction's new position.
    RegisterOperands RegOpers;
    RegOpers.collect(*MI, *TRI, MRI, ShouldTrackLaneMasks, false);
    if (ShouldTrackLaneMasks) {
      RegisterOperands::restoreLivenessFlags(*MI, *TRI, MRI, *LIS,
                                             ShouldTrackLaneMasks);
      RegOpers.adjustLaneLiveness(*LIS, MRI, *MI);
    } else {
      RegOpers.detectDeadDefs(*MI, *LIS, MRI);
    }
    RegionEnd = MI->getIterator();
    ++RegionEnd;
  }
}

void LGGPUScheduleDAGMILive::schedule() {
  if (::getenv("LGGPU_SCHED_STAGE_TRACE")) {
    errs() << "LGGPU stage: entered schedule(), tracking="
           << isTrackingPressure()
           << " region=" << std::distance(begin(), end())
           << " pset=" << vgprPressureSet(TRI) << "\n";
    const auto &MaxP = getRegPressure().MaxSetPressure;
    errs() << "  region MaxSetPressure:";
    for (unsigned I = 0; I < MaxP.size(); ++I)
      if (MaxP[I])
        errs() << " [" << I << ":" << TRI->getRegPressureSetName(I) << "="
               << MaxP[I] << "]";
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

  // A bottom-up schedule accumulates the pressure it creates in BotPressure and
  // a top-down one in TopPressure; the larger of the two is what the allocator
  // will see.
  const unsigned After =
      std::max(peakVGPR(getBotPressure()), peakVGPR(getTopPressure()));

  if (::getenv("LGGPU_SCHED_STAGE_TRACE")) {
    errs() << "LGGPU stage: saved=" << SavedOrder.size() << " before=" << Before
           << " after=" << After << " revert=" << shouldRevert(Before, After)
           << "\n";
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
