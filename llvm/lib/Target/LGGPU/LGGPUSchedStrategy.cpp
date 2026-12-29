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
#include "llvm/ADT/SmallSet.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/RegisterPressure.h"
#include "llvm/CodeGen/ScheduleDAGMutation.h"
#include "llvm/Support/CommandLine.h"

#define GET_INSTRINFO_ENUM
#include "LGGPUGenInstrInfo.inc"

using namespace llvm;

#define DEBUG_TYPE "machine-scheduler"

static cl::opt<bool> EnableIGroupLP(
    "lggpu-sched-igrouplp", cl::init(true), cl::Hidden,
    cl::desc("Interleave shared-memory loads with FMA/MMA compute groups via "
             "acyclic DAG mutation (modelled on AMDGPUIGroupLP)"));

static cl::opt<bool> BatchLoads(
    "lggpu-sched-batch-loads", cl::init(true), cl::Hidden,
    cl::desc("Prefer issuing independent loads early while under the VGPR "
             "budget so completion CHECKs coalesce and latency is hidden"));

/// True when \p SU is a flat/buffer memory load whose latency benefits from
/// batching ahead of its first consumer.
static bool isBatchableLoad(const SUnit *SU) {
  const MachineInstr *MI = SU ? SU->getInstr() : nullptr;
  return MI && MI->mayLoad() && !MI->mayStore() && !MI->hasUnmodeledSideEffects();
}

/// True when \p SU directly consumes the result of a batchable load in \p DAG.
static bool consumesBatchableLoad(const SUnit *SU) {
  if (!SU)
    return false;
  for (const SDep &Pred : SU->Preds)
    if (Pred.getKind() == SDep::Data && isBatchableLoad(Pred.getSUnit()))
      return true;
  return false;
}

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
bool LGGPUMaxOccupancySchedStrategy::tryCandidate(SchedCandidate &Cand,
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
  if (DAG->isTrackingPressure()) {
    // Always avoid exceeding the VGPR pressure-set limit (which
    // LGGPURegisterInfo caps to MFI->getVGPRBudget()).  Gating this on the
    // region's initial peak allowed a low-pressure region to hoist loads
    // straight past the budget before the excess check even turned on.
    if (tryPressure(TryCand.RPDelta.Excess, Cand.RPDelta.Excess, TryCand, Cand,
                    RegExcess, TRI, DAG->MF))
      return TryCand.Reason != NoCand;
  }

  // Bias PhysReg defs/copies (e.g. SCC, VCC, ABI registers) close to their
  // uses/defs, matching AMDGPU GCNSchedStrategy.
  if (tryGreater(biasPhysReg(TryCand.SU, TryCand.AtTop),
                 biasPhysReg(Cand.SU, Cand.AtTop), TryCand, Cand, PhysReg))
    return TryCand.Reason != NoCand;

  if (DAG->isTrackingPressure()) {
    // When the region is already at or above its per-wave budget, keep
    // critical-max pressure ahead of latency heuristics to reduce spilling
    // and avoid pointless reverts.
    const auto *MFI = DAG->MF.getInfo<LGGPUMachineFunctionInfo>();
    bool AtBudget = false;
    if (MFI) {
      const unsigned PSet = vgprPressureSet(TRI);
      const std::vector<unsigned> &MaxP = DAG->getRegPressure().MaxSetPressure;
      if (PSet != ~0u && PSet < MaxP.size())
        AtBudget = MaxP[PSet] >= MFI->getVGPRBudget();
    }
    if (AtBudget &&
        tryPressure(TryCand.RPDelta.CriticalMax, Cand.RPDelta.CriticalMax,
                    TryCand, Cand, RegCritical, TRI, DAG->MF))
      return TryCand.Reason != NoCand;

    // Honor load/store clusters built by createLoadClusterDAGMutation /
    // createStoreClusterDAGMutation when under the VGPR budget.
    if (!AtBudget) {
      unsigned CandZoneCluster = Cand.AtTop ? TopClusterID : BotClusterID;
      unsigned TryCandZoneCluster =
          TryCand.AtTop ? TopClusterID : BotClusterID;
      bool CandIsClusterSucc =
          isTheSameCluster(CandZoneCluster, Cand.SU->ParentClusterIdx);
      bool TryCandIsClusterSucc =
          isTheSameCluster(TryCandZoneCluster, TryCand.SU->ParentClusterIdx);
      if (tryGreater(TryCandIsClusterSucc, CandIsClusterSucc, TryCand, Cand,
                     Cluster))
        return TryCand.Reason != NoCand;
    }

    // While register pressure is still below the occupancy budget, cluster
    // independent loads ahead of load consumers in both scheduling zones.
    // On LG200 the completion CHECK pass places a wait before the first
    // consumer of pending loads; generic bottom-up scheduling interleaves
    // load/use pairs and multiplies CHECK waits (e.g. 22 -> 194 on pruw7lpw).
    // Any region pushed past the VGPR line or adding CHECKs is reverted by
    // LGGPUScheduleDAGMILive::shouldRevert().
    if (BatchLoads && AllowBatchLoads && !AtBudget && Zone) {
      const bool TryIsLoad = isBatchableLoad(TryCand.SU);
      const bool CandIsLoad = isBatchableLoad(Cand.SU);
      if (TryIsLoad != CandIsLoad) {
        const bool PreferTry = Zone->isTop() ? TryIsLoad : !TryIsLoad;
        if (PreferTry) {
          TryCand.Reason = NodeOrder;
          return true;
        }
        return false;
      }

      const bool TryUsesLoad = consumesBatchableLoad(TryCand.SU);
      const bool CandUsesLoad = consumesBatchableLoad(Cand.SU);
      if (TryUsesLoad != CandUsesLoad) {
        const bool PreferTry = Zone->isTop() ? !TryUsesLoad : TryUsesLoad;
        if (PreferTry) {
          TryCand.Reason = NodeOrder;
          return true;
        }
        return false;
      }
    }
  }

  // Respect weak/artificial ordering edges (e.g. from LGGPUIGroupLPMutation).
  if (Zone &&
      tryLess(getWeakLeft(TryCand.SU, TryCand.AtTop),
              getWeakLeft(Cand.SU, Cand.AtTop), TryCand, Cand, Weak))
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

LGGPUScheduleDAGMILive::RegionMetrics
LGGPUScheduleDAGMILive::measureRegion() const {
  RegionMetrics M;
  if (RegionBegin == RegionEnd)
    return M;
  // Walk the current region order directly with a fresh tracker instead of
  // reading getRegPressure() (which has not been rebuilt for this region when
  // called before ScheduleDAGMILive::schedule(), so it reports the *previous*
  // region's pressure) or max(getBotPressure(), getTopPressure()) (which can
  // miss the combined peak where bottom-up and top-down scheduling meet).
  IntervalPressure Pressure;
  RegPressureTracker Tracker(Pressure);
  Tracker.init(&MF, RegClassInfo, LIS, BB, LiveRegionEnd, ShouldTrackLaneMasks,
               /*TrackUntiedDefs=*/true);
  // Stop cleanly at RegionBegin without receding past the start of the region.
  while (Tracker.getPos() != RegionBegin) {
    Tracker.recede();
    if (Tracker.getPos() == BB->begin())
      break;
  }
  Tracker.closeRegion();
  M.PeakVGPR = peakVGPR(Pressure);

  // Estimate how many completion CHECK waits LGGPUFlatLoadFence (late mode)
  // will emit for pending loads in this region order: each CHECK drains all
  // currently pending loads when their first consumer appears.
  SmallSet<Register, 32> PendingLoads;
  for (auto I = RegionBegin; I != RegionEnd; ++I) {
    if (I->isDebugInstr() || I->isPseudo())
      continue;
    bool Drained = false;
    if (!PendingLoads.empty()) {
      for (const MachineOperand &MO : I->uses()) {
        if (!MO.isReg() || !MO.getReg().isValid())
          continue;
        const Register R = MO.getReg();
        for (Register P : PendingLoads) {
          if (TRI->regsOverlap(P, R)) {
            ++M.EstChecks;
            PendingLoads.clear();
            Drained = true;
            break;
          }
        }
        if (Drained)
          break;
      }
    }
    if (I->mayLoad() && !I->mayStore()) {
      for (const MachineOperand &MO : I->defs()) {
        if (MO.isReg() && MO.getReg().isValid())
          PendingLoads.insert(MO.getReg());
      }
    }
  }
  return M;
}

bool LGGPUScheduleDAGMILive::shouldRevert(const RegionMetrics &Before,
                                          const RegionMetrics &After) const {
  // No measurement, no decision: leave the schedule alone rather than guess.
  if (After.PeakVGPR == 0)
    return false;

  const auto &ST = MF.getSubtarget<LGGPUSubtarget>();
  const unsigned NumVGPRs = ST.getVGPRsPerSIMD();
  const unsigned Margin = ST.getSpillVGPRMargin();
  // The allocator needs registers of its own to address the spills it creates.
  // The line sits a fixed margin below the register class, and the margin is
  // the one that separates the shipping kernel (215 VGPR, no spilling) from the
  // same kernel scheduled without a check (256 VGPR, twenty-five spill
  // instructions).
  const unsigned Line = NumVGPRs > Margin ? NumVGPRs - Margin : NumVGPRs;
  // Always keep a schedule that pulls a spilling/over-limit region back below
  // the safe VGPR line (e.g. 3940ys6g: 256 VGPR / 40 spills -> 224 / 0).
  if (Before.PeakVGPR > Line && After.PeakVGPR <= Line)
    return false;
  if (After.PeakVGPR > Line && After.PeakVGPR > Before.PeakVGPR)
    return true;

  // Reject a schedule that explodes completion CHECK waits unless it rescued
  // an over-limit/spilling region above (handled by the early return above).
  // Trading 7 VGPRs inside the same occupancy band for +173 CHECKs (pruw7lpw
  // stage2: 16 -> 189) is catastrophic on LG200.
  if (After.EstChecks > Before.EstChecks)
    return true;

  // Reject a schedule that raises VGPR pressure without reducing CHECK waits.
  if (After.PeakVGPR > Before.PeakVGPR && After.EstChecks >= Before.EstChecks)
    return true;

  // A schedule that does not raise the region's peak and does not add CHECK
  // waits is free to keep.
  if (After.PeakVGPR <= Before.PeakVGPR)
    return false;

  // The rest is AMDGPU's rule (GCNSchedStage::shouldRevertScheduling,
  // GCNSchedStrategy.cpp:1667): a schedule that drops the region below the
  // occupancy the machine function is being compiled for is not worth its
  // shorter critical path.
  const auto *MFI = MF.getInfo<LGGPUMachineFunctionInfo>();
  const unsigned TargetWaves = MFI ? MFI->getOccupancy() : 1;
  const unsigned GranuleStep = ST.getVGPRAllocGranule();

  auto Waves = [NumVGPRs, GranuleStep](unsigned Used) {
    const unsigned Mask = GranuleStep - 1;
    const unsigned Granule = (Used + Mask) & ~Mask;
    return Granule ? NumVGPRs / Granule : NumVGPRs;
  };
  const unsigned WavesBefore = std::min(TargetWaves, Waves(Before.PeakVGPR));
  const unsigned WavesAfter = std::min(TargetWaves, Waves(After.PeakVGPR));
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
  if (SavedOrder.empty())
    return;
  bool UpdatedBegin = false;
  RegionEnd = RegionBegin;
  for (MachineInstr *MI : SavedOrder) {
    if (MI->isDebugInstr())
      continue;
    if (MI->getIterator() != RegionEnd) {
      BB->splice(RegionEnd, BB, MI);
      LIS->handleMove(*MI, true);
    }
    if (!UpdatedBegin) {
      RegionBegin = MI->getIterator();
      UpdatedBegin = true;
    }
    // Reset read-undef flags only when lane-mask tracking will recompute them
    // via adjustLaneLiveness(); otherwise clearing undef strips subreg
    // read-undef markers (e.g. `%368.sub0 = ...`) and fails verification with
    // "No live segment at use".
    if (ShouldTrackLaneMasks) {
      for (auto &Op : MI->all_defs())
        Op.setIsUndef(false);
    }
    RegisterOperands RegOpers;
    RegOpers.collect(*MI, *TRI, MRI, ShouldTrackLaneMasks, false);
    if (ShouldTrackLaneMasks) {
      SlotIndex SlotIdx = LIS->getInstructionIndex(*MI).getRegSlot();
      RegOpers.adjustLaneLiveness(*LIS, MRI, SlotIdx, MI);
    } else {
      RegOpers.detectDeadDefs(*MI, *LIS);
    }
    RegionEnd = std::next(MI->getIterator());
  }
}

void LGGPUScheduleDAGMILive::schedule() {
  if (::getenv("LGGPU_SCHED_STAGE_TRACE")) {
    errs() << "LGGPU stage: entered schedule(), tracking="
           << isTrackingPressure()
           << " region=" << std::distance(begin(), end())
           << " pset=" << vgprPressureSet(TRI) << "\n";
  }
  if (!isTrackingPressure()) {
    ScheduleDAGMILive::schedule();
    return;
  }

  auto *Strat = EnableTwoStage
                    ? static_cast<LGGPUMaxOccupancySchedStrategy *>(
                          SchedImpl.get())
                    : nullptr;
  if (Strat)
    Strat->setAllowBatchLoads(true);

  const RegionMetrics Before = measureRegion();

  // Record what to go back to.
  SavedOrder.clear();
  for (auto I = begin(), E = end(); I != E; ++I)
    SavedOrder.push_back(&*I);

  ScheduleDAGMILive::schedule();

  const RegionMetrics After1 = measureRegion();
  const bool Revert1 = shouldRevert(Before, After1);

  if (::getenv("LGGPU_SCHED_STAGE_TRACE")) {
    errs() << "LGGPU stage: saved=" << SavedOrder.size()
           << " before=" << Before.PeakVGPR << " after=" << After1.PeakVGPR
           << " chk=" << Before.EstChecks << "->" << After1.EstChecks
           << " revert=" << Revert1 << "\n";
  }

  if (!Revert1)
    return;

  revertTo(nullptr);

  // Stage 2 (modelled on AMDGPU's multi-stage GCNSchedStage fallback): if
  // load-batching spiked pressure or added CHECK waits, retry once with pure
  // pressure-first scheduling before giving up and keeping source order.
  if (BatchLoads && Strat) {
    Strat->setAllowBatchLoads(false);
    // Reset the DAG's region pointers and SUnit state before scheduling the
    // reverted region a second time.
    const unsigned NumInstrs =
        static_cast<unsigned>(std::distance(RegionBegin, RegionEnd));
    enterRegion(BB, RegionBegin, RegionEnd, NumInstrs);
    ScheduleDAGMILive::schedule();
    const RegionMetrics After2 = measureRegion();
    const bool Revert2 = shouldRevert(Before, After2);
    Strat->setAllowBatchLoads(true);

    if (::getenv("LGGPU_SCHED_STAGE_TRACE")) {
      errs() << "LGGPU stage2: saved=" << SavedOrder.size()
             << " before=" << Before.PeakVGPR << " after=" << After2.PeakVGPR
             << " chk=" << Before.EstChecks << "->" << After2.EstChecks
             << " revert=" << Revert2 << "\n";
    }

    if (!Revert2) {
      SavedOrder.clear();
      return;
    }
    revertTo(nullptr);
  }
  SavedOrder.clear();
}

namespace {
class LGGPUIGroupLPMutation final : public ScheduleDAGMutation {
  static bool isSMRead(const SUnit &SU) {
    const MachineInstr *MI = SU.getInstr();
    if (!MI || !MI->mayLoad() || MI->mayStore())
      return false;
    switch (MI->getOpcode()) {
    case LGGPU::LOAD_SM_B32:
    case LGGPU::LOAD_SM_B64:
    case LGGPU::LOAD_SM_I8:
    case LGGPU::LOAD_SM_I16:
    case LGGPU::LOAD_SM_U8:
    case LGGPU::LOAD_SM_U16:
    case LGGPU::LOAD_SM_SWIZZLE_B64:
    case LGGPU::LOAD_SM_MATRIX_X1:
    case LGGPU::LOAD_SM_MATRIX_X2:
    case LGGPU::LOAD_SM_MATRIX_X4:
      return true;
    default:
      return false;
    }
  }

  static bool isMatrixOrFMA(const SUnit &SU) {
    const MachineInstr *MI = SU.getInstr();
    if (!MI)
      return false;
    switch (MI->getOpcode()) {
    case LGGPU::V_FMA_F32:
    case LGGPU::V_FMA_LEGACY_F32:
    case LGGPU::V_MAC_F32:
    case LGGPU::V_MAC_IMM_F32:
    case LGGPU::MMA323216_I8_I8_ACC:
    case LGGPU::MMA323216_I8_U8_ACC:
    case LGGPU::MMA323216_U8_I8_ACC:
    case LGGPU::MMA323216_U8_U8_ACC:
    case LGGPU::V_MMA_8816_I8_I8_I32:
    case LGGPU::V_MMA_8816_I8_U8_I32:
    case LGGPU::V_MMA_8816_U8_I8_I32:
    case LGGPU::V_MMA_8816_U8_U8_I32:
      return true;
    default:
      return false;
    }
  }

public:
  void apply(ScheduleDAGInstrs *DAG) override {
    if (!EnableIGroupLP)
      return;
    SmallVector<SUnit *, 32> SMReads, Computes;
    for (SUnit &SU : DAG->SUnits) {
      if (isSMRead(SU))
        SMReads.push_back(&SU);
      else if (isMatrixOrFMA(SU))
        Computes.push_back(&SU);
    }
    if (SMReads.size() < 2 || Computes.size() < 4)
      return;

    // Interleave one SM read after every 4 compute instructions using
    // acyclic weak artificial edges (safe against cycles via Topo check).
    constexpr unsigned GroupStride = 4;
    for (size_t I = 0; I < SMReads.size(); ++I) {
      const size_t ComputeIdx = (I + 1) * GroupStride - 1;
      if (ComputeIdx >= Computes.size())
        break;
      SUnit *C = Computes[ComputeIdx];
      SUnit *R = SMReads[I];
      if (C != R && DAG->canAddEdge(R, C))
        DAG->addEdge(R, SDep(C, SDep::Artificial));
    }
  }
};
} // namespace

std::unique_ptr<ScheduleDAGMutation> llvm::createLGGPUIGroupLPMutation() {
  return std::make_unique<LGGPUIGroupLPMutation>();
}

namespace {
class LGGPUBarrierLatencyMutation final : public ScheduleDAGMutation {
public:
  void apply(ScheduleDAGInstrs *DAG) override {
    for (SUnit &SU : DAG->SUnits) {
      const MachineInstr *MI = SU.getInstr();
      if (!MI || !MI->isBarrier())
        continue;
      // Mirror AMDGPUBarrierLatencyDAGMutation: give incoming memory/control
      // edges to a barrier extra latency so preceding stores/loads are issued
      // earlier instead of bunching up right before the rendezvous.
      for (SDep &Pred : SU.Preds) {
        if (Pred.getKind() == SDep::Data || Pred.isCtrl())
          Pred.setLatency(std::max<unsigned>(Pred.getLatency(), 40));
      }
    }
  }
};
} // namespace

std::unique_ptr<ScheduleDAGMutation> llvm::createLGGPUBarrierLatencyMutation() {
  return std::make_unique<LGGPUBarrierLatencyMutation>();
}

// Mirrors AMDGPU GCNMaxILPSchedStrategy::tryCandidate (GCNSchedStrategy.cpp:704).
bool LGGPUMaxILPSchedStrategy::tryCandidate(SchedCandidate &Cand,
                                            SchedCandidate &TryCand,
                                            SchedBoundary *Zone) const {
  if (!Cand.isValid()) {
    TryCand.Reason = NodeOrder;
    return true;
  }

  // Avoid spilling by exceeding the register limit.
  if (DAG->isTrackingPressure() &&
      tryPressure(TryCand.RPDelta.Excess, Cand.RPDelta.Excess, TryCand, Cand,
                  RegExcess, TRI, DAG->MF))
    return TryCand.Reason != NoCand;

  // Bias PhysReg defs and copies close to their uses/defs.
  if (tryGreater(biasPhysReg(TryCand.SU, TryCand.AtTop),
                 biasPhysReg(Cand.SU, Cand.AtTop), TryCand, Cand, PhysReg))
    return TryCand.Reason != NoCand;

  bool SameBoundary = Zone != nullptr;
  if (SameBoundary) {
    if (tryLess(Zone->getLatencyStallCycles(TryCand.SU),
                Zone->getLatencyStallCycles(Cand.SU), TryCand, Cand, Stall))
      return TryCand.Reason != NoCand;

    TryCand.initResourceDelta(DAG, SchedModel);
    if (tryLess(TryCand.ResDelta.CritResources, Cand.ResDelta.CritResources,
                TryCand, Cand, ResourceReduce))
      return TryCand.Reason != NoCand;
    if (tryGreater(TryCand.ResDelta.DemandedResources,
                   Cand.ResDelta.DemandedResources, TryCand, Cand,
                   ResourceDemand))
      return TryCand.Reason != NoCand;

    if (tryLatency(TryCand, Cand, *Zone))
      return TryCand.Reason != NoCand;

    if (tryLess(getWeakLeft(TryCand.SU, TryCand.AtTop),
                getWeakLeft(Cand.SU, Cand.AtTop), TryCand, Cand, Weak))
      return TryCand.Reason != NoCand;
  }

  unsigned CandZoneCluster = Cand.AtTop ? TopClusterID : BotClusterID;
  unsigned TryCandZoneCluster = TryCand.AtTop ? TopClusterID : BotClusterID;
  bool CandIsClusterSucc =
      isTheSameCluster(CandZoneCluster, Cand.SU->ParentClusterIdx);
  bool TryCandIsClusterSucc =
      isTheSameCluster(TryCandZoneCluster, TryCand.SU->ParentClusterIdx);
  if (tryGreater(TryCandIsClusterSucc, CandIsClusterSucc, TryCand, Cand,
                 Cluster))
    return TryCand.Reason != NoCand;

  if (DAG->isTrackingPressure() &&
      tryPressure(TryCand.RPDelta.CriticalMax, Cand.RPDelta.CriticalMax,
                  TryCand, Cand, RegCritical, TRI, DAG->MF))
    return TryCand.Reason != NoCand;

  if (DAG->isTrackingPressure() &&
      tryPressure(TryCand.RPDelta.CurrentMax, Cand.RPDelta.CurrentMax, TryCand,
                  Cand, RegMax, TRI, DAG->MF))
    return TryCand.Reason != NoCand;

  if (SameBoundary) {
    if ((Zone->isTop() && TryCand.SU->NodeNum < Cand.SU->NodeNum) ||
        (!Zone->isTop() && TryCand.SU->NodeNum > Cand.SU->NodeNum)) {
      TryCand.Reason = NodeOrder;
      return true;
    }
  }
  return false;
}

// Mirrors AMDGPU GCNMaxMemoryClauseSchedStrategy::tryCandidate
// (GCNSchedStrategy.cpp:806): PhysReg -> RegExcess -> RegCritical -> Cluster
// -> acyclic latency -> batchable load clustering -> GenericScheduler.
bool LGGPUMaxMemClauseSchedStrategy::tryCandidate(SchedCandidate &Cand,
                                                  SchedCandidate &TryCand,
                                                  SchedBoundary *Zone) const {
  if (!Cand.isValid()) {
    TryCand.Reason = NodeOrder;
    return true;
  }

  if (tryGreater(biasPhysReg(TryCand.SU, TryCand.AtTop),
                 biasPhysReg(Cand.SU, Cand.AtTop), TryCand, Cand, PhysReg))
    return TryCand.Reason != NoCand;

  if (DAG->isTrackingPressure()) {
    if (tryPressure(TryCand.RPDelta.Excess, Cand.RPDelta.Excess, TryCand, Cand,
                    RegExcess, TRI, DAG->MF))
      return TryCand.Reason != NoCand;

    if (tryPressure(TryCand.RPDelta.CriticalMax, Cand.RPDelta.CriticalMax,
                    TryCand, Cand, RegCritical, TRI, DAG->MF))
      return TryCand.Reason != NoCand;
  }

  unsigned CandZoneCluster = Cand.AtTop ? TopClusterID : BotClusterID;
  unsigned TryCandZoneCluster = TryCand.AtTop ? TopClusterID : BotClusterID;
  bool CandIsClusterSucc =
      isTheSameCluster(CandZoneCluster, Cand.SU->ParentClusterIdx);
  bool TryCandIsClusterSucc =
      isTheSameCluster(TryCandZoneCluster, TryCand.SU->ParentClusterIdx);
  if (tryGreater(TryCandIsClusterSucc, CandIsClusterSucc, TryCand, Cand,
                 Cluster))
    return TryCand.Reason != NoCand;

  if (Zone) {
    if (Rem.IsAcyclicLatencyLimited && !Zone->getCurrMOps() &&
        tryLatency(TryCand, Cand, *Zone))
      return TryCand.Reason != NoCand;

    const bool TryIsLoad = isBatchableLoad(TryCand.SU);
    const bool CandIsLoad = isBatchableLoad(Cand.SU);
    if (TryIsLoad != CandIsLoad) {
      if (Zone->isTop() ? TryIsLoad : !TryIsLoad) {
        TryCand.Reason = NodeOrder;
        return true;
      }
      return false;
    }
    const bool TryUsesLoad = consumesBatchableLoad(TryCand.SU);
    const bool CandUsesLoad = consumesBatchableLoad(Cand.SU);
    if (TryUsesLoad != CandUsesLoad) {
      if (Zone->isTop() ? !TryUsesLoad : TryUsesLoad) {
        TryCand.Reason = NodeOrder;
        return true;
      }
      return false;
    }
  }
  return GenericScheduler::tryCandidate(Cand, TryCand, Zone);
}

bool LGGPUMinRegSchedStrategy::tryCandidate(SchedCandidate &Cand,
                                            SchedCandidate &TryCand,
                                            SchedBoundary *Zone) const {
  if (!Cand.isValid()) {
    TryCand.Reason = NodeOrder;
    return true;
  }
  if (DAG->isTrackingPressure()) {
    if (tryPressure(TryCand.RPDelta.Excess, Cand.RPDelta.Excess, TryCand, Cand,
                    RegExcess, TRI, DAG->MF))
      return TryCand.Reason != NoCand;
    if (tryPressure(TryCand.RPDelta.CriticalMax, Cand.RPDelta.CriticalMax,
                    TryCand, Cand, RegCritical, TRI, DAG->MF))
      return TryCand.Reason != NoCand;
    if (tryPressure(TryCand.RPDelta.CurrentMax, Cand.RPDelta.CurrentMax,
                    TryCand, Cand, RegMax, TRI, DAG->MF))
      return TryCand.Reason != NoCand;
  }
  if (tryGreater(biasPhysReg(TryCand.SU, TryCand.AtTop),
                 biasPhysReg(Cand.SU, Cand.AtTop), TryCand, Cand, PhysReg))
    return TryCand.Reason != NoCand;
  if (Zone &&
      tryLess(getWeakLeft(TryCand.SU, TryCand.AtTop),
              getWeakLeft(Cand.SU, Cand.AtTop), TryCand, Cand, Weak))
    return TryCand.Reason != NoCand;
  return GenericScheduler::tryCandidate(Cand, TryCand, Zone);
}
