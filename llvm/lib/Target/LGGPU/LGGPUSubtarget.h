//===-- LGGPUSubtarget.h - Define Subtarget for LGGPU -----------*- C++ -*-===//
#ifndef LLVM_LIB_TARGET_LGGPU_LGGPUSUBTARGET_H
#define LLVM_LIB_TARGET_LGGPU_LGGPUSUBTARGET_H

#include "LGGPUFrameLowering.h"
#include "LGGPUISelLowering.h"
#include "LGGPUInstrInfo.h"
#include "LGGPUSelectionDAGInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/Target/TargetMachine.h"

#define GET_SUBTARGETINFO_HEADER
#include "LGGPUGenSubtargetInfo.inc"

namespace llvm {

class LGGPUTargetMachine;

class LGGPUSubtarget : public LGGPUGenSubtargetInfo {
  bool HasLG200 = false;
  bool HasLG210 = false;

  LGGPUInstrInfo InstrInfo;
  LGGPURegisterInfo RegInfo;
  LGGPUFrameLowering FrameLowering;
  LGGPUTargetLowering TLInfo;
  LGGPUSelectionDAGInfo TSInfo;
  const LGGPUTargetMachine &TM;

public:
  LGGPUSubtarget(const Triple &TT, StringRef CPU, StringRef FS,
                 const LGGPUTargetMachine &TM, const TargetOptions &Options,
                 CodeModel::Model CM, CodeGenOptLevel OL);

  void ParseSubtargetFeatures(StringRef CPU, StringRef TuneCPU, StringRef FS);

  // The base class returns false and this target never overrode it, so the machine scheduler's
  // runOnMachineFunction returned immediately and the scheduling model was never consulted.  With this the pass
  // runs; whether the model then changes the schedule is a separate question (see LGGPUSchedule.td).
  bool enableMachineScheduler() const override { return true; }

  // The selection scheduler asks for instruction itineraries and assigns every node latency 1 when there are none
  // (ScheduleDAGSDNodes.cpp: "if (!InstrItins || InstrItins->isEmpty()) ... SU->Latency = 1").  This target had none,
  // because it describes its instructions with a SchedModel and InstrItinData is a separate, itinerary-keyed table --
  // which is why changing a measured latency never changed the emitted order.
  //
  // Rather than writing the numbers a second time, the itinerary is derived from the SchedModel at first use: one stage
  // per scheduling class, whose cycle count is that class's latency as the model computes it.  The measured value
  // therefore still has exactly one source (the generated model, which the generator fills from isa.tsv), and this only
  // presents it through the interface that this consumer reads.
  const InstrItineraryData *getInstrItineraryData() const override;

  // The itinerary above is only consulted by a scheduler that computes latencies at all.  Returning true here (the base
  // class default) makes SelectionDAGISel use the source-list scheduler, which exists to hand ordering to the machine
  // scheduler and forces unit latencies; the machine scheduler then receives an order that instruction selection never
  // tried to optimise.  False selects a real list scheduler, and with the itinerary in place that scheduler now sees the
  // measured latencies instead of a constant.
  bool enableMachineSchedDefaultSched() const override { return false; }

  // ---- register budget -------------------------------------------------
  //
  // These two quantities belong to the chip, not to a kernel and not to a scheduler, so they live here rather than in the
  // machine-function info that consumes them.  The reason to have them as accessors at all, when the value is currently the
  // same for every processor this backend defines, is that a register file is exactly the kind of thing that differs
  // between ISA versions (the way AMDGPU's gfx11/gfx12 differ in their VGPR accounting), and a caller that reads the chip
  // through an accessor does not have to change when one appears.
  //
  // Both defined processors share the register class in generated/LGGPURegisterInfo.td (V0..V255), so the count below is a
  // property of that definition and not a guess per chip.  When a processor with a different file appears, this is the one
  // place that has to learn about it -- and nothing should be added here ahead of the evidence.

  /// VGPRs one SIMD holds.
  unsigned getVGPRsPerSIMD() const { return 256; }

  /// Waves the target wants resident on one SIMD; the per-wave budget is VGPRsPerSIMD / this.
  unsigned getDefaultOccupancy() const { return 2; }


  const LGGPUInstrInfo *getInstrInfo() const override { return &InstrInfo; }
  const LGGPURegisterInfo *getRegisterInfo() const override {
    return &RegInfo;
  }
  const TargetFrameLowering *getFrameLowering() const override {
    return &FrameLowering;
  }
  const TargetLowering *getTargetLowering() const override {
    return &TLInfo;
  }
  const SelectionDAGTargetInfo *getSelectionDAGInfo() const override {
    return &TSInfo;
  }

  bool hasLG200() const { return HasLG200; }
  bool hasLG210() const { return HasLG210; }

  const LGGPUTargetMachine &getTargetMachine() const { return TM; }

private:
  // Storage for the itinerary view of the scheduling model, built on first use.  Mutable because the accessor is const
  // and the pipeline asks for it once per function.
  mutable InstrItineraryData ItinData;
  mutable SmallVector<InstrStage, 32> ItinStages;
  mutable SmallVector<InstrItinerary, 32> ItinTable;
};

} // namespace llvm

#endif
