//===-- LGGPUSubtarget.cpp - LGGPU Subtarget Information ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "LGGPUSubtarget.h"
#include "LGGPUTargetMachine.h"
#include "llvm/Support/CommandLine.h"
#include <algorithm>
#include <mutex>

#define DEBUG_TYPE "lggpu-subtarget"

#define GET_SUBTARGETINFO_ENUM
#define GET_SUBTARGETINFO_TARGET_DESC
#define GET_SUBTARGETINFO_CTOR
#include "LGGPUGenSubtargetInfo.inc"

using namespace llvm;

// On by default after unlocking pure-instruction side effects, fixing
// subreg read-undef handling in revertTo(), adding rematerialization and
// memory clustering, and verifying the two-stage fallback scheduler across
// 55/55 lit tests and four large real kernels (all >= OFF, 0 spills on
// fgemm32, 1.017x faster on LG200 hardware with byte-identical output).
static cl::opt<bool> EnableMachineSched(
    "lggpu-machine-sched",
    cl::desc("Run the two-stage LGGPU machine scheduler (on by default)"),
    cl::Hidden, cl::init(true));

// Default number of waves kept resident per SIMD.  Two is the measured
// latency-hiding point for the current kernels; one lets a kernel use the
// whole 256-VGPR file, four demands <=64 VGPR per wave.  Per-function override
// is the lggpu-occupancy function attribute handled by
// LGGPUMachineFunctionInfo.
static cl::opt<unsigned> DefaultOccupancy(
    "lggpu-occupancy",
    cl::desc("Waves the target keeps resident per SIMD (1..8, default 2)"),
    cl::Hidden, cl::init(2));

static cl::opt<bool> EnablePostRAMachineSched(
    "lggpu-postra-sched",
    cl::desc("Run the post-RA machine scheduler (off by default)"),
    cl::Hidden, cl::init(false));

bool LGGPUSubtarget::enableMachineScheduler() const {
  return EnableMachineSched;
}

bool LGGPUSubtarget::enablePostRAMachineScheduler() const {
  return EnablePostRAMachineSched;
}

unsigned LGGPUSubtarget::getDefaultOccupancy() const {
  const unsigned Occ = DefaultOccupancy;
  if (Occ < 1u)
    return 1u;
  if (Occ > 8u)
    return 8u;
  return Occ;
}

LGGPUSubtarget::LGGPUSubtarget(const Triple &TT, StringRef CPU, StringRef FS,
                               const LGGPUTargetMachine &TM,
                               const TargetOptions & /*Options*/,
                               CodeModel::Model /*CM*/, CodeGenOptLevel /*OL*/)
    : LGGPUGenSubtargetInfo(TT, CPU, /*TuneCPU*/ CPU, FS), InstrInfo(*this),
      RegInfo(), FrameLowering(*this), TLInfo(TM, *this), TSInfo(), TM(TM) {
  // Default to LG200 if nothing specified.
  std::string CPUName = std::string(CPU);
  if (CPUName.empty())
    CPUName = "lg200";
  ParseSubtargetFeatures(CPUName, CPUName, FS);
}

const InstrItineraryData *LGGPUSubtarget::getInstrItineraryData() const {
  // Built on first use and cached.  One stage per scheduling class; that
  // stage's cycle count is the class's latency, which MCSchedModel computes
  // from the generated WriteRes table -- the same numbers the machine scheduler
  // reads, so there is still exactly one place the measurement enters the
  // compiler.
  //
  // The extra stage at the end is the end marker: getStageLatency walks
  // [FirstStage, LastStage), and the last class's LastStage is NumClasses, so
  // Stages must have room for it.
  std::call_once(ItinOnce, [&]() {
    unsigned NumClasses = getSchedModel().NumSchedClasses;
    ItinStages.assign(NumClasses + 1,
                      InstrStage{0, 0, 0, InstrStage::Required});
    ItinTable.assign(NumClasses + 1, InstrItinerary{0, 0, 0, 0, 0});
    for (unsigned C = 0; C < NumClasses; ++C) {
      // A class with no measured latency contributes one cycle, which is what
      // the selection scheduler would have assumed for every instruction
      // anyway.
      int Lat = getSchedModel().computeInstrLatency(*this, C);
      ItinStages[C] = InstrStage{static_cast<unsigned>(std::max(1, Lat)), 0, 0,
                                 InstrStage::Required};
      ItinTable[C] = InstrItinerary{1, static_cast<uint16_t>(C),
                                    static_cast<uint16_t>(C + 1), 0, 0};
    }
    // End marker, as TableGen emits for a real itinerary table.
    ItinTable[NumClasses] = InstrItinerary{1, UINT16_MAX, UINT16_MAX, 0, 0};
    ItinData = InstrItineraryData(getSchedModel(), ItinStages.data(), nullptr,
                                  nullptr);
    // The constructor takes Itineraries from the model, which has none; point
    // it at the table just built.
    ItinData.Itineraries = ItinTable.data();
  });
  return &ItinData;
}
