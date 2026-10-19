//===-- LGGPUSubtarget.cpp - LGGPU Subtarget Information ------------------===//
#include "LGGPUSubtarget.h"
#include "LGGPUTargetMachine.h"

#define DEBUG_TYPE "lggpu-subtarget"

#define GET_SUBTARGETINFO_ENUM
#define GET_SUBTARGETINFO_TARGET_DESC
#define GET_SUBTARGETINFO_CTOR
#include "LGGPUGenSubtargetInfo.inc"

using namespace llvm;

LGGPUSubtarget::LGGPUSubtarget(const Triple &TT, StringRef CPU, StringRef FS,
                                const LGGPUTargetMachine &TM,
                                const TargetOptions & /*Options*/,
                                CodeModel::Model /*CM*/,
                                CodeGenOptLevel /*OL*/)
    : LGGPUGenSubtargetInfo(TT, CPU, /*TuneCPU*/ CPU, FS),
      InstrInfo(*this), RegInfo(), FrameLowering(*this),
      TLInfo(TM, *this), TSInfo(), TM(TM) {
  // Default to LG200 if nothing specified.
  std::string CPUName = std::string(CPU);
  if (CPUName.empty())
    CPUName = "lg200";
  ParseSubtargetFeatures(CPUName, CPUName, FS);
}
