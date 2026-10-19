//===-- LGGPUMCAsmInfo.cpp ------------------------------------------------===//
#include "LGGPUMCAsmInfo.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/TargetParser/Triple.h"

using namespace llvm;

LGGPUMCAsmInfo::LGGPUMCAsmInfo(const Triple &TT,
                               const MCTargetOptions &Options) {
  CodePointerSize = CalleeSaveStackSlotSize = 8;
  IsLittleEndian = true;
  CommentString = ";";
  AlignmentIsInBytes = true;
  SupportsDebugInformation = false;
  UseIntegratedAssembler = false;
}
