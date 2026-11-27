//===-- LGGPUMCAsmInfo.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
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
