//===-- LGGPUMCAsmInfo.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "LGGPUMCAsmInfo.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCSection.h"
#include "llvm/TargetParser/Triple.h"

using namespace llvm;

LGGPUMCAsmInfo::LGGPUMCAsmInfo(const Triple &TT,
                               const MCTargetOptions &Options)
    : MCAsmInfoELF(TT, Options) {
  CodePointerSize = CalleeSaveStackSlotSize = 8;
  IsLittleEndian = true;
  CommentString = ";";
  AlignmentIsInBytes = true;
  SupportsDebugInformation = false;
  UseIntegratedAssembler = false;
  // MCAsmInfoELF sets InternalSymbolPrefix to ".L", and upstream folded the
  // old PrivateLabelPrefix into it, so deriving from it would print basic
  // blocks as `.LBB0_1`.  This target has always printed them bare (`LBB0_1`)
  // with a plain "L" for other internal symbols, which is what the base
  // MCAsmInfo defaults gave when this class derived from it directly.  Keep
  // that spelling: the assembly is consumed by a launcher that patches
  // instruction words rather than by a system linker, and existing kernels and
  // captures are compared against it.
  InternalSymbolPrefix = "L";
}
