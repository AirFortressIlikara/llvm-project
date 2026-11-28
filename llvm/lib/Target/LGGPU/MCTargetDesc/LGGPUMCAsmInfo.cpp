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
                               const MCTargetOptions &Options) {
  CodePointerSize = CalleeSaveStackSlotSize = 8;
  IsLittleEndian = true;
  CommentString = ";";
  AlignmentIsInBytes = true;
  SupportsDebugInformation = false;
  UseIntegratedAssembler = false;
}

// `.p2align` in an executable section has to fill with NOPs, not with the fill
// value.  The default here is the fill value (zero), and eight zero bytes are a
// real instruction on this target, so a padded gap decoded as code instead of
// padding: `llvm-objdump` printed an instruction where the source had alignment,
// and anything that walked the section as instructions saw it too.
//
// llc-generated code was never affected: function alignment goes through
// MCStreamer::emitCodeAlignment, which calls writeNopData (an 8-byte NOP) and is
// what the align-padding-size.ll test pins.  Only a `.p2align` written in a .s
// file took the fill-value branch, because the parser asks
// MCAsmInfo::useCodeAlign() and the base class answers false.  MCAsmInfoELF
// answers it from SHF_EXECINSTR, but this class derives from the plain base.
bool LGGPUMCAsmInfo::useCodeAlign(const MCSection &Sec) const {
  return Sec.isText();
}
