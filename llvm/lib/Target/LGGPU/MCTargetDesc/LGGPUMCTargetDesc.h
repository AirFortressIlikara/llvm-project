//===-- LGGPUMCTargetDesc.h - LGGPU MC Target Desc --------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef LGGPUMCTARGETDESC_H
#define LGGPUMCTARGETDESC_H

#include "llvm/MC/MCFixup.h"
#include "llvm/MC/MCTargetOptions.h"
#include <memory>

namespace llvm {
class MCAsmInfo;
class MCCodeEmitter;
class MCContext;
class MCInstPrinter;
class MCInstrInfo;
class MCObjectTargetWriter;
class MCRegisterInfo;
class MCSubtargetInfo;
class MCTargetOptions;
class Target;
class Triple;
class StringRef;
class raw_ostream;

namespace LGGPU {
/// Target-specific fixup kinds (the enum continues from FirstTargetFixupKind).
enum LGGPUFixupKind {
  /// 32-bit PC-relative branch displacement, expressed in 8-byte instruction
  /// units and measured from the *next* instruction (PC+8):
  ///   imm = (target - (branch + 8)) / 8
  /// Encoded into INST_LO[31:0].  Measured against the vendor assembler:
  /// a `b` over a 1-instruction gap encodes 1, over a 2-instruction gap 2.
  FK_PCRel_Insn = FirstTargetFixupKind,
  /// Literal low32 bits of a local label difference, with no PC/word scaling.
  /// Used by the block-address carry chain, never as an external relocation.
  FK_Local_Imm32,
};
} // namespace LGGPU

MCAsmInfo *createLGGPUMCAsmInfo(const MCRegisterInfo &MRI, const Triple &TT,
                                const MCTargetOptions &Options);
MCInstPrinter *createLGGPUMCInstPrinter(const Triple &T, unsigned SyntaxVariant,
                                        const MCAsmInfo &MAI,
                                        const MCInstrInfo &MII,
                                        const MCRegisterInfo &MRI);
MCCodeEmitter *createLGGPUMCCodeEmitter(const MCInstrInfo &MCII,
                                        MCContext &Ctx);
std::unique_ptr<MCObjectTargetWriter> createLGGPUELFObjectWriter(bool Is64Bit);
}  // namespace llvm

#endif
