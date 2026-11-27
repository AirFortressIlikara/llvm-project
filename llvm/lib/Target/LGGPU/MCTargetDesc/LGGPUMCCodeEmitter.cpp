//===-- LGGPUMCCodeEmitter.cpp --------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "LGGPUMCCodeEmitter.h"
#include "LGGPUMCTargetDesc.h"
#include "LGGPUTableCore.h"
#include "llvm/ADT/Twine.h"
#include "llvm/MC/MCFixup.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/Support/ErrorHandling.h"

#define GET_INSTRINFO_ENUM
#include "LGGPUGenInstrInfo.inc"

using namespace llvm;

void LGGPUMCCodeEmitter::encodeInstruction(const MCInst &Inst,
                                           SmallVectorImpl<char> &CB,
                                           SmallVectorImpl<MCFixup> &Fixups,
                                           const MCSubtargetInfo &STI) const {
  lgpu::initMaps(STI);
  // Both symbolic branches and block-address literals occupy LO[31:0].
  // Branch fixups use next-PC instruction units; local ADD literals already
  // contain an explicit (target - GETPC) expression and stay unscaled bytes.
  // Keeping those fixups distinct avoids subtracting the PC a second time.
  MCInst Tmp = Inst;
  for (unsigned i = 0, e = Tmp.getNumOperands(); i != e; ++i) {
    const MCOperand &MO = Tmp.getOperand(i);
    if (!MO.isExpr())
      continue;
    bool LocalLiteral = Tmp.getOpcode() == LGGPU::S_ADD_IMM_U32 ||
                        Tmp.getOpcode() == LGGPU::S_ADDC_IMM_U32;
    Fixups.push_back(MCFixup::create(/*Offset=*/0, MO.getExpr(),
        MCFixupKind(LocalLiteral ? LGGPU::FK_Local_Imm32 : LGGPU::FK_PCRel_Insn),
        /*PCRel=*/!LocalLiteral));
    Tmp.getOperand(i) = MCOperand::createImm(0);
  }
  lgpu::Inst I;
  std::string err;
  if (!lgpu::mcInstToInst(Tmp, I, err))
    report_fatal_error(Twine("LGGPU encode: ") + err);
  uint32_t lo = 0, hi = 0;
  if (!lgpu::encode(I, lo, hi, err))
    report_fatal_error(Twine("LGGPU encode: ") + err);
  // Instruction stream layout matches the corpus objects: 8 bytes per
  // instruction, little-endian 32-bit LO word followed by HI word.
  char buf[8];
  for (unsigned i = 0; i < 4; ++i) {
    buf[i] = (char)(lo >> (8 * i));
    buf[4 + i] = (char)(hi >> (8 * i));
  }
  CB.append(buf, buf + 8);
}

MCCodeEmitter *llvm::createLGGPUMCCodeEmitter(const MCInstrInfo &MCII,
                                              MCContext & /*Ctx*/) {
  return new LGGPUMCCodeEmitter(MCII);
}
