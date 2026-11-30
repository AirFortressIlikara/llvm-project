//===-- LGGPUMCInstPrinter.cpp --------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "LGGPUMCInstPrinter.h"
#include "LGGPUMCTargetDesc.h"
#include "LGGPUTableCore.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/MCSymbol.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

void LGGPUMCInstPrinter::printInst(const MCInst *MI, uint64_t /*Address*/,
                                   StringRef /*Annot*/,
                                   const MCSubtargetInfo &STI,
                                   raw_ostream &O) {
  // initMaps builds the opcode↔row lookup lazily; without it rowForOpcode
  // returns ~0u and every instruction prints <decode-error: unknown opcode>.
  lgpu::initMaps(STI);
  std::string Text;
  std::string Err;
  if (!lgpu::formatMCInst(*MI, MAI, Text, Err)) {
    O << "<decode-error: " << Err << ">";
    return;
  }
  O << Text;
}

std::pair<const char *, uint64_t>
LGGPUMCInstPrinter::getMnemonic(const MCInst &MI) const {
  const unsigned row = lgpu::rowForOpcode(MI.getOpcode());
  const char *m = row == ~0u ? nullptr : lgpu::mnemonicForRow(row);
  return {m ? m : "<bad>", 0};
}

MCInstPrinter *llvm::createLGGPUMCInstPrinter(const Triple & /*T*/,
                                              unsigned SyntaxVariant,
                                              const MCAsmInfo &MAI,
                                              const MCInstrInfo &MII,
                                              const MCRegisterInfo &MRI) {
  if (SyntaxVariant == 0)
    return new LGGPUMCInstPrinter(MAI, MII, MRI);
  return nullptr;
}
