//===-- LGGPUMCInstPrinter.cpp --------------------------------------------===//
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
  // Splice symbolic branch targets and local address expressions into the
  // shared register/immediate formatter. MCAsmInfo preserves parentheses and
  // operator precedence for label differences and their arithmetic shifts.
  for (unsigned i = 0, e = MI->getNumOperands(); i != e; ++i) {
    if (!MI->getOperand(i).isExpr())
      continue;
    const uint32_t Sentinel = 0x5a5a5a5au;
    MCInst Tmp = *MI;
    Tmp.getOperand(i) = MCOperand::createImm(Sentinel);
    lgpu::Inst I;
    std::string err;
    if (!lgpu::mcInstToInst(Tmp, I, err)) {
      O << "<decode-error: " << err << ">";
      return;
    }
    std::string Text = lgpu::format(I);
    // The codec prints an Immediate32 as "0x%08x" (LGGPUTableCore formatOpd),
    // so the sentinel text is unambiguous and appears exactly once.
    char NeedleBuf[16];
    std::snprintf(NeedleBuf, sizeof(NeedleBuf), "0x%08x", Sentinel);
    const std::string Needle(NeedleBuf);
    size_t Pos = Text.find(Needle);
    if (Pos == std::string::npos) {
      O << Text;
      return;
    }
    std::string Sym;
    raw_string_ostream SO(Sym);
    MAI.printExpr(SO, *MI->getOperand(i).getExpr());
    Text.replace(Pos, Needle.size(), SO.str());
    O << Text;
    return;
  }
  lgpu::Inst I;
  std::string err;
  if (!lgpu::mcInstToInst(*MI, I, err)) {
    O << "<decode-error: " << err << ">";
    return;
  }
  O << lgpu::format(I);
}

std::pair<const char *, uint64_t>
LGGPUMCInstPrinter::getMnemonic(const MCInst &MI) const {
  const unsigned row = lgpu::rowForOpcode(MI.getOpcode());
  static std::string buf;
  const char *m = row == ~0u ? nullptr : lgpu::mnemonicForRow(row);
  buf = m ? m : "<bad>";
  return {buf.c_str(), 0};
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
