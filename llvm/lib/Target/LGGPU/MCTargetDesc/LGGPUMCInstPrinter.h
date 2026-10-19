//===-- LGGPUMCInstPrinter.h ------------------------------------*- C++ -*-===//
#ifndef LGGPUMCINSTPRINTER_H
#define LGGPUMCINSTPRINTER_H

#include "llvm/MC/MCInstPrinter.h"

namespace llvm {

class LGGPUMCInstPrinter : public MCInstPrinter {
public:
  LGGPUMCInstPrinter(const MCAsmInfo &MAI, const MCInstrInfo &MII,
                     const MCRegisterInfo &MRI)
      : MCInstPrinter(MAI, MII, MRI) {}

  void printInst(const MCInst *MI, uint64_t Address, StringRef Annot,
                 const MCSubtargetInfo &STI, raw_ostream &O) override;
  std::pair<const char *, uint64_t> getMnemonic(const MCInst &MI) const override;
};
}  // namespace llvm

#endif
