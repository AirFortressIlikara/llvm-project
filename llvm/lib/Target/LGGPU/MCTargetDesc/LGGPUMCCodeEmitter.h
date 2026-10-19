//===-- LGGPUMCCodeEmitter.h ------------------------------------*- C++ -*-===//
#ifndef LGGPUMCCODEEMITTER_H
#define LGGPUMCCODEEMITTER_H

#include "llvm/MC/MCCodeEmitter.h"

namespace llvm {
class MCContext;
class MCInstrInfo;

class LGGPUMCCodeEmitter : public MCCodeEmitter {
  const MCInstrInfo &MCII;

public:
  LGGPUMCCodeEmitter(const MCInstrInfo &mcii) : MCII(mcii) {}

  void encodeInstruction(const MCInst &Inst, SmallVectorImpl<char> &CB,
                         SmallVectorImpl<MCFixup> &Fixups,
                         const MCSubtargetInfo &STI) const override;
};
}  // namespace llvm

#endif
