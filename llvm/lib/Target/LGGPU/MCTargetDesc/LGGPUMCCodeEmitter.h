//===-- LGGPUMCCodeEmitter.h ------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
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
