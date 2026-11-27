//===-- LGGPUAsmPrinter.h - LGGPU Asm Printer -------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef LLVM_LIB_TARGET_LGGPU_LGGPUASMPRINTER_H
#define LLVM_LIB_TARGET_LGGPU_LGGPUASMPRINTER_H

#include "LGGPUMCInstLower.h"
#include "llvm/CodeGen/AsmPrinter.h"

namespace llvm {

class LGGPUAsmPrinter : public AsmPrinter {
  LGGPUMCInstLower MCInstLowering;

public:
  explicit LGGPUAsmPrinter(TargetMachine &TM,
                           std::unique_ptr<MCStreamer> Streamer)
      : AsmPrinter(TM, std::move(Streamer), ID),
        MCInstLowering(OutContext) {}

  StringRef getPassName() const override { return "LGGPU Assembly Printer"; }

  void emitFunctionBodyStart() override;
  void emitInstruction(const MachineInstr *MI) override;

  // Inline assembly needs its own operand printer. The generic fallback returns
  // "unsupported" for this target, which made AsmPrinterInlineAsm.cpp diagnose
  // "invalid operand in inline asm" and substitute an empty string for $0 even
  // though the machine instruction was complete after register allocation
  // (loonggpu-re/authority/lg200/experiments.md D1, rounds 5-6).
  bool PrintAsmOperand(const MachineInstr *MI, unsigned OpNo,
                       const char *ExtraCode, raw_ostream &O) override;

  static char ID;
};

} // namespace llvm

#endif
