//===-- LGGPUAsmPrinter.h - LGGPU Asm Printer -------------------*- C++ -*-===//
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

  static char ID;
};

} // namespace llvm

#endif
