//===-- LGGPUMCInstLower.h - Lower MachineInstr to MCInst -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef LLVM_LIB_TARGET_LGGPU_LGGPUMCINSTLOWER_H
#define LLVM_LIB_TARGET_LGGPU_LGGPUMCINSTLOWER_H

#include "llvm/CodeGen/MachineOperand.h"
#include "llvm/Support/Compiler.h"

namespace llvm {
class MCContext;
class MCInst;
class MachineInstr;
class MachineFunction;

class LGGPUMCInstLower {
  MCContext &Ctx;
  const TargetRegisterInfo *TRI = nullptr;

public:
  LGGPUMCInstLower(MCContext &Ctx) : Ctx(Ctx) {}

  // Set per function: the codegen register info lives on the subtarget, which
  // is only known once a MachineFunction is being emitted.
  void setRegisterInfo(const TargetRegisterInfo *T) { TRI = T; }

  void lower(const MachineInstr *MI, MCInst &OutMI) const;
};

} // namespace llvm

#endif
