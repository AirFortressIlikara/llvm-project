//===-- LGGPUTargetInfo.cpp - LGGPU Target Registration --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "TargetInfo/LGGPUTargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/Compiler.h"

using namespace llvm;

Target &llvm::getTheLGGPUTarget() {
  static Target TheLGGPUTarget;
  return TheLGGPUTarget;
}

extern "C" LLVM_ABI LLVM_EXTERNAL_VISIBILITY void
LLVMInitializeLGGPUTargetInfo() {
  RegisterTarget<Triple::lggpu> X(getTheLGGPUTarget(), "lggpu", "Loongson LG200",
                                  "LGGPU");
}
