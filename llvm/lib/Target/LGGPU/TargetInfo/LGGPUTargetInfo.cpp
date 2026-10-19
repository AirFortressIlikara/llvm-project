//===-- LGGPUTargetInfo.cpp - LGGPU Target Registration --------------------===//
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
