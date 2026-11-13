//===-- LGGPUMachineFunctionInfo.cpp - LGGPU machine function info --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "LGGPUMachineFunctionInfo.h"
#include "llvm/IR/Function.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

#define DEBUG_TYPE "lggpu-mfi"

/// VGPRs one SIMD holds.  The register class in generated/LGGPURegisterInfo.td runs V0..V255, one file per SIMD, so this
/// is a property of the target rather than of any kernel.
static constexpr unsigned LGGPU_VGPRS_PER_SIMD = 256;

LGGPUMachineFunctionInfo::LGGPUMachineFunctionInfo(const Function &F,
                                                   const TargetSubtargetInfo *STI)
    : Occupancy(2), VGPRBudget(LGGPU_VGPRS_PER_SIMD / 2) {
  LLVM_DEBUG(dbgs() << "lggpu-mfi: " << F.getName() << " occupancy="
                    << Occupancy << " vgpr-budget=" << VGPRBudget << '\n');
}

void LGGPUMachineFunctionInfo::setOccupancy(unsigned Waves) {
  Occupancy = Waves;
  VGPRBudget = Waves ? LGGPU_VGPRS_PER_SIMD / Waves : LGGPU_VGPRS_PER_SIMD;
}
