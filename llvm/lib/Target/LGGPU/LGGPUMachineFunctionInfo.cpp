//===-- LGGPUMachineFunctionInfo.cpp - LGGPU machine function info --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "LGGPUMachineFunctionInfo.h"
#include "LGGPUSubtarget.h"
#include "llvm/IR/Function.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

#define DEBUG_TYPE "lggpu-mfi"

LGGPUMachineFunctionInfo::LGGPUMachineFunctionInfo(const Function &F,
                                                   const TargetSubtargetInfo *STI)
    : Subtarget(static_cast<const LGGPUSubtarget *>(STI)),
      Occupancy(Subtarget->getDefaultOccupancy()),
      VGPRBudget(Subtarget->getVGPRsPerSIMD() /
                 Subtarget->getDefaultOccupancy()) {
  LLVM_DEBUG(dbgs() << "lggpu-mfi: " << F.getName() << " occupancy="
                    << Occupancy << " vgpr-budget=" << VGPRBudget << '\n');
}

void LGGPUMachineFunctionInfo::setOccupancy(unsigned Waves) {
  Occupancy = Waves;
  VGPRBudget = Waves ? Subtarget->getVGPRsPerSIMD() / Waves
                     : Subtarget->getVGPRsPerSIMD();
}
