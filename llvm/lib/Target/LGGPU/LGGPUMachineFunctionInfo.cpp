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

LGGPUMachineFunctionInfo::LGGPUMachineFunctionInfo(
    const Function &F, const TargetSubtargetInfo *STI)
    : Subtarget(static_cast<const LGGPUSubtarget *>(STI)),
      Occupancy(Subtarget->getDefaultOccupancy()),
      VGPRBudget(Subtarget->getVGPRsPerSIMD() /
                 Subtarget->getDefaultOccupancy()) {
  // IR can pin a kernel's residency target, e.g. a 1-wave kernel that needs
  // more than 128 VGPRs or a 4-wave kernel whose live set is tiny.  Invalid
  // or out-of-range values fall back to the target default rather than
  // silently creating a zero-sized budget.
  if (F.hasFnAttribute("lggpu-occupancy")) {
    unsigned Wanted = 0;
    const StringRef Text = F.getFnAttribute("lggpu-occupancy").getValueAsString();
    if (!Text.getAsInteger(10, Wanted) && Wanted >= 1u && Wanted <= 8u)
      setOccupancy(Wanted);
  }
  LLVM_DEBUG(dbgs() << "lggpu-mfi: " << F.getName() << " occupancy="
                    << Occupancy << " vgpr-budget=" << VGPRBudget << '\n');
}

void LGGPUMachineFunctionInfo::setOccupancy(unsigned Waves) {
  Occupancy = Waves;
  VGPRBudget = Waves ? Subtarget->getVGPRsPerSIMD() / Waves
                     : Subtarget->getVGPRsPerSIMD();
}
