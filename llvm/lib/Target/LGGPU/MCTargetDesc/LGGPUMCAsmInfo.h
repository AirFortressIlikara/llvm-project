//===-- LGGPUMCAsmInfo.h ----------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef LGGPUMCASMINFO_H
#define LGGPUMCASMINFO_H

#include "llvm/MC/MCAsmInfoELF.h"

namespace llvm {
class MCRegisterInfo;
class Triple;

class LGGPUMCAsmInfo : public MCAsmInfoELF {
public:
  explicit LGGPUMCAsmInfo(const Triple &TT, const MCTargetOptions &Options);
};
}  // namespace llvm

#endif
