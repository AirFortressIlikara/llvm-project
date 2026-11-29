//===-- LGGPUMCAsmInfo.h ----------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef LGGPUMCASMINFO_H
#define LGGPUMCASMINFO_H

#include "llvm/MC/MCAsmInfo.h"

namespace llvm {
class MCRegisterInfo;
class Triple;

class LGGPUMCAsmInfo : public MCAsmInfo {
public:
  explicit LGGPUMCAsmInfo(const Triple &TT, const MCTargetOptions &Options);

  /// True for an executable section, so that `.p2align` fills with NOPs instead
  /// of the fill value.  See the definition for why this target has to answer.
  bool useCodeAlign(const MCSection &Sec) const override;
};
}  // namespace llvm

#endif
