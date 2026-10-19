//===-- LGGPUMCAsmInfo.h ----------------------------------------*- C++ -*-===//
#ifndef LGGPUMCASMINFO_H
#define LGGPUMCASMINFO_H

#include "llvm/MC/MCAsmInfo.h"

namespace llvm {
class MCRegisterInfo;
class Triple;

class LGGPUMCAsmInfo : public MCAsmInfo {
public:
  explicit LGGPUMCAsmInfo(const Triple &TT, const MCTargetOptions &Options);
};
}  // namespace llvm

#endif
