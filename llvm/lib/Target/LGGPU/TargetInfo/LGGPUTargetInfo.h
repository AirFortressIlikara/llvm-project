//===-- LGGPUTargetInfo.h - LGGPU Target Registration -----------*- C++ -*-===//
#ifndef LGGPUTARGETINFO_H
#define LGGPUTARGETINFO_H

namespace llvm {
class Target;
Target &getTheLGGPUTarget();
}  // namespace llvm

#endif
