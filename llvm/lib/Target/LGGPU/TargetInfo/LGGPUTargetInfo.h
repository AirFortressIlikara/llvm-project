//===-- LGGPUTargetInfo.h - LGGPU Target Registration -----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef LGGPUTARGETINFO_H
#define LGGPUTARGETINFO_H

namespace llvm {
class Target;
Target &getTheLGGPUTarget();
}  // namespace llvm

#endif
