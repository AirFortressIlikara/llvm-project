//===--- LGGPU.cpp - Implement LGGPU target feature support ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements LGGPU TargetInfo objects.
//
// The only target-specific builtins are the LG200 tensor-unit rows, whose
// builtin table lives in clang/Basic/BuiltinsLGGPU.td.  They are attached here,
// to this target's TargetInfo, so that a compile for any other target reports
// them as unknown rather than silently emitting llvm.lggpu.* intrinsics into a
// module another backend has to compile.
//
//===----------------------------------------------------------------------===//

#include "LGGPU.h"
#include "clang/Basic/MacroBuilder.h"
#include "clang/Basic/TargetBuiltins.h"

using namespace clang;
using namespace clang::targets;

static constexpr int NumBuiltins =
    clang::LGGPU::LastTSBuiltin - Builtin::FirstTSBuiltin;

#define GET_BUILTIN_STR_TABLE
#include "clang/Basic/BuiltinsLGGPU.inc"
#undef GET_BUILTIN_STR_TABLE

static constexpr Builtin::Info BuiltinInfos[] = {
#define GET_BUILTIN_INFOS
#include "clang/Basic/BuiltinsLGGPU.inc"
#undef GET_BUILTIN_INFOS
};
static_assert(std::size(BuiltinInfos) == NumBuiltins);

void LGGPUTargetInfo::getTargetDefines(const LangOptions &Opts,
                                       MacroBuilder &Builder) const {
  Builder.defineMacro("__lggpu__");
  Builder.defineMacro("__lg200__");
}

llvm::SmallVector<Builtin::InfosShard>
LGGPUTargetInfo::getTargetBuiltins() const {
  return {{&BuiltinStrings, BuiltinInfos}};
}

bool LGGPUTargetInfo::hasFeature(StringRef Feature) const {
  return Feature == "lggpu" || Feature == "lg200";
}
