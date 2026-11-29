//===--- LGGPU.h - Declare LGGPU target feature support ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares LGGPU TargetInfo objects.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_LIB_BASIC_TARGETS_LGGPU_H
#define LLVM_CLANG_LIB_BASIC_TARGETS_LGGPU_H

#include "clang/Basic/TargetInfo.h"
#include "clang/Basic/TargetOptions.h"
#include "llvm/Support/Compiler.h"
#include "llvm/TargetParser/Triple.h"

namespace clang {
namespace targets {

class LLVM_LIBRARY_VISIBILITY LGGPUTargetInfo : public TargetInfo {
public:
  LGGPUTargetInfo(const llvm::Triple &Triple, const TargetOptions &)
      : TargetInfo(Triple) {
    // The data layout the backend hands to CodeGen; a mismatch here would make
    // clang emit IR the target describes differently.
    resetDataLayout("e-p:64:64-i16:16-i32:32-i64:64-f16:16-f32:32-f64:64-"
                    "n32-S64");
    TLSSupported = false;
    NoAsmVariants = true;
    SuitableAlign = 64;
    LongWidth = LongAlign = 64;
    PointerAlign = 64;
    IntMaxType = SignedLong;
    Int64Type = SignedLong;
    SizeType = UnsignedLong;
    PtrDiffType = SignedLong;
    // Pointers are a single 64-bit value, as the backend's i64 addressing
    // assumes.
    UseAddrSpaceMapMangling = true;
  }

  void getTargetDefines(const LangOptions &Opts,
                        MacroBuilder &Builder) const override;

  llvm::SmallVector<Builtin::InfosShard> getTargetBuiltins() const override;

  bool hasFeature(StringRef Feature) const override;

  std::string_view getClobbers() const override { return ""; }

  ArrayRef<const char *> getGCCRegNames() const override { return {}; }

  ArrayRef<GCCRegAlias> getGCCRegAliases() const override { return {}; }

  bool validateAsmConstraint(const char *&Name,
                             TargetInfo::ConstraintInfo &Info) const override {
    return false;
  }

  // There is no C varargs ABI: a shader is entered with a dispatch record, not
  // a call frame.
  BuiltinVaListKind getBuiltinVaListKind() const override {
    return VoidPtrBuiltinVaList;
  }

  bool isCLZForZeroUndef() const override { return false; }

  bool hasInt128Type() const override { return false; }
};

} // namespace targets
} // namespace clang

#endif // LLVM_CLANG_LIB_BASIC_TARGETS_LGGPU_H
