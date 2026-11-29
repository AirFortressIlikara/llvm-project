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

/// OpenCL address spaces as this backend selects for them.  Global is 1 and
/// local is 3, which is what LGGPULowerSMAtomics and the OpenCL lowering test
/// for; the rest are the numbers the SPIR convention uses, because a kernel
/// also reaches this backend as SPIR IR and the two sets have to agree.  The
/// table must cover every LangAS entry up to FirstTargetAddressSpace, so the
/// languages this target does not implement still need an entry.
static const unsigned LGGPUAddrSpaceMap[] = {
    0, // Default
    1, // opencl_global
    3, // opencl_local
    2, // opencl_constant
    0, // opencl_private
    4, // opencl_generic
    5, // opencl_global_device
    6, // opencl_global_host
    0, // cuda_device
    0, // cuda_constant
    0, // cuda_shared
    0, // sycl_global
    0, // sycl_global_device
    0, // sycl_global_host
    0, // sycl_local
    0, // sycl_private
    0, // ptr32_sptr
    0, // ptr32_uptr
    0, // ptr64
    0, // hlsl_groupshared
    0, // hlsl_constant
    0, // hlsl_private
    0, // hlsl_device
    0, // hlsl_input
    0, // hlsl_push_constant
    0, // wasm_funcref
};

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
    // The OpenCL address-space numbers this backend selects for.
    AddrSpaceMap = &LGGPUAddrSpaceMap;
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
