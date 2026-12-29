//===-- LGGPU.h - Top-level interface for LGGPU target ----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Shared entry points for instruction selection, IR contract checks,
// bounded atomic expansion and late result-completion checks. Supported IR
// shapes are defined by those implementations, not inferred from this header.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_LGGPU_LGGPU_H
#define LLVM_LIB_TARGET_LGGPU_LGGPU_H

#include "llvm/CodeGen/SelectionDAGNodes.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Target/TargetMachine.h"

namespace llvm {

class LGGPUTargetMachine;
class FunctionPass;
class TargetTransformInfo;
class PassRegistry;
class Value;
class BlockAddress;
class AtomicRMWInst;
class IRBuilderBase;

// ABI 6: read the kernarg base (s6:s7) with the given builder and return the
// composed i64. Inserted by the OpenCL lowering for the argument record and by
// the SIMT pass for its per-lane frames, so the one implementation of the read
// (and of the uniformity marking) is shared.
Value *createLGGPUDynamicKernargBase(IRBuilderBase &B);

// Shared admission for the native OpenCL system-scope atomic path. Keep SIMT
// memory redirection and the general IR check on the same operation contract.
bool isLGGPUNativeAtomicRMW(const AtomicRMWInst &);

// Static, address-preserving provenance shared by IR admission and BRIND
// selection. Null means the target needs an unsupported dynamic dispatch.
const BlockAddress *getLGGPUIndirectBlockAddress(const Value *);

// Lanes in one work-group, as far as the *declaration* states it, or 0 when the
// IR does not say.  clang records `reqd_work_group_size` as function metadata;
// that is the only compile-time statement of the group width that reaches this
// backend, because the native OpenCL ABIs read the group size out of the
// dispatch record at run time.  The spill layout depends on it (its slab is one
// slot for the 32 lanes of a wave), so the OpenCL lowering and the spill hooks
// have to read it the same way -- keep the reader here, not in either of them.
unsigned declaredGroupLanes(const Function &F);

// True when -lggpu-multiwave-spill is set; the spill layout and the v0
// reservation read the same predicate so they cannot disagree.
bool LGGPUUseMultiWaveSpill();

// Defined in LGGPUIfConvert.cpp; read by the pass pipeline.
extern cl::opt<bool> LGGPUIfConvertStandalone;

void initializeLGGPUFlatLoadFencePass(PassRegistry &);
void initializeLGGPULoopLoadHoistPass(PassRegistry &);
void initializeLGGPUPromoteConstToSGPRPass(PassRegistry &);
void initializeLGGPUUnmodelledCheckPass(PassRegistry &);
void initializeLGGPUNarrowIntOpsPass(PassRegistry &);
void initializeLGGPUNativeGroupLoopPass(PassRegistry &);
void initializeLGGPULowerSMAtomicsPass(PassRegistry &);
void initializeLGGPUOpenCLLoweringPass(PassRegistry &);
void initializeLGGPUSIMTControlPass(PassRegistry &);
void initializeLGGPUIfConvertPass(PassRegistry &);
void initializeLGGPUVectorScalarizePass(PassRegistry &);
void initializeLGGPUWideLoadPass(PassRegistry &);
void initializeLGGPUMatrixizePass(PassRegistry &);
void initializeLGGPUDot4Pass(PassRegistry &);
void initializeLGGPUUniformControlPass(PassRegistry &);

FunctionPass *createLGGPUISelDag(LGGPUTargetMachine &TM);

FunctionPass *createLGGPUFlatLoadFencePass();
FunctionPass *createLGGPULoopLoadHoistPass();
FunctionPass *createLGGPUPromoteConstToSGPRPass();

FunctionPass *createLGGPUUnmodelledCheckPass();
FunctionPass *createLGGPUNarrowIntOpsPass();
FunctionPass *createLGGPUNativeGroupLoopPass();
FunctionPass *createLGGPULowerSMAtomicsPass();
FunctionPass *createLGGPUOpenCLLoweringPass();
FunctionPass *createLGGPUSIMTControlPass();
FunctionPass *createLGGPUIfConvertPass();
FunctionPass *createLGGPUVectorScalarizePass();
FunctionPass *createLGGPUWideLoadPass();
FunctionPass *createLGGPUMatrixizePass();
FunctionPass *createLGGPUDot4Pass();
FunctionPass *createLGGPUUniformControlPass();
TargetTransformInfo getLGGPUTargetTransformInfo(const TargetMachine *,
                                                const Function &);

} // namespace llvm

#endif
