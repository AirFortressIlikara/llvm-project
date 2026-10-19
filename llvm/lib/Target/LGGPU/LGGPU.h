//===-- LGGPU.h - Top-level interface for LGGPU target ----------*- C++ -*-===//
//
// Phase 2: minimal llc kernel code generation (straight-line i32/f32,
// flat memory, simple branches).
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_LGGPU_LGGPU_H
#define LLVM_LIB_TARGET_LGGPU_LGGPU_H

#include "llvm/CodeGen/SelectionDAGNodes.h"
#include "llvm/Target/TargetMachine.h"

namespace llvm {

class LGGPUTargetMachine;
class FunctionPass;
class PassRegistry;
class Value;
class BlockAddress;

// Static, address-preserving provenance shared by IR admission and BRIND
// selection. Null means the target needs an unsupported dynamic dispatch.
const BlockAddress *getLGGPUIndirectBlockAddress(const Value *);

void initializeLGGPUFlatLoadFencePass(PassRegistry &);
void initializeLGGPUUnmodelledCheckPass(PassRegistry &);
void initializeLGGPULowerSMAtomicsPass(PassRegistry &);

FunctionPass *createLGGPUISelDag(LGGPUTargetMachine &TM);

FunctionPass *createLGGPUFlatLoadFencePass();

FunctionPass *createLGGPUUnmodelledCheckPass();
FunctionPass *createLGGPULowerSMAtomicsPass();

} // namespace llvm

#endif
