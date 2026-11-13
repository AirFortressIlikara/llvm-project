//===-- LGGPUWideLoad.cpp - Merge adjacent scalar loads into one wide row --===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The ISA has b96 and b128 load rows, the backend selects them from wide IR types, and nothing ever produced that IR: the
// OpenCL front end optimises for a spir64 triple, so the vectorizer's cost model never sees this machine and declines to form
// vectors (verified: the module says `target triple = "spir64"` and contains no vector types at all).
//
// This pass closes that gap where the target is actually known -- after instruction selection has been prepared, inside llc.
// It looks for four loads of i32 from one base at offsets 0, 4, 8 and 12 in the same block with no memory operation between
// them, and replaces them with one <4 x i32> load plus four extracts.  The extracts are free at selection time (they become
// sub-register uses of the quad), so the cost of four accesses becomes the cost of one.
//
// Alignment is a hard gate, not a hint: the backend rejects a wide memory access that is not 16-byte aligned, so this pass
// only fires when the base's alignment is provably at least 16.  A kernel whose pointer is only known 4-aligned keeps its
// scalar accesses, which is the correct outcome rather than a missed optimisation.
//
//===----------------------------------------------------------------------===//

#include "LGGPU.h"
#include "LGGPUTargetMachine.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/Pass.h"
#include "llvm/InitializePasses.h"

using namespace llvm;

namespace {

/// If V is a pointer derived from a base by a constant non-negative byte offset, report the base and the offset.
static bool decomposeConstantOffset(Value *V, Value *&Base, uint64_t &Off) {
  auto *GEP = dyn_cast<GetElementPtrInst>(V);
  if (!GEP || !GEP->hasAllConstantIndices() || GEP->getNumIndices() != 1)
    return false;
  auto *CI = dyn_cast<ConstantInt>(GEP->getOperand(1));
  if (!CI || CI->getSExtValue() < 0)
    return false;
  const DataLayout &DL = GEP->getModule()->getDataLayout();
  APInt Stride(DL.getIndexTypeSizeInBits(GEP->getType()), 1);
  Off = DL.getTypeAllocSize(GEP->getSourceElementType()) *
        static_cast<uint64_t>(CI->getZExtValue());
  Base = GEP->getPointerOperand();
  return true;
}

/// True when V is provably a multiple of four -- the stride that keeps a 16-byte alignment across a runtime index.
///
/// The shape that matters is the one OpenCL produces for a loop over groups of four words:
///
///   %4 = shl i32 %3, 2                      ; i * 4
///   %6 = getelementptr i32, ptr %0, i64 %5  ; element index is a multiple of four
///
/// LLVM's own alignment inference stops at the element size for a runtime index, so it reports 4 for %6 even though the byte
/// offset is 16 * i and the base is 16-aligned.  Recognising the shift is enough to recover the fact in exactly the case the
/// merge needs, and nothing wider: an index that is not provably a multiple of four keeps the conservative answer.
static bool isMultipleOfFour(Value *V) {
  // The index reaches the GEP through an integer extension in practice (`zext (shl i, 2)`), so look through casts rather
  // than only at the immediate operand.
  if (auto *Cast = dyn_cast<CastInst>(V))
    return isMultipleOfFour(Cast->getOperand(0));
  if (auto *BO = dyn_cast<BinaryOperator>(V)) {
    if (BO->getOpcode() == Instruction::Shl) {
      if (auto *CI = dyn_cast<ConstantInt>(BO->getOperand(1)))
        return CI->getZExtValue() >= 2;
    }
    if (BO->getOpcode() == Instruction::Mul) {
      for (unsigned k = 0; k != 2; ++k)
        if (auto *CI = dyn_cast<ConstantInt>(BO->getOperand(k)))
          if (CI->getZExtValue() % 4 == 0)
            return true;
    }
  }
  if (auto *CI = dyn_cast<ConstantInt>(V))
    return CI->getZExtValue() % 4 == 0;
  return false;
}

/// Alignment of a pointer expression, for the purposes of the 16-byte gate.
static Align alignmentOf(Value *V, const DataLayout &DL) {
  if (auto *GEP = dyn_cast<GetElementPtrInst>(V)) {
    Align Base = alignmentOf(GEP->getPointerOperand(), DL);
    // A constant element index keeps whatever the base promised when it is a multiple of the element count that fills 16
    // bytes; a runtime index only keeps it when it is provably a multiple of four i32 elements.
    if (GEP->getNumIndices() == 1 &&
        GEP->getSourceElementType()->isIntegerTy(32)) {
      if (auto *CI = dyn_cast<ConstantInt>(GEP->getOperand(1))) {
        if (CI->getSExtValue() % 4 == 0)
          return Base;
        return std::min(Base, Align(4));
      }
      if (isMultipleOfFour(GEP->getOperand(1)))
        return Base;
      return std::min(Base, Align(4));
    }
    return std::min(Base, Align(4));
  }
  return V->getPointerAlignment(DL);
}

class LGGPUWideLoad : public FunctionPass {
public:
  static char ID;
  LGGPUWideLoad() : FunctionPass(ID) {}

  bool runOnFunction(Function &F) override {
    const DataLayout &DL = F.getParent()->getDataLayout();
    SmallVector<LoadInst *, 8> Doomed;
    SmallVector<std::pair<LoadInst *, unsigned>, 8> Lanes; // load, lane index

    bool Changed = false;
    for (BasicBlock &BB : F) {
      // Walk the block looking for runs of four i32 loads from one base at 0/4/8/12 bytes.
      SmallVector<LoadInst *, 8> Loads;
      for (Instruction &I : BB) {
        auto *LI = dyn_cast<LoadInst>(&I);
        if (!LI || !LI->isSimple() || !LI->getType()->isIntegerTy(32) ||
            LI->getType()->isVectorTy()) {
          Loads.clear();
          continue;
        }
        Loads.push_back(LI);
        if (Loads.size() > 4)
          Loads.erase(Loads.begin());

        if (Loads.size() != 4)
          continue;

        Value *Base = nullptr;
        uint64_t Off0 = 0;
        bool Ok = true;
        Value *Common = nullptr;
        for (unsigned k = 0; k != 4 && Ok; ++k) {
          Value *B = nullptr;
          uint64_t O = 0;
          if (k == 0) {
            // The first load may be the base itself (offset zero) or a GEP.
            if (!decomposeConstantOffset(Loads[k]->getPointerOperand(), B, O)) {
              B = Loads[k]->getPointerOperand();
              O = 0;
            }
          } else if (!decomposeConstantOffset(Loads[k]->getPointerOperand(), B, O)) {
            Ok = false;
          }
          if (!Ok)
            break;
          if (O != 4ull * k)
            Ok = false;
          if (k == 0)
            Common = B;
          else if (B != Common)
            Ok = false;
          Base = B;
        }
        if (!Ok || !Base)
          continue;

        // Alignment gate: the wide row needs 16 bytes, and what matters is the alignment of the *base* of the four accesses.
        if (alignmentOf(Base, DL).value() < 16)
          continue;

        IRBuilder<> B(Loads[0]);
        auto *VecTy = FixedVectorType::get(Type::getInt32Ty(F.getContext()), 4);
        auto *Wide = B.CreateAlignedLoad(VecTy, Base, Align(16), "lggpu.wide");
        for (unsigned k = 0; k != 4; ++k) {
          Value *E = B.CreateExtractElement(Wide, B.getInt32(k));
          Loads[k]->replaceAllUsesWith(E);
          Doomed.push_back(Loads[k]);
        }
        Loads.clear();
        Changed = true;
      }
    }

    for (LoadInst *LI : Doomed)
      LI->eraseFromParent();
    return Changed;
  }
};

} // namespace

char LGGPUWideLoad::ID = 0;
INITIALIZE_PASS(LGGPUWideLoad, "lggpu-wide-load",
                "Merge adjacent i32 loads into one wide row", false, false)
FunctionPass *llvm::createLGGPUWideLoadPass() { return new LGGPUWideLoad(); }
