//===-- LGGPUWideLoad.cpp - Merge adjacent scalar loads into one wide row
//--===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The ISA has b96 and b128 load rows, the backend selects them from wide IR
// types, and nothing ever produced that IR: the OpenCL front end optimises for
// a spir64 triple, so the vectorizer's cost model never sees this machine and
// declines to form vectors (verified: the module says `target triple =
// "spir64"` and contains no vector types at all).
//
// This pass closes that gap where the target is actually known -- after
// instruction selection has been prepared, inside llc. It looks for four loads
// of i32 from one base at offsets 0, 4, 8 and 12 in the same block with no
// memory operation between them, and replaces them with one <4 x i32> load plus
// four extracts.  The extracts are free at selection time (they become
// sub-register uses of the quad), so the cost of four accesses becomes the cost
// of one.
//
// Alignment is a hard gate, not a hint: the backend rejects a wide memory
// access that is not 16-byte aligned, so this pass only fires when the base's
// alignment is provably at least 16.  A kernel whose pointer is only known
// 4-aligned keeps its scalar accesses, which is the correct outcome rather than
// a missed optimisation.
//
//===----------------------------------------------------------------------===//

#include "LGGPU.h"
#include "LGGPUTargetMachine.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsLGGPU.h"
#include "llvm/IR/Module.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/Local.h"
#include <cstdlib>

using namespace llvm;

#define DEBUG_TYPE "lggpu-wide-load"

/// Escape hatch for A/B measurement: `-lggpu-disable-wide-load` turns the merge
/// off so the same kernel can be compiled with and without it.  It exists
/// because a compiler change that alters the emitted instruction mix needs a
/// control image, and the only honest control is the same source through the
/// same pipeline with this one transformation removed. Off by default: merging
/// two adjacent 64-bit stores into one 128-bit store was implemented and
/// verified correct (the softmax kernel produces five store_v_flat_b128 and
/// still matches numpy to 1.788e-07), but it measured *slower* -- 1232-1267 us
/// against 1042-1081 us for the same kernel with ten b64 stores -- because
/// assembling the value as <4 x i32> costs an ashr, two truncs and two inserts
/// per pair, and the b128 row is not faster than two b64 rows on this machine.
/// Kept behind a flag so the finding is reproducible without making every
/// kernel that writes two longs pay for it.
static cl::opt<bool> EnableWideStore(
    "lggpu-wide-store", cl::Hidden,
    cl::desc("Merge two adjacent 64-bit stores into one 128-bit store"));

static cl::opt<bool> EnableWideI64Load(
    "lggpu-wide-i64-load", cl::Hidden, cl::init(true),
    cl::desc("Merge two adjacent 64-bit loads into one 128-bit load"));

static cl::opt<bool> EnableWideI32PairLoad(
    "lggpu-wide-i32-pair-load", cl::Hidden, cl::init(true),
    cl::desc("Merge two adjacent 32-bit loads into one 64-bit v2 load"));

static cl::opt<bool> EnableWideI32PairStore(
    "lggpu-wide-i32-pair-store", cl::Hidden, cl::init(true),
    cl::desc("Merge two adjacent 32-bit stores into one 64-bit v2 store"));

static cl::opt<bool> DisableWideLoad("lggpu-disable-wide-load", cl::Hidden,
                                     cl::desc("Do not merge adjacent loads"),
                                     cl::init(false));

namespace {

/// If V is a pointer derived from a base by a constant non-negative byte
/// offset, report the base and the offset.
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

/// True when V is provably a multiple of four -- the stride that keeps a
/// 16-byte alignment across a runtime index.
///
/// The shape that matters is the one OpenCL produces for a loop over groups of
/// four words:
///
///   %4 = shl i32 %3, 2                      ; i * 4
///   %6 = getelementptr i32, ptr %0, i64 %5  ; element index is a multiple of
///   four
///
/// LLVM's own alignment inference stops at the element size for a runtime
/// index, so it reports 4 for %6 even though the byte offset is 16 * i and the
/// base is 16-aligned.  Recognising the shift is enough to recover the fact in
/// exactly the case the merge needs, and nothing wider: an index that is not
/// provably a multiple of four keeps the conservative answer.
static bool isMultipleOfFourConstant(Value *V) {
  auto *CI = dyn_cast<ConstantInt>(V);
  return CI && CI->getZExtValue() % 4 == 0;
}

static bool isMultipleOfFour(Value *V, unsigned Depth = 0) {
  // A phi's entry value can itself be a sum of multiples of four (the q4 GEMM's
  // is an `or disjoint` of two such terms), so the entry test has to recurse.
  // The depth cap is what keeps that safe: a step `add(phi, 128)` leads back to
  // the phi, and without a bound the recursion is an infinite descent --
  // measured as a compiler segfault on an earlier form of this code.
  if (Depth > 8)
    return false;
  // Loop strength reduction turns `i * 4` into a phi that starts at zero and is
  // bumped by four each trip:
  //
  //   %lsr.iv1      = phi i32 [ %lsr.iv.next2, %loop ], [ 0, %entry ]
  //   %lsr.iv.next2 = add nuw nsw i32 %lsr.iv1, 4
  //
  // Every value it takes is a multiple of four, which is what keeps the address
  // 16-byte aligned.  Recognising that shape is the difference between merging
  // this loop and not: a plain pattern on the GEP's operand cannot see through
  // the phi.
  if (auto *Phi = dyn_cast<PHINode>(V)) {
    bool SawStep = false;
    for (Value *In : Phi->incoming_values()) {
      // The entry value need not be a literal: a column-block GEMV starts its
      // index at `column * blocks`, which is a multiple of four whenever
      // `blocks` is (56 = 4 * 14), and rejecting that kept the merge off the
      // exact kernel this pass exists for.  Bounded on purpose -- recursing
      // back into the phi is an infinite descent, measured as a compiler
      // segfault before this was split out.
      bool EntryOk =
          isMultipleOfFourConstant(In) || isMultipleOfFour(In, Depth + 1);
      if (!EntryOk)
        if (auto *Mul = dyn_cast<BinaryOperator>(In))
          if (Mul->getOpcode() == Instruction::Mul &&
              (Value *)Mul != (Value *)Phi)
            for (unsigned k = 0; k != 2 && !EntryOk; ++k)
              if (auto *CI = dyn_cast<ConstantInt>(Mul->getOperand(k)))
                if (CI->getZExtValue() % 4 == 0)
                  EntryOk = true;
      if (EntryOk)
        continue;
      auto *BO = dyn_cast<BinaryOperator>(In);
      if (BO && BO->getOpcode() == Instruction::Add) {
        Value *A = BO->getOperand(0), *B = BO->getOperand(1);
        if ((A == Phi && isMultipleOfFourConstant(B)) ||
            (B == Phi && isMultipleOfFourConstant(A))) {
          SawStep = true;
          continue;
        }
      }
      return false;
    }
    return SawStep;
  }
  // The index reaches the GEP through an integer extension in practice (`zext
  // (shl i, 2)`), so look through casts rather than only at the immediate
  // operand.
  if (auto *Cast = dyn_cast<CastInst>(V))
    return isMultipleOfFour(Cast->getOperand(0), Depth + 1);
  if (auto *BO = dyn_cast<BinaryOperator>(V)) {
    if (BO->getOpcode() == Instruction::Shl) {
      if (auto *CI = dyn_cast<ConstantInt>(BO->getOperand(1)))
        return CI->getZExtValue() >= 2;
    }
    if (BO->getOpcode() == Instruction::And) {
      // OpenCL's own index shape for a group of four words masks after the
      // shift: `(gid << 2) & 124`.  A mask whose lowest set bit is 4 or above
      // clears bits 0 and 1, so the result is a multiple of four whatever the
      // operand is.
      for (unsigned k = 0; k != 2; ++k)
        if (auto *CI = dyn_cast<ConstantInt>(BO->getOperand(k))) {
          const uint64_t M = CI->getZExtValue();
          if (M != 0 && (M & (~M + 1)) >= 4)
            return true;
        }
    }
    if (BO->getOpcode() == Instruction::Mul) {
      for (unsigned k = 0; k != 2; ++k)
        if (auto *CI = dyn_cast<ConstantInt>(BO->getOperand(k)))
          if (CI->getZExtValue() % 4 == 0)
            return true;
    }
    if (BO->getOpcode() == Instruction::Add ||
        BO->getOpcode() == Instruction::Or) {
      // Two multiples of four add to a multiple of four.  Without this the
      // common GEMV index
      // `(column * blocks + block) * 4` -- which instcombine distributes into
      // `column*224 + block*4`
      // -- is not recognised, and the merge keeps four separate word loads.
      // That was the whole gap between 7.5 and 2 instructions per weight.
      //
      // `or` is the same test: instcombine rewrites a disjoint sum into `or
      // disjoint`, and when both operands are multiples of four the union of
      // their set bits is too.  Measured: without this the q4 GEMM's index came
      // out `or disjoint (rp*stride), (lane*4)`, the base's alignment fell back
      // to 4, and the four packed word loads never merged into one 128-bit
      // load.
      if (isMultipleOfFour(BO->getOperand(0), Depth + 1) &&
          isMultipleOfFour(BO->getOperand(1), Depth + 1))
        return true;
    }
  }
  if (auto *CI = dyn_cast<ConstantInt>(V))
    return CI->getZExtValue() % 4 == 0;
  return false;
}

/// Alignment of a pointer expression, for the purposes of the 16-byte gate.
///
/// getKnownAlignment is used rather than Value::getPointerAlignment because it
/// consults the assumption cache, and that is where the buffer alignment lives
/// once the OpenCL lowering has replaced the kernel argument: opencl lowering
/// emits `llvm.assume((ptrtoint p & 15) == 0)` on every buffer pointer it
/// creates, for the reason recorded in the resource allocator (4096-byte BOs).
static Align alignmentOf(Value *V, const DataLayout &DL, AssumptionCache *AC,
                         const DenseSet<const Value *> *AssumedAligned) {
  if (AssumedAligned && AssumedAligned->contains(V))
    return Align(16);
  if (auto *GEP = dyn_cast<GetElementPtrInst>(V)) {
    Align Base = alignmentOf(GEP->getPointerOperand(), DL, AC, AssumedAligned);
    // A constant element index keeps whatever the base promised when it is a
    // multiple of the element count that fills 16 bytes; a runtime index only
    // keeps it when it is provably a multiple of four i32 elements. A byte GEP
    // keeps the base's alignment only when its constant offset is a multiple of
    // 16: that is the only step that cannot leave the 16-byte block.
    //
    // This used to accept any multiple of 4, on the theory that the four
    // consecutive word loads are p, p+4, p+8, p+12 and the +4 step should not
    // destroy the knowledge.  The reasoning is wrong about which pointer the
    // caller asks about: it asks about the *block base*, which is the first
    // load's address, so a base like `p - 8` or `p + 20` was accepted as
    // 16-byte aligned (offset -8 and 20 are both multiples of 4) and the wide
    // row was emitted at an address that is only 8- and 4-byte aligned.
    // Measured: a block whose base is `p - 8` compiled to load_v_flat_b128 with
    // align 16; it must stay four b32 loads.
    if (GEP->getNumIndices() == 1 &&
        GEP->getSourceElementType()->isIntegerTy(8)) {
      if (auto *CI = dyn_cast<ConstantInt>(GEP->getOperand(1))) {
        if (CI->getSExtValue() % 16 == 0)
          return Base;
        return std::min(Base, Align(4));
      }
      return std::min(Base, Align(4));
    }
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
  return getKnownAlignment(V, DL, nullptr, AC);
}

/// Collect pointers that an `llvm.assume` in this function declares 16-byte
/// aligned.
///
/// The assumptions added by the OpenCL lowering have the shape (`ptrtoint p &
/// 15) == 0`, and getKnownAlignment does not see through them when the pointer
/// is an inttoptr of a loaded value -- which is exactly how a buffer argument
/// arrives.  Rather than rely on that inference, read the assumptions directly:
/// the claim and its use then sit in the same pass, and the evidence for the
/// claim is the driver's 4096-byte allocation (lggpu_resource.c:61).
static void collectAssumedAligned(Function &F,
                                  DenseSet<const Value *> &Aligned) {
  for (Instruction &I : instructions(F)) {
    auto *Assume = dyn_cast<IntrinsicInst>(&I);
    if (!Assume || Assume->getIntrinsicID() != Intrinsic::assume ||
        Assume->arg_size() != 1)
      continue;
    auto *Cmp = dyn_cast<ICmpInst>(Assume->getArgOperand(0));
    if (!Cmp || !Cmp->isEquality())
      continue;
    Value *L = Cmp->getOperand(0), *R = Cmp->getOperand(1);
    if (isa<Constant>(L))
      std::swap(L, R);
    auto *And = dyn_cast<BinaryOperator>(L);
    if (!And || And->getOpcode() != Instruction::And)
      continue;
    Value *P = And->getOperand(0), *M = And->getOperand(1);
    if (isa<Constant>(P))
      std::swap(P, M);
    auto *Mask = dyn_cast<ConstantInt>(M);
    auto *Zero = dyn_cast<ConstantInt>(R);
    if (!Mask || !Zero || !Zero->isZero())
      continue;
    // `(p & M) == 0` promises that the bits M selects are clear.  A 16-byte
    // promise needs *every* one of the low four bits to be tested, i.e.
    // (M & 15) == 15.  Larger masks are strictly stronger: mask 31 promises 32
    // bytes and therefore 16 as well.
    //
    // The test used to be `M > 15 -> skip`, which is backwards in both
    // directions: mask 7 (an 8-byte promise, bits 0-2 only) was accepted and
    // licensed a 16-byte row, while mask 31 (a 32-byte promise) was rejected
    // and kept four scalar loads.  The OpenCL lowering's own mask is 15, which
    // both formulations accept, so the bug was invisible on the path the pass
    // was written for and showed up only on hand-written or front-end-shifted
    // assumptions.
    if ((Mask->getZExtValue() & 15u) != 15u)
      continue;
    auto *P2I = dyn_cast<Operator>(P);
    if (!P2I || P2I->getOpcode() != Instruction::PtrToInt)
      continue;
    Aligned.insert(P2I->getOperand(0));
  }
}

class LGGPUWideLoad : public FunctionPass {
public:
  static char ID;
  LGGPUWideLoad() : FunctionPass(ID) {}

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<AssumptionCacheTracker>();
    AU.setPreservesCFG();
  }

  bool runOnFunction(Function &F) override {
    if (DisableWideLoad)
      return false;
    const DataLayout &DL = F.getParent()->getDataLayout();
    AssumptionCache &AC =
        getAnalysis<AssumptionCacheTracker>().getAssumptionCache(F);
    DenseSet<const Value *> AssumedAligned;
    collectAssumedAligned(F, AssumedAligned);
    SmallVector<LoadInst *, 8> Doomed;
    SmallVector<StoreInst *, 8> DoomedStores;
    SmallVector<std::pair<LoadInst *, unsigned>, 8> Lanes; // load, lane index

    bool Changed = false;
    for (BasicBlock &BB : F) {
      // Walk the block looking for runs of four i32 loads from one base at
      // 0/4/8/12 bytes.  Only a *memory* operation breaks a run: the
      // getelementptr that computes each address necessarily sits between two
      // loads, and clearing on every non-load instruction (the first version of
      // this) meant four loads were never accumulated at all.
      SmallVector<LoadInst *, 8> Loads;
      SmallVector<LoadInst *, 4> I64Loads;
      for (Instruction &I : BB) {
        bool MemoryOp = I.mayReadOrWriteMemory();
        auto *LI = dyn_cast<LoadInst>(&I);
        if (EnableWideI64Load && LI && LI->isSimple() &&
            LI->getType()->isIntegerTy(64) && !LI->getType()->isVectorTy()) {
          Loads.clear();
          I64Loads.push_back(LI);
          if (I64Loads.size() > 2)
            I64Loads.erase(I64Loads.begin());
          if (I64Loads.size() == 2) {
            Value *Common = nullptr;
            bool Ok = true;
            for (unsigned k = 0; k != 2 && Ok; ++k) {
              Value *B = nullptr;
              uint64_t O = 0;
              if (!decomposeConstantOffset(I64Loads[k]->getPointerOperand(), B,
                                           O)) {
                if (k == 0) {
                  B = I64Loads[k]->getPointerOperand();
                  O = 0;
                } else {
                  Ok = false;
                }
              }
              if (!Ok || O != 8ull * k)
                Ok = false;
              else if (k == 0)
                Common = B;
              else if (B != Common)
                Ok = false;
            }
            if (Ok && Common) {
              Align EffAlign = std::max(
                  I64Loads[0]->getAlign(),
                  alignmentOf(Common, DL, &AC, &AssumedAligned));
              if (EffAlign.value() >= 16) {
                IRBuilder<> B(I64Loads[0]);
                auto *I32Ty = Type::getInt32Ty(F.getContext());
                auto *VecTy = FixedVectorType::get(I32Ty, 4);
                auto *Wide =
                    B.CreateAlignedLoad(VecTy, Common, Align(16), "lggpu.wide");
                Function *Pack = Intrinsic::getOrInsertDeclaration(
                    F.getParent(), Intrinsic::lggpu_pack_i64);
                for (unsigned k = 0; k != 2; ++k) {
                  Value *W0 = B.CreateExtractElement(Wide, B.getInt32(2 * k));
                  Value *W1 =
                      B.CreateExtractElement(Wide, B.getInt32(2 * k + 1));
                  Value *Pair = B.CreateCall(Pack, {W0, W1}, "lggpu.pack");
                  I64Loads[k]->replaceAllUsesWith(Pair);
                  Doomed.push_back(I64Loads[k]);
                }
                I64Loads.clear();
                Changed = true;
              }
            }
          }
          continue;
        }
        if (!LI || !LI->isSimple() || !LI->getType()->isIntegerTy(32) ||
            LI->getType()->isVectorTy()) {
          // Any memory operation breaks the run.  An AA-based version of this
          // was written and measured on 2026-11-13: it changes nothing on the
          // two shapes it was meant for (`w4a`, a store to another buffer
          // between the loads, and `w4r`, a read between them), because a
          // kernel-argument buffer carries no noalias fact for AA to use.  It
          // was reverted rather than kept as an untested improvement.
          if (MemoryOp) {
            Loads.clear();
            I64Loads.clear();
          }
          continue;
        }
        I64Loads.clear();
        Loads.push_back(LI);
        if (Loads.size() > 4)
          Loads.erase(Loads.begin());

        if (Loads.size() != 4)
          continue;

        Value *Base = nullptr;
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
          } else if (!decomposeConstantOffset(Loads[k]->getPointerOperand(), B,
                                              O)) {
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

        // Alignment gate: the wide row needs 16 bytes.  Their own loads carry
        // align 4, so what counts is the base: either its alignment is
        // derivable, or it descends from a value the function has assumed
        // 16-byte aligned.
        Align BaseAlign = alignmentOf(Base, DL, &AC, &AssumedAligned);
        if (::getenv("LGGPU_WIDELOAD_TRACE"))
          errs() << "lggpu-wideload: candidate base " << *Base << " align "
                 << BaseAlign.value()
                 << " assumed=" << AssumedAligned.count(Base) << "\n";
        if (BaseAlign.value() < 16)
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

      // Second pass on remaining unmerged 32-bit loads: pair two adjacent
      // same-type i32/float loads at +0/+4 (8-byte aligned) into a single
      // legal <2 x i32> / <2 x float> load (LOAD_V_FLAT_B64).
      if (EnableWideI32PairLoad) {
        SmallPtrSet<const LoadInst *, 16> DoomedSet(Doomed.begin(), Doomed.end());
        LoadInst *Prev = nullptr;
        for (Instruction &I : BB) {
          auto *LI = dyn_cast<LoadInst>(&I);
          if (LI && DoomedSet.contains(LI))
            continue;
          const bool IsWord =
              LI && LI->isSimple() &&
              (LI->getType()->isIntegerTy(32) || LI->getType()->isFloatTy());
          if (!IsWord) {
            if (I.mayReadOrWriteMemory())
              Prev = nullptr;
            continue;
          }
          if (!Prev) {
            Prev = LI;
            continue;
          }
          if (Prev->getType() != LI->getType() ||
              Prev->getPointerAddressSpace() != LI->getPointerAddressSpace()) {
            Prev = LI;
            continue;
          }
          Value *B0 = nullptr, *B1 = nullptr;
          uint64_t O0 = 0, O1 = 0;
          if (!decomposeConstantOffset(Prev->getPointerOperand(), B0, O0)) {
            B0 = Prev->getPointerOperand();
            O0 = 0;
          }
          if (!decomposeConstantOffset(LI->getPointerOperand(), B1, O1)) {
            B1 = LI->getPointerOperand();
            O1 = 0;
          }
          if (B0 != B1 || O1 != O0 + 4 || (O0 % 8) != 0) {
            Prev = LI;
            continue;
          }
          const uint64_t Provable =
              alignmentOf(B0, DL, &AC, &AssumedAligned).value();
          const uint64_t Claimed = Prev->getAlign().value();
          if (Provable < 8 && Claimed < 8) {
            Prev = LI;
            continue;
          }
          IRBuilder<> B(Prev);
          auto *PairTy = FixedVectorType::get(Prev->getType(), 2);
          auto *Wide = B.CreateAlignedLoad(
              PairTy, Prev->getPointerOperand(), Align(8), "lggpu.wide2");
          Prev->replaceAllUsesWith(B.CreateExtractElement(Wide, B.getInt32(0)));
          LI->replaceAllUsesWith(B.CreateExtractElement(Wide, B.getInt32(1)));
          Doomed.push_back(Prev);
          Doomed.push_back(LI);
          DoomedSet.insert(Prev);
          DoomedSet.insert(LI);
          Prev = nullptr;
          Changed = true;
        }
      }
    }

    // Stores mirror the loads.  A kernel that reads four contiguous words and
    // writes four back currently gets one wide read and four narrow writes,
    // which is half the transformation: the same four-word run at the same base
    // becomes one store_v_flat_b128, selected by the same rule as the load
    // (LGGPUISelDAGToDAG.cpp STORE_V_FLAT_B128).
    for (BasicBlock &BB : F) {
      // Two 64-bit stores at +0 and +8 are one 16-byte row as well, and the
      // selector has the row for the pair (see the v2i64 case there).  This is
      // the shape a kernel produces when it packs two floats per long to halve
      // the store count: measured on the softmax kernel, b32 stores run at 3.2
      // GB/s and b64 at 4.5, so the last doubling is worth taking.
      SmallVector<StoreInst *, 8> Stores;
      for (Instruction &I : BB) {
        auto *SI = dyn_cast<StoreInst>(&I);
        if (SI && ::getenv("LGGPU_WIDESTORE_TRACE"))
          errs() << "lggpu-widestore: store of type "
                 << *SI->getValueOperand()->getType() << " align "
                 << SI->getAlign().value() << "\n";
        const bool IsWidePair =
            EnableWideStore && SI && SI->isSimple() &&
            SI->getValueOperand()->getType()->isIntegerTy(64);
        if (IsWidePair) {
          if (::getenv("LGGPU_WIDESTORE_TRACE"))
            errs() << "lggpu-widestore: i64 store " << *SI << "\n";
          Stores.push_back(SI);
          if (Stores.size() > 2)
            Stores.erase(Stores.begin());
          if (Stores.size() != 2)
            continue;
          Value *Common = nullptr;
          bool Ok = true;
          for (unsigned k = 0; k != 2 && Ok; ++k) {
            Value *B = nullptr;
            uint64_t O = 0;
            if (k == 0) {
              if (!decomposeConstantOffset(Stores[k]->getPointerOperand(), B,
                                           O)) {
                B = Stores[k]->getPointerOperand();
                O = 0;
              }
            } else if (!decomposeConstantOffset(Stores[k]->getPointerOperand(),
                                                B, O)) {
              Ok = false;
            }
            if (!Ok)
              break;
            if (O != 16ull / 2 * k)
              Ok = false;
            if (k == 0)
              Common = B;
            else if (B != Common)
              Ok = false;
          }
          if (!Ok || !Common)
            continue;
          // Alignment: the base is usually `argument + runtime index`, whose
          // alignment is not derivable, so fall back to the promise the store
          // itself carries -- a `long` written through a cast of a float4
          // pointer keeps align 16 from the vector type, and pairing it into
          // one 128-bit row is exactly as aligned as the store already claims
          // to be.  Without this the pair stayed two b64 stores in every
          // softmax build.
          const uint64_t Provable =
              alignmentOf(Common, DL, &AC, &AssumedAligned).value();
          const uint64_t Claimed = Stores[0]->getAlign().value();
          if (::getenv("LGGPU_WIDESTORE_TRACE"))
            errs() << "lggpu-widestore: pair ok, provable " << Provable
                   << " claimed " << Claimed << "\n";
          if (Provable < 16 && Claimed < 16)
            continue;
          IRBuilder<> B(Stores[1]);
          // Assemble the 16 bytes as <4 x i32>, not <2 x i64>: v4i32 is the
          // legal 128-bit type in this target and has the STORE_V_FLAT_B128
          // row, while v2i64 is not legal and gets split back into two b64
          // stores before selection (which is exactly what happened with the
          // first version of this merge). Halves come from a bitcast to <2 x
          // i32>, not from an ashr + trunc: the two halves of an i64 are
          // sub-registers, so the bitcast form costs nothing to assemble, while
          // the shift form added an ashr, two truncs and two inserts per pair
          // -- measurable, and the reason the first merged build was slower.
          auto *I32 = Type::getInt32Ty(F.getContext());
          auto *PairTy = FixedVectorType::get(I32, 2);
          auto *VecTy = FixedVectorType::get(I32, 4);
          Value *Vec = PoisonValue::get(VecTy);
          for (unsigned k = 0; k != 2; ++k) {
            Value *Pair = B.CreateBitCast(Stores[k]->getValueOperand(), PairTy,
                                          "lggpu.ws.pair");
            for (unsigned h = 0; h != 2; ++h)
              Vec = B.CreateInsertElement(
                  Vec, B.CreateExtractElement(Pair, B.getInt32(h)),
                  B.getInt32(2 * k + h));
          }
          B.CreateAlignedStore(Vec, Common, Align(16));
          for (unsigned k = 0; k != 2; ++k)
            DoomedStores.push_back(Stores[k]);
          Stores.clear();
          Changed = true;
          continue;
        }
        // An i64 store that did not form a pair must not fall through to the
        // 32-bit path: that path clears the run on any non-i32 store, which is
        // what stopped the pair from ever accumulating two entries.
        if (IsWidePair)
          continue;
        // f32 words count as well: a kernel that writes the four components of
        // a float4 as four separate stores is exactly the shape worth merging,
        // and keeping the merge to integers made it skip every floating-point
        // kernel in favour of the long-packing workaround (which paid an ashr,
        // two truncs and two inserts per pair -- that overhead, not the 128-bit
        // row, is why the merged build came out slower).
        const bool WordLike =
            SI && SI->isSimple() &&
            !SI->getValueOperand()->getType()->isVectorTy() &&
            (SI->getValueOperand()->getType()->isIntegerTy(32) ||
             SI->getValueOperand()->getType()->isFloatTy());
        if (!WordLike) {
          if (I.mayReadOrWriteMemory())
            Stores.clear();
          continue;
        }
        Stores.push_back(SI);
        if (Stores.size() > 4)
          Stores.erase(Stores.begin());
        if (Stores.size() != 4)
          continue;

        Value *Common = nullptr;
        bool Ok = true;
        for (unsigned k = 0; k != 4 && Ok; ++k) {
          Value *B = nullptr;
          uint64_t O = 0;
          if (k == 0) {
            if (!decomposeConstantOffset(Stores[k]->getPointerOperand(), B,
                                         O)) {
              B = Stores[k]->getPointerOperand();
              O = 0;
            }
          } else if (!decomposeConstantOffset(Stores[k]->getPointerOperand(), B,
                                              O)) {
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
        }
        if (!Ok || !Common)
          continue;
        // A run may not mix element types: the four values become the four
        // lanes of one vector, so they all have to be the same type.  The scan
        // already restricts a run to i32-or-f32 values, but a run of two i32
        // and two f32 stores is still representable in that filter and is not
        // a single vector.
        Type *ElemTy = Stores[0]->getValueOperand()->getType();
        for (unsigned k = 1; k != 4; ++k)
          if (Stores[k]->getValueOperand()->getType() != ElemTy)
            Ok = false;
        if (!Ok)
          continue;
        if (alignmentOf(Common, DL, &AC, &AssumedAligned).value() < 16)
          continue;

        // Build at the LAST store: the four values are computed between the
        // first and the last one, so inserting the vector assembly before the
        // first would use values that do not dominate it.
        //
        // The vector element type must be the type of the values being merged.
        // This builder used to hard-code <4 x i32>, which is right for the i32
        // run it was written for but silently wrong for the f32 run admitted a
        // few lines above: `insertelement <4 x i32> poison, float %a, i32 0`
        // violates the instruction's invariant and asserted inside the pass
        // itself (InsertElementInst::isValidOperands).  Both element types have
        // the same 16-byte row -- v4f32 is the same b128 store with a float
        // view -- so the element type is simply taken from the first store.
        IRBuilder<> B(Stores[3]);
        auto *VecTy = FixedVectorType::get(ElemTy, 4);
        Value *Vec = PoisonValue::get(VecTy);
        for (unsigned k = 0; k != 4; ++k)
          Vec = B.CreateInsertElement(Vec, Stores[k]->getValueOperand(),
                                      B.getInt32(k));
        B.CreateAlignedStore(Vec, Common, Align(16));
        for (unsigned k = 0; k != 4; ++k)
          DoomedStores.push_back(Stores[k]);
        Stores.clear();
        Changed = true;
      }

      // Second pass on remaining unmerged 32-bit stores: pair two adjacent
      // same-type i32/float stores at +0/+4 (8-byte aligned) into a single
      // legal <2 x i32> / <2 x float> store (STORE_V_FLAT_B64).
      if (EnableWideI32PairStore) {
        SmallPtrSet<const StoreInst *, 16> DoomedStoreSet(DoomedStores.begin(),
                                                          DoomedStores.end());
        StoreInst *Prev = nullptr;
        for (Instruction &I : BB) {
          auto *SI = dyn_cast<StoreInst>(&I);
          if (SI && DoomedStoreSet.contains(SI)) {
            Prev = nullptr;
            continue;
          }
          const bool IsWord =
              SI && SI->isSimple() &&
              !SI->getValueOperand()->getType()->isVectorTy() &&
              (SI->getValueOperand()->getType()->isIntegerTy(32) ||
               SI->getValueOperand()->getType()->isFloatTy());
          if (!IsWord) {
            if (I.mayReadOrWriteMemory())
              Prev = nullptr;
            continue;
          }
          if (!Prev) {
            Prev = SI;
            continue;
          }
          if (Prev->getValueOperand()->getType() !=
                  SI->getValueOperand()->getType() ||
              Prev->getPointerAddressSpace() != SI->getPointerAddressSpace()) {
            Prev = SI;
            continue;
          }
          Value *B0 = nullptr, *B1 = nullptr;
          uint64_t O0 = 0, O1 = 0;
          if (!decomposeConstantOffset(Prev->getPointerOperand(), B0, O0)) {
            B0 = Prev->getPointerOperand();
            O0 = 0;
          }
          if (!decomposeConstantOffset(SI->getPointerOperand(), B1, O1)) {
            B1 = SI->getPointerOperand();
            O1 = 0;
          }
          if (B0 != B1 || O1 != O0 + 4 || (O0 % 8) != 0) {
            Prev = SI;
            continue;
          }
          const uint64_t Provable =
              alignmentOf(B0, DL, &AC, &AssumedAligned).value();
          const uint64_t Claimed = Prev->getAlign().value();
          if (Provable < 8 && Claimed < 8) {
            Prev = SI;
            continue;
          }
          // Build at the second store so both stored values dominate it.
          IRBuilder<> B(SI);
          Type *ElemTy = Prev->getValueOperand()->getType();
          auto *PairTy = FixedVectorType::get(ElemTy, 2);
          Value *Vec = PoisonValue::get(PairTy);
          Vec = B.CreateInsertElement(Vec, Prev->getValueOperand(),
                                      B.getInt32(0));
          Vec =
              B.CreateInsertElement(Vec, SI->getValueOperand(), B.getInt32(1));
          B.CreateAlignedStore(Vec, Prev->getPointerOperand(), Align(8));
          DoomedStores.push_back(Prev);
          DoomedStores.push_back(SI);
          DoomedStoreSet.insert(Prev);
          DoomedStoreSet.insert(SI);
          Prev = nullptr;
          Changed = true;
        }
      }
    }

    for (LoadInst *LI : Doomed)
      LI->eraseFromParent();
    for (StoreInst *SI : DoomedStores)
      SI->eraseFromParent();

    // Split unaligned (< 16 B, >= 4 B) v3/v4 i32/float loads and stores into
    // legal b64 pairs (when align >= 8 and 4 elements) or b32 scalars so
    // Clang -O2 vector merges (e.g. __builtin_lggpu_load_sm_matrix_x4 into an
    // align-4 pointer) lower cleanly instead of emitting a misaligned b128 row
    // or aborting compilation.
    SmallVector<Instruction *, 8> SplitDoomed;
    for (BasicBlock &BB : F) {
      for (Instruction &I : BB) {
        if (auto *LI = dyn_cast<LoadInst>(&I); LI && LI->isSimple()) {
          auto *VecTy = dyn_cast<FixedVectorType>(LI->getType());
          if (!VecTy)
            continue;
          Type *ElemTy = VecTy->getElementType();
          unsigned Num = VecTy->getNumElements();
          uint64_t A = LI->getAlign().value();
          if (!(ElemTy->isIntegerTy(32) || ElemTy->isFloatTy()) ||
              (Num != 3 && Num != 4) || A >= 16 || A < 4)
            continue;
          IRBuilder<> B(LI);
          Value *Ptr = LI->getPointerOperand();
          Value *Vec = PoisonValue::get(VecTy);
          if (Num == 4 && A >= 8) {
            auto *PairTy = FixedVectorType::get(ElemTy, 2);
            for (unsigned p = 0; p != 2; ++p) {
              Value *P =
                  p == 0 ? Ptr : B.CreateConstGEP1_32(ElemTy, Ptr, 2 * p);
              Value *Pair =
                  B.CreateAlignedLoad(PairTy, P, Align(8), "lggpu.ua.ld2");
              for (unsigned h = 0; h != 2; ++h)
                Vec = B.CreateInsertElement(
                    Vec, B.CreateExtractElement(Pair, B.getInt32(h)),
                    B.getInt32(2 * p + h));
            }
          } else {
            for (unsigned k = 0; k != Num; ++k) {
              Value *P = k == 0 ? Ptr : B.CreateConstGEP1_32(ElemTy, Ptr, k);
              Value *W =
                  B.CreateAlignedLoad(ElemTy, P, Align(4), "lggpu.ua.ld1");
              Vec = B.CreateInsertElement(Vec, W, B.getInt32(k));
            }
          }
          LI->replaceAllUsesWith(Vec);
          SplitDoomed.push_back(LI);
          Changed = true;
        } else if (auto *SI = dyn_cast<StoreInst>(&I); SI && SI->isSimple()) {
          Value *Val = SI->getValueOperand();
          auto *VecTy = dyn_cast<FixedVectorType>(Val->getType());
          if (!VecTy)
            continue;
          Type *ElemTy = VecTy->getElementType();
          unsigned Num = VecTy->getNumElements();
          uint64_t A = SI->getAlign().value();
          if (!(ElemTy->isIntegerTy(32) || ElemTy->isFloatTy()) ||
              (Num != 3 && Num != 4) || A >= 16 || A < 4)
            continue;
          IRBuilder<> B(SI);
          Value *Ptr = SI->getPointerOperand();
          if (Num == 4 && A >= 8) {
            auto *PairTy = FixedVectorType::get(ElemTy, 2);
            for (unsigned p = 0; p != 2; ++p) {
              Value *Pair = PoisonValue::get(PairTy);
              for (unsigned h = 0; h != 2; ++h)
                Pair = B.CreateInsertElement(
                    Pair, B.CreateExtractElement(Val, B.getInt32(2 * p + h)),
                    B.getInt32(h));
              Value *P =
                  p == 0 ? Ptr : B.CreateConstGEP1_32(ElemTy, Ptr, 2 * p);
              B.CreateAlignedStore(Pair, P, Align(8));
            }
          } else {
            for (unsigned k = 0; k != Num; ++k) {
              Value *P = k == 0 ? Ptr : B.CreateConstGEP1_32(ElemTy, Ptr, k);
              Value *W = B.CreateExtractElement(Val, B.getInt32(k));
              B.CreateAlignedStore(W, P, Align(4));
            }
          }
          SplitDoomed.push_back(SI);
          Changed = true;
        }
      }
    }
    for (Instruction *I : SplitDoomed)
      I->eraseFromParent();
    return Changed;
  }
};

} // namespace

char LGGPUWideLoad::ID = 0;
INITIALIZE_PASS(LGGPUWideLoad, "lggpu-wide-load",
                "Merge adjacent i32 loads into one wide row", false, false)
FunctionPass *llvm::createLGGPUWideLoadPass() { return new LGGPUWideLoad(); }
