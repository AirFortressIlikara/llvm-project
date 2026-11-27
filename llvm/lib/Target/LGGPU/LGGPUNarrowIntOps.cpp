//===-- LGGPUNarrowIntOps.cpp - promote i8/i16 arithmetic to i32 ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The ISA has 32-bit and 64-bit integer ALU rows only; 8- and 16-bit integers
// are storage types. IR that reaches SelectionDAG with narrow arithmetic is
// promoted by the generic legalizer into *i16* operations, and the selector
// has no such row, so it dies with "Cannot select: i16 = add ...". The first
// occurrence outside our own tests was clpeak's compute_char_alt_v1, whose
// `x = x*x + c` chain on `char` becomes an i16 add of an anyext i8 load
// (2026-11-01).
//
// Widen here instead, before the unmodelled-operation check and again just
// before instruction selection (generic IR passes may reintroduce narrow
// operations after the first run). Every rewrite keeps the wrapping semantics
// of the narrow type: the operation is done in i32 and truncated back, and
// shift amounts are masked to the narrow width so `x << 20` still shifts by 4
// (C leaves this undefined, OpenCL C defines it as modulo the width).
//
//===----------------------------------------------------------------------===//

#include "LGGPU.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"

using namespace llvm;

namespace {

bool isNarrowInt(Type *Ty) {
  return Ty->isIntegerTy(8) || Ty->isIntegerTy(16);
}

/// Rewrite one instruction, or return false when it is not a narrow
/// arithmetic operation we know how to widen.
bool widenInstruction(Instruction &I) {
  Type *Ty = I.getType();
  if (!isNarrowInt(Ty))
    return false;

  IRBuilder<> B(&I);
  Type *I32 = B.getInt32Ty();
  unsigned Bits = Ty->getIntegerBitWidth();

  if (auto *BO = dyn_cast<BinaryOperator>(&I)) {
    unsigned Op = BO->getOpcode();
    switch (Op) {
    case Instruction::Add:
    case Instruction::Sub:
    case Instruction::Mul:
    case Instruction::And:
    case Instruction::Or:
    case Instruction::Xor:
      break;
    case Instruction::Shl:
    case Instruction::LShr:
    case Instruction::AShr:
      // The shift amount has to be masked to the narrow width before the wide
      // shift, otherwise the wide shift moves bits in from the wrong place.
      break;
    case Instruction::UDiv:
    case Instruction::URem:
    case Instruction::SDiv:
    case Instruction::SRem:
      // Division was the one arithmetic family left narrow, and a 16-bit constant
      // division lowers into a 16-bit mulhi/shift pair that the selector has no
      // row for ("Cannot select: t15: i16 = srl", journal section 142).  Widening
      // is exact here too: zero-extending preserves an unsigned value and
      // sign-extending preserves a signed one, so the wide division answers the
      // same bits as the narrow one and the truncation is lossless.
      break;
    default:
      return false;
    }

    const bool IsShift = Op == Instruction::Shl || Op == Instruction::LShr ||
                         Op == Instruction::AShr;
    const bool Signed = Op == Instruction::AShr || Op == Instruction::SDiv ||
                        Op == Instruction::SRem;
    Value *Lhs = Signed
                     ? B.CreateSExt(BO->getOperand(0), I32)
                     : B.CreateZExt(BO->getOperand(0), I32);
    Value *Rhs;
    if (IsShift) {
      Value *Amount = B.CreateZExt(BO->getOperand(1), I32);
      Rhs = B.CreateAnd(Amount, B.getInt32(Bits - 1));
    } else if (Signed) {
      // A signed division needs the divisor sign-extended too, or a negative
      // divisor turns into a large positive one.
      Rhs = B.CreateSExt(BO->getOperand(1), I32);
    } else {
      Rhs = B.CreateZExt(BO->getOperand(1), I32);
    }
    Value *Wide = B.CreateBinOp(static_cast<Instruction::BinaryOps>(Op), Lhs, Rhs);
    Value *Narrow = B.CreateTrunc(Wide, Ty);
    // Every use now reads the truncated wide result; the narrow operation
    // itself must go away, or the unmodelled-operation check (and the selector)
    // still see it.
    I.replaceAllUsesWith(Narrow);
    I.eraseFromParent();
    return true;
  }

  if (auto *Sel = dyn_cast<SelectInst>(&I)) {
    // A narrow select keeps the same condition; only the arms change.
    Value *TrueV = B.CreateZExt(Sel->getTrueValue(), I32);
    Value *FalseV = B.CreateZExt(Sel->getFalseValue(), I32);
    Value *Wide = B.CreateSelect(Sel->getCondition(), TrueV, FalseV);
    Value *Narrow = B.CreateTrunc(Wide, Ty);
    I.replaceAllUsesWith(Narrow);
    I.eraseFromParent();
    return true;
  }

  return false;
}

/// Rewrite one half-precision arithmetic instruction in single precision, or
/// return false when it is not one of the operations this is exact for.
///
/// The ISA has no half rows for arithmetic, so `fadd half` had to be refused
/// (journal section 167).  Widening is exact for a *single* operation: f32 carries
/// more than twice the significand plus two bits of f16, so computing in f32 and
/// rounding once to f16 yields the same result as a correctly rounded f16
/// operation.  That covers add, subtract, multiply and divide; a fused multiply-add
/// would round twice and is deliberately left out.
bool widenHalfInstruction(Instruction &I) {
  if (!I.getType()->isHalfTy())
    return false;
  auto *BO = dyn_cast<BinaryOperator>(&I);
  if (!BO)
    return false;
  switch (BO->getOpcode()) {
  case Instruction::FAdd:
  case Instruction::FSub:
  case Instruction::FMul:
  case Instruction::FDiv:
    break;
  default:
    return false;
  }
  if (!BO->getOperand(0)->getType()->isHalfTy() ||
      !BO->getOperand(1)->getType()->isHalfTy())
    return false;
  IRBuilder<> B(&I);
  Type *F32 = B.getFloatTy();
  Value *L = B.CreateFPExt(BO->getOperand(0), F32);
  Value *R = B.CreateFPExt(BO->getOperand(1), F32);
  Value *Wide = B.CreateBinOp(static_cast<Instruction::BinaryOps>(BO->getOpcode()),
                              L, R);
  Value *Narrow = B.CreateFPTrunc(Wide, I.getType());
  I.replaceAllUsesWith(Narrow);
  I.eraseFromParent();
  return true;
}

/// Promotion pass: half-width integer arithmetic to i32 (exact for +, -, *, &, |,
/// ^, shifts and division) and half-precision arithmetic to f32 (exact for a
/// single operation).  Both exist so the selector never sees an operation the
/// catalogue has no row for.
class LGGPUNarrowIntOps final : public FunctionPass {
public:
  static char ID;

  LGGPUNarrowIntOps() : FunctionPass(ID) {}

  StringRef getPassName() const override { return "LGGPU narrow integer promotion"; }

  bool runOnFunction(Function &F) override {
    // Collect first: the rewrites append new instructions to the same blocks.
    SmallVector<Instruction *, 32> Work;
    for (BasicBlock &BB : F)
      for (Instruction &I : BB)
        Work.push_back(&I);

    bool Changed = false;
    for (Instruction *I : Work) {
      // The rewrite erases the original operation, so a pointer that is
      // already gone is skipped rather than dereferenced.
      if (I->getParent() == nullptr)
        continue;
      Changed |= widenInstruction(*I);
      // widenInstruction rewrites and erases, so re-check the parent before the
      // half-precision pass looks at the same pointer.
      if (I->getParent() == nullptr)
        continue;
      Changed |= widenHalfInstruction(*I);
    }
    return Changed;
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
  }
};

} // namespace

char LGGPUNarrowIntOps::ID = 0;

INITIALIZE_PASS(LGGPUNarrowIntOps, "lggpu-narrow-int-ops",
                "Promote i8/i16 arithmetic to i32 with truncation", false, false)

FunctionPass *llvm::createLGGPUNarrowIntOpsPass() {
  return new LGGPUNarrowIntOps();
}
