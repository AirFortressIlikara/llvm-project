//===-- LGGPUMatrixize.cpp - turn a wave-level byte dot product into the tensor
// row ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// What this matches, and why only this
// ------------------------------------
// `v_mma_323216` computes, per window word, the four-byte dot product of one A
// word with one B word, **times four**, because the hardware sums the four
// lanes of a quad (measured: one-hot 1x1 -> 4, 2x1 -> 8, 0x01010101 squared ->
// 16; and the row index of A sits at lane/4).
//
// Scalar code computes a value per work item.  So a per-lane `dot4` is NOT
// equivalent to the instruction -- replacing it would multiply the answer by
// four.  The only shape that is provably equivalent is one that already
// produces the quad-summed value:
//
//   4 * sum over the four bytes b of ((A >> 8b) & 255) * ((B >> 8b) & 255)
//
// which is exactly what a kernel writes when it is doing wave-level arithmetic
// deliberately.  This pass matches that shape and nothing looser: a pattern
// that accepted any byte dot product would be wrong for every ordinary kernel
// while looking right wherever the factor of four is absorbed downstream (a
// scale, a normalisation, a comparison).
//
// The rewrite
// -----------
//   acc_fill(0); mma.323216.u8.u8.acc.win(<A,0,0,0>, <B,0,0,0>); result =
//   acc_win_word(1)
//
// Window word 1 is where the (j=0, k=0) pair lands (measured: A word j, B word
// k -> 8j+2k and 8j+2k+1, word 0 being the channel-zero slot).
//
//===----------------------------------------------------------------------===//

#include "LGGPU.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/IntrinsicsLGGPU.h"
#include "llvm/IR/Module.h"
#include "llvm/Pass.h"
#include "llvm/Support/Debug.h"

using namespace llvm;

#define DEBUG_TYPE "lggpu-matrixize"

namespace {

/// One operand of a matched byte product: the 32-bit value and the byte index
/// both sides agreed on.
struct ByteTerm {
  Value *A = nullptr;
  Value *B = nullptr;
  unsigned Byte = 0;
};

/// Match `(V >> 8*Byte) & 255` and return V and Byte.
static bool matchByteExtract(Value *V, Value *&Out, unsigned &Byte) {
  auto *And = dyn_cast<BinaryOperator>(V);
  if (!And || And->getOpcode() != Instruction::And)
    return false;
  auto *Mask = dyn_cast<ConstantInt>(And->getOperand(1));
  if (!Mask || Mask->getZExtValue() != 255)
    return false;
  Value *Shifted = And->getOperand(0);
  if (auto *Sh = dyn_cast<BinaryOperator>(Shifted)) {
    if (Sh->getOpcode() == Instruction::LShr ||
        Sh->getOpcode() == Instruction::AShr) {
      auto *Amount = dyn_cast<ConstantInt>(Sh->getOperand(1));
      if (!Amount || Amount->getZExtValue() % 8 != 0 ||
          Amount->getZExtValue() / 8 > 3)
        return false;
      Out = Sh->getOperand(0);
      Byte = (unsigned)(Amount->getZExtValue() / 8);
      return true;
    }
  }
  // A plain `V & 255` is byte zero.
  Out = Shifted;
  Byte = 0;
  return true;
}

/// Match one `byteOf(A,b) * byteOf(B,b)` term.
static bool matchProduct(Value *V, ByteTerm &T) {
  auto *Mul = dyn_cast<BinaryOperator>(V);
  if (!Mul || Mul->getOpcode() != Instruction::Mul)
    return false;
  Value *AL = nullptr, *BL = nullptr;
  unsigned BL0 = 0, BL1 = 0;
  if (!matchByteExtract(Mul->getOperand(0), AL, BL0))
    return false;
  if (!matchByteExtract(Mul->getOperand(1), BL, BL1))
    return false;
  if (BL0 != BL1)
    return false;
  T.A = AL;
  T.B = BL;
  T.Byte = BL0;
  return true;
}

class LGGPUMatrixize : public FunctionPass {
public:
  static char ID;
  LGGPUMatrixize() : FunctionPass(ID) {}

  bool runOnFunction(Function &F) override {
    SmallVector<Instruction *, 8> Doomed;
    bool Changed = false;
    for (Instruction &I : instructions(F)) {
      auto *Mul = dyn_cast<BinaryOperator>(&I);
      if (!Mul || Mul->getOpcode() != Instruction::Mul ||
          !Mul->getType()->isIntegerTy(32))
        continue;
      // One side must be the constant four; the other the four-term sum.
      auto *Factor = dyn_cast<ConstantInt>(Mul->getOperand(1));
      Value *Sum = Mul->getOperand(0);
      if (!Factor) {
        Factor = dyn_cast<ConstantInt>(Mul->getOperand(0));
        Sum = Mul->getOperand(1);
      }
      if (!Factor || Factor->getZExtValue() != 4)
        continue;

      // Collect the flattened add tree and require exactly four products with
      // distinct bytes, agreeing operands.
      SmallVector<Value *, 8> Work{Sum};
      SmallVector<ByteTerm, 4> Terms;
      bool Ok = true;
      while (!Work.empty() && Ok) {
        Value *V = Work.pop_back_val();
        auto *Add = dyn_cast<BinaryOperator>(V);
        if (Add && Add->getOpcode() == Instruction::Add) {
          Work.push_back(Add->getOperand(0));
          Work.push_back(Add->getOperand(1));
          continue;
        }
        ByteTerm T;
        if (!matchProduct(V, T)) {
          Ok = false;
          break;
        }
        Terms.push_back(T);
      }
      if (!Ok || Terms.size() != 4)
        continue;
      Value *A = Terms[0].A, *B = Terms[0].B;
      // The fold needs the four products to name bytes 0..3 exactly once each.
      // `T.Byte` is also a subscript into the array below, so an out-of-range
      // index would write past its end -- and the check that keeps it in range
      // lives in matchByteExtract, on the far side of a whole sum-tree match.
      // Test it here, where the subscript is taken, so the write cannot depend
      // on a property established somewhere else.  `T.Byte` is unsigned, which
      // is why only the upper bound is needed.
      bool Bytes[4] = {false, false, false, false};
      for (const ByteTerm &T : Terms) {
        if (T.A != A || T.B != B || T.Byte >= 4) {
          Ok = false;
          break;
        }
        Bytes[T.Byte] = true;
      }
      for (bool S : Bytes)
        if (!S)
          Ok = false;
      if (!Ok)
        continue;

      // The rewrite.  acc_fill gives the window a defined value; the MMA needs
      // both operands as four-word vectors, and only word zero carries the
      // matched value, so the other words are zero.
      Module *M = F.getParent();
      IRBuilder<> Builder(Mul);
      LLVMContext &Ctx = M->getContext();
      Type *V4 = FixedVectorType::get(Type::getInt32Ty(Ctx), 4);
      // The operands need not be constants, so the four-word vectors are built
      // element by element: only word zero carries the matched value, the rest
      // are zero.
      auto Splat = [&](Value *W) {
        Value *Vec = PoisonValue::get(V4);
        Vec = Builder.CreateInsertElement(Vec, W, Builder.getInt32(0));
        for (unsigned k = 1; k != 4; ++k)
          Vec = Builder.CreateInsertElement(Vec, Builder.getInt32(0),
                                            Builder.getInt32(k));
        return Vec;
      };
      Function *Fill = Intrinsic::getOrInsertDeclaration(
          M, Intrinsic::lggpu_mma_323216_acc_fill);
      Builder.CreateCall(Fill, {Builder.getInt32(0)});
      Function *Mma = Intrinsic::getOrInsertDeclaration(
          M, Intrinsic::lggpu_mma_323216_u8_u8_acc_win);
      Builder.CreateCall(Mma, {Splat(A), Splat(B)});
      Function *Word = Intrinsic::getOrInsertDeclaration(
          M, Intrinsic::lggpu_mma_323216_acc_win_word);
      Value *Res = Builder.CreateCall(Word, {Builder.getInt32(1)});
      Mul->replaceAllUsesWith(Res);
      Doomed.push_back(Mul);
      Changed = true;
    }
    for (Instruction *I : Doomed)
      I->eraseFromParent();
    return Changed;
  }
};

} // end anonymous namespace

char LGGPUMatrixize::ID = 0;

INITIALIZE_PASS(LGGPUMatrixize, "lggpu-matrixize",
                "Fold a wave-level byte dot product into the tensor row", false,
                false)

FunctionPass *llvm::createLGGPUMatrixizePass() { return new LGGPUMatrixize(); }
