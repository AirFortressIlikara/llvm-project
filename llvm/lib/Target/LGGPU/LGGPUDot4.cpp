//===-- LGGPUDot4.cpp - capture the packed byte dot product in IR ----------===//
//
// Why this pass exists
// --------------------
// The selector's `packedDot4` matcher recognises four byte products of two words and lowers them to
// `v_dp4a_*`.  It works on the witness (`test/Phase2/i32_dp4a.ll`, 25 instructions) but not on a
// kernel that loads its words: by selection time the byte extraction has been folded into a bit-field
// extract whose offset and width are registers, so the DAG no longer has the shape the matcher reads
// (journal/lg200/dp4a-pattern-dies-with-loads-20261113.md).
//
// At IR level the pattern is stable, whether the words are arguments or loads:
//
//   %s = ashr exact i32 (shl i32 %w, 24 - 8*idx), 24          ; signed byte idx of %w
//   %p = mul nsw i32 %sa, %sb
//   %t = add i32 %p, %p2 ...                                  ; four products plus one accumulator
//
// This pass rewrites exactly that shape into a call to `llvm.lggpu.dp4a.i8.u8`, which selection turns
// into one `v_dp4a_i8_u8_i32`.  It bails on anything it does not fully understand: four products, one
// shared pair of words, distinct byte indices 0..3, and one accumulator term.
//===----------------------------------------------------------------------===//

#include "LGGPU.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/IntrinsicsLGGPU.h"
#include "llvm/Pass.h"

using namespace llvm;

namespace {

// A byte of `Word`: either the signed form ashr(shl(w, 24-8i), 24) or the unsigned form
// and(lshr(w, 8i), 255).
bool matchByte(Value *V, Value *&Word, unsigned &Index, bool &Signed) {
  if (auto *SRA = dyn_cast<BinaryOperator>(V)) {
    if (SRA->getOpcode() == Instruction::AShr)
      if (auto *C = dyn_cast<ConstantInt>(SRA->getOperand(1)))
        if (C->getZExtValue() == 24) {
          Value *Src = SRA->getOperand(0);
          unsigned Left = 0;
          if (auto *SH = dyn_cast<BinaryOperator>(Src))
            if (SH->getOpcode() == Instruction::Shl)
              if (auto *CL = dyn_cast<ConstantInt>(SH->getOperand(1)))
                if (CL->getZExtValue() <= 24 && CL->getZExtValue() % 8 == 0) {
                  Left = static_cast<unsigned>(CL->getZExtValue());
                  Src = SH->getOperand(0);
                }
          Word = Src;
          Index = (24 - Left) / 8;
          Signed = true;
          return true;
        }
  }
  if (auto *AND = dyn_cast<BinaryOperator>(V)) {
    if (AND->getOpcode() == Instruction::And)
      if (auto *M = dyn_cast<ConstantInt>(AND->getOperand(1)))
        if (M->getZExtValue() == 255) {
          Value *Src = AND->getOperand(0);
          unsigned Idx = 0;
          if (auto *SRL = dyn_cast<BinaryOperator>(Src))
            if (SRL->getOpcode() == Instruction::LShr)
              if (auto *C = dyn_cast<ConstantInt>(SRL->getOperand(1)))
                if (C->getZExtValue() <= 24 && C->getZExtValue() % 8 == 0) {
                  Idx = static_cast<unsigned>(C->getZExtValue() / 8);
                  Src = SRL->getOperand(0);
                }
          Word = Src;
          Index = Idx;
          Signed = false;
          return true;
        }
  }
  return false;
}

// Flatten an add tree into its leaves.
void flattenAdds(Value *V, SmallVectorImpl<Value *> &Terms) {
  if (auto *BO = dyn_cast<BinaryOperator>(V))
    if (BO->getOpcode() == Instruction::Add && BO->getType()->isIntegerTy(32)) {
      flattenAdds(BO->getOperand(0), Terms);
      flattenAdds(BO->getOperand(1), Terms);
      return;
    }
  Terms.push_back(V);
}

struct LGGPUDot4 : public FunctionPass {
  static char ID;
  LGGPUDot4() : FunctionPass(ID) {}

  bool runOnFunction(Function &F) override {
    SmallVector<Instruction *, 8> Erase;
    bool Changed = false;
    for (Instruction &I : instructions(F)) {
      if (!I.getType()->isIntegerTy(32))
        continue;
      if (!isa<BinaryOperator>(I) || I.getOpcode() != Instruction::Add)
        continue;

      SmallVector<Value *, 8> Terms;
      flattenAdds(&I, Terms);
      if (Terms.size() != 5)
        continue;

      // One accumulator, four products that share the same two words and cover bytes 0..3.
      Value *Acc = nullptr;
      Value *WordA = nullptr;
      Value *WordB = nullptr;
      bool SignedA = false;
      bool SignedB = false;
      unsigned Seen = 0;
      bool Ok = true;
      for (Value *T : Terms) {
        auto *Mul = dyn_cast<BinaryOperator>(T);
        if (!Mul || Mul->getOpcode() != Instruction::Mul) {
          if (Acc) {
            Ok = false;
            break;
          }
          Acc = T;
          continue;
        }
        Value *Aw = nullptr, *Bw = nullptr;
        unsigned Ai = 0, Bi = 0;
        bool As = false, Bs = false;
        if (!matchByte(Mul->getOperand(0), Aw, Ai, As) ||
            !matchByte(Mul->getOperand(1), Bw, Bi, Bs) || Ai != Bi) {
          Ok = false;
          break;
        }
        if (!WordA) {
          WordA = Aw;
          WordB = Bw;
          SignedA = As;
          SignedB = Bs;
        } else if (Aw != WordA || Bw != WordB || As != SignedA || Bs != SignedB) {
          Ok = false;
          break;
        }
        if (Seen & (1u << Ai)) {
          Ok = false;
          break;
        }
        Seen |= 1u << Ai;
      }
      if (!Ok || !Acc || Seen != 15)
        continue;
      // All four signedness combinations have a selector row, so the kind travels with the call
      // rather than being forced to one pairing.
      const unsigned Kind = (SignedA ? 2u : 0u) | (SignedB ? 1u : 0u);

      IRBuilder<> B(&I);
      Module *M = F.getParent();
      FunctionCallee Fn = Intrinsic::getOrInsertDeclaration(M, Intrinsic::lggpu_dp4a);
      Value *KindV = ConstantInt::get(Type::getInt32Ty(F.getContext()), Kind);
      Value *Call = B.CreateCall(Fn, {WordA, WordB, KindV});
      Value *Sum = B.CreateAdd(Acc, Call);
      I.replaceAllUsesWith(Sum);
      Erase.push_back(&I);
      Changed = true;
    }
    for (Instruction *I : Erase)
      I->eraseFromParent();
    return Changed;
  }
};

char LGGPUDot4::ID = 0;

}  // namespace

namespace llvm {
FunctionPass *createLGGPUDot4Pass() { return new LGGPUDot4(); }
void initializeLGGPUDot4Pass(PassRegistry &Registry) {
  (void)Registry;
}
}  // namespace llvm
