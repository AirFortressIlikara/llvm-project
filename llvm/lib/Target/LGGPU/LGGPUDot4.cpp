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

// A four-bit field of `Word`: `and (lshr Word, 4*Index), 15`, with Index 0 written as `and Word, 15`.
//
// This is how a nibble reaches this pass: the source writes the byte spread `w & 0x0F0F0F0F` and then takes byte
// b of it, and instcombine folds that to `(w >> 4b) & 15` -- so the spread the selector's matcher wants is gone by
// the time anything downstream looks.  Recognising the folded form is what lets this pass put it back.
bool matchNibble(Value *V, Value *&Word, unsigned &Index) {
  // A bare `lshr Word, 28` is nibble 7: the `& 15` is redundant because only four bits are left, and instcombine
  // deletes it.  This is the shape the top nibble actually reaches the pass in.
  if (auto *SRL = dyn_cast<BinaryOperator>(V))
    if (SRL->getOpcode() == Instruction::LShr)
      if (auto *C = dyn_cast<ConstantInt>(SRL->getOperand(1)))
        if (C->getZExtValue() == 28) {
          Word = SRL->getOperand(0);
          Index = 7;
          return true;
        }
  auto *AND = dyn_cast<BinaryOperator>(V);
  if (!AND || AND->getOpcode() != Instruction::And)
    return false;
  auto *M = dyn_cast<ConstantInt>(AND->getOperand(1));
  if (!M || M->getZExtValue() != 15)
    return false;
  Value *Src = AND->getOperand(0);
  unsigned Idx = 0;
  if (auto *SRL = dyn_cast<BinaryOperator>(Src))
    if (SRL->getOpcode() == Instruction::LShr)
      if (auto *C = dyn_cast<ConstantInt>(SRL->getOperand(1))) {
        const unsigned S = static_cast<unsigned>(C->getZExtValue());
        if (S > 28 || S % 4 != 0)
          return false;
        Idx = S / 4;
        Src = SRL->getOperand(0);
      }
  Word = Src;
  Index = Idx;
  return true;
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

      // Four-bit weights: one accumulator plus four products whose weight factor is a nibble of one word and whose
      // activation factor is a signed byte of another.  The four nibbles are one half of the word -- {0,2,4,6} is
      // the low half, {1,3,5,7} the high -- which is exactly the byte spread `w & 0x0F0F0F0F` / `(w >> 4) & 0x0F0F0F0F`.
      // Instcombine folds that spread away, so the q4 kernel used to compile to zero dp4a and one v_mad per weight;
      // here the spread is rebuilt after canonicalisation and the four products become one v_dp4a.
      // (work/llm15b-ops.md 268, and journal/lg200/dp4a-q4-cost-retracted-20261113.md for why the source cannot do it.)
      {
        Value *Acc = nullptr, *NibWord = nullptr, *ActWord = nullptr;
        unsigned Base = 0;
        bool Ok = true;
        unsigned Seen = 0;
        bool First = true;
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
          Value *NW = nullptr, *AW = nullptr;
          unsigned Ni = 0, Ai = 0;
          bool As = false;
          // The kernel writes the activation first (`mul nsw %act_byte, %nibble`), but the order is not part of the
          // contract: accept either, as long as one operand is a nibble and the other a signed byte.
          const bool NibbleFirst = matchNibble(Mul->getOperand(0), NW, Ni) &&
                                   matchByte(Mul->getOperand(1), AW, Ai, As) && As;
          const bool ByteFirst = !NibbleFirst && matchByte(Mul->getOperand(0), AW, Ai, As) && As &&
                                 matchNibble(Mul->getOperand(1), NW, Ni);
          if (!NibbleFirst && !ByteFirst) {
            Ok = false;
            break;
          }
          // Nibble 2b pairs with byte b of the activation word: that is the low half; 2b+1 is the high half.
          const unsigned Half = Ni & 1u;
          if (Ni / 2u != Ai) {
            Ok = false;
            break;
          }
          if (!First && (NW != NibWord || AW != ActWord || Half != Base)) {
            Ok = false;
            break;
          }
          if (First) {
            NibWord = NW;
            ActWord = AW;
            Base = Half;
            First = false;
          }
          if (Seen & (1u << Ai)) {
            Ok = false;
            break;
          }
          Seen |= 1u << Ai;
        }
        if (::getenv("LGGPU_DOT4_TRACE"))
          errs() << "lggpu-dot4: q4 tree ok=" << Ok << " acc=" << (Acc != nullptr)
                 << " nib=" << (NibWord != nullptr) << " act=" << (ActWord != nullptr)
                 << " seen=" << Seen << " base=" << Base << "\n";
        if (Ok && Acc && NibWord && ActWord && Seen == 15) {
          IRBuilder<> B(&I);
          Module *M = F.getParent();
          FunctionCallee Fn = Intrinsic::getOrInsertDeclaration(M, Intrinsic::lggpu_dp4a);
          Value *Spread = Base == 0
                              ? B.CreateAnd(NibWord, B.getInt32(0x0F0F0F0F), "q4.lo")
                              : B.CreateAnd(B.CreateLShr(NibWord, B.getInt32(4)), B.getInt32(0x0F0F0F0F), "q4.hi");
          // Activation signed, weights unsigned: kind 2 is the (i8, u8) row.
          Value *KindV = ConstantInt::get(Type::getInt32Ty(F.getContext()), 2);
          Value *Call = B.CreateCall(Fn, {ActWord, Spread, KindV});
          I.replaceAllUsesWith(B.CreateAdd(Acc, Call));
          Erase.push_back(&I);
          Changed = true;
          continue;
        }
      }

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
