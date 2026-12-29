//===-- LGGPUDot4.cpp - capture the packed byte dot product in IR
//----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Why this pass exists
// --------------------
// The selector's `packedDot4` matcher recognises four byte products of two
// words and lowers them to `v_dp4a_*`.  It works on the witness
// (`test/Phase2/i32_dp4a.ll`, 25 instructions) but not on a kernel that loads
// its words: by selection time the byte extraction has been folded into a
// bit-field extract whose offset and width are registers, so the DAG no longer
// has the shape the matcher reads.
//
// At IR level the pattern is stable, whether the words are arguments or loads:
//
//   %s = ashr exact i32 (shl i32 %w, 24 - 8*idx), 24          ; signed byte idx
//   of %w %p = mul nsw i32 %sa, %sb %t = add i32 %p, %p2 ... ; four products
//   plus one accumulator
//
// This pass rewrites exactly that shape into a call to `llvm.lggpu.dp4a.i8.u8`,
// which selection turns into one `v_dp4a_i8_u8_i32`.  It bails on anything it
// does not fully understand: four products, one shared pair of words, distinct
// byte indices 0..3, and one accumulator term.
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

// A byte of `Word`:
//   - signed:   ashr(shl(w, 24-8i), 24) or sext(trunc(lshr(w, 8i)) to i8)
//   - unsigned: and(lshr(w, 8i), 255), zext(trunc(lshr(w, 8i)) to i8), or
//               bare lshr(w, 24) (InstCombine drops `& 255` at shift 24).
bool matchByte(Value *V, Value *&Word, unsigned &Index, bool &Signed) {
  // Bare `lshr w, 24` is unsigned byte 3.
  if (auto *SRL = dyn_cast<BinaryOperator>(V)) {
    if (SRL->getOpcode() == Instruction::LShr)
      if (auto *C = dyn_cast<ConstantInt>(SRL->getOperand(1)))
        if (C->getZExtValue() == 24) {
          Word = SRL->getOperand(0);
          Index = 3;
          Signed = false;
          return true;
        }
  }
  // Signed/unsigned `sext`/`zext (trunc (lshr? w, 8i) to i8)`.
  if (isa<SExtInst>(V) || isa<ZExtInst>(V)) {
    auto *Cast = cast<CastInst>(V);
    if (auto *Tr = dyn_cast<TruncInst>(Cast->getOperand(0))) {
      if (Tr->getType()->isIntegerTy(8) &&
          Tr->getOperand(0)->getType()->isIntegerTy(32)) {
        Value *Src = Tr->getOperand(0);
        unsigned Idx = 0;
        if (auto *SRL = dyn_cast<BinaryOperator>(Src)) {
          if (SRL->getOpcode() == Instruction::LShr ||
              (isa<SExtInst>(V) && SRL->getOpcode() == Instruction::AShr))
            if (auto *C = dyn_cast<ConstantInt>(SRL->getOperand(1)))
              if (C->getZExtValue() <= 24 && C->getZExtValue() % 8 == 0) {
                Idx = static_cast<unsigned>(C->getZExtValue() / 8);
                Src = SRL->getOperand(0);
              }
        }
        Word = Src;
        Index = Idx;
        Signed = isa<SExtInst>(V);
        return true;
      }
    }
  }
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

// A four-bit field of `Word`: `and (lshr Word, 4*Index), 15`, with Index 0
// written as `and Word, 15`.
//
// This is how a nibble reaches this pass: the source writes the byte spread `w
// & 0x0F0F0F0F` and then takes byte b of it, and instcombine folds that to `(w
// >> 4b) & 15` -- so the spread the selector's matcher wants is gone by the
// time anything downstream looks.  Recognising the folded form is what lets
// this pass put it back.
bool matchNibble(Value *V, Value *&Word, unsigned &Index) {
  // A bare `lshr Word, 28` is nibble 7: the `& 15` is redundant because only
  // four bits are left, and instcombine deletes it.  This is the shape the top
  // nibble actually reaches the pass in.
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

// One half (low or high) of a weight word, collecting the four byte products
// that belong to it.
struct Q4Group {
  Value *NibWord = nullptr;
  Value *ActWord = nullptr;
  unsigned Half = 0;
  unsigned Seen = 0;
  unsigned Count = 0;
};

// Rewrite every complete nibble group inside `Terms` into one dp4a and rebuild
// the sum from the leftovers.
//
// Returns false without changing anything when a product cannot be classified
// as a nibble/byte pair or a half is incomplete: the tree then keeps its scalar
// form, which is always correct.  The caller's tree may be any size -- the
// reassociation pass merges a block's eight halves into one sum, so the
// grouping is recovered from the terms.
bool rewriteNibbleGroups(Instruction *Root, ArrayRef<Value *> Terms,
                         SmallVectorImpl<Instruction *> &Erase) {
  SmallVector<Q4Group, 4> Groups;
  SmallVector<Value *, 8> Left;
  for (Value *T : Terms) {
    auto *Mul = dyn_cast<BinaryOperator>(T);
    if (!Mul || Mul->getOpcode() != Instruction::Mul) {
      Left.push_back(T);
      continue;
    }
    Value *NW = nullptr, *AW = nullptr;
    unsigned Ni = 0, Ai = 0;
    bool As = false;
    // The kernel writes the activation as the first operand; the order is not
    // part of the contract.
    const bool NibbleFirst = matchNibble(Mul->getOperand(0), NW, Ni) &&
                             matchByte(Mul->getOperand(1), AW, Ai, As) && As;
    const bool ByteFirst = !NibbleFirst &&
                           matchByte(Mul->getOperand(0), AW, Ai, As) && As &&
                           matchNibble(Mul->getOperand(1), NW, Ni);
    // Nibble 2b pairs with byte b of the activation word: the low half.  2b+1
    // is the high half.
    if ((!NibbleFirst && !ByteFirst) || Ni / 2u != Ai) {
      // Not a nibble/byte product -- pointer arithmetic gets folded into the
      // same integer sums.  Keep it as a leftover instead of abandoning the
      // tree: abandoning was why a kernel whose loop body also multiplies for
      // addressing compiled to zero dp4a while the same product shape alone
      // matched.
      Left.push_back(T);
      continue;
    }
    const unsigned Half = Ni & 1u;
    Q4Group *G = nullptr;
    for (Q4Group &C : Groups)
      if (C.NibWord == NW && C.Half == Half) {
        G = &C;
        break;
      }
    if (G == nullptr) {
      Groups.push_back(Q4Group{NW, AW, Half, 0u, 0u});
      G = &Groups.back();
    }
    if (G->ActWord != AW || (G->Seen & (1u << Ai)) != 0)
      return false;
    G->Seen |= 1u << Ai;
    G->Count++;
  }
  if (Groups.empty())
    return false;
  for (const Q4Group &G : Groups)
    if (G.Seen != 15u || G.Count != 4u) {
      if (::getenv("LGGPU_DOT4_TRACE"))
        errs() << "lggpu-dot4: incomplete group seen=" << G.Seen
               << " count=" << G.Count << "\n";
      return false;
    }
  if (::getenv("LGGPU_DOT4_TRACE"))
    errs() << "lggpu-dot4: rewrite " << Groups.size() << " groups, "
           << Left.size() << " leftovers\n";

  IRBuilder<> B(Root);
  FunctionCallee Fn = Intrinsic::getOrInsertDeclaration(Root->getModule(),
                                                        Intrinsic::lggpu_dp4a);
  Value *Sum = nullptr;
  for (Value *L : Left) {
    auto *C = dyn_cast<ConstantInt>(L);
    if (C != nullptr && C->isZero())
      continue;
    Sum = Sum != nullptr ? B.CreateAdd(Sum, L) : L;
  }
  for (const Q4Group &G : Groups) {
    Value *Spread =
        G.Half == 0 ? B.CreateAnd(G.NibWord, B.getInt32(0x0F0F0F0F), "q4.lo")
                    : B.CreateAnd(B.CreateLShr(G.NibWord, B.getInt32(4)),
                                  B.getInt32(0x0F0F0F0F), "q4.hi");
    // Activation signed, weights unsigned: kind 2 is the (i8, u8) row.
    Value *KindV = ConstantInt::get(Type::getInt32Ty(Root->getContext()), 2);
    Value *Call = B.CreateCall(Fn, {G.ActWord, Spread, KindV});
    Sum = Sum != nullptr ? B.CreateAdd(Sum, Call) : Call;
  }
  if (Sum == nullptr)
    return false;
  Root->replaceAllUsesWith(Sum);
  Erase.push_back(Root);
  return true;
}

// The four-bit grouping below is off by default, and that is a correctness gate
// rather than a preference.
//
// v_dp4a carries an implicit scalar input: the ISA witness records that bits
// LO[23:16] -- outside every field the row names -- select a scalar register
// whose value is added to the four-element dot product, measured on the compute
// pipe as "expected + 0x000b0000", and that one further implicit term with the
// byte pattern 0xff survives at every lane count and is not that scalar.  The
// selector's own comment says LO[23:16] is left selecting s0, and on this
// carrier s0 holds the result-store descriptor base, so every folded group
// would come out as dot + s0 instead of the dot.  Measured: the gemv_i4d kernel
// built through this path returns cos 0.041 against the CPU arm
// (work/llm15b-ops.md 269, 270).  Nothing else in the tree has the nibble
// shape, so gating the fold keeps every existing kernel byte-identical; a
// kernel that wants it must be built with this flag and cannot be shipped until
// the implicit input is resolved.
static cl::opt<bool>
    AllowDp4a("lggpu-allow-dp4a", cl::Hidden,
              cl::desc("Fold four-bit dot products into v_dp4a (implicit "
                       "scalar input unresolved)"),
              cl::init(false));

struct LGGPUDot4 : public FunctionPass {
  static char ID;
  LGGPUDot4() : FunctionPass(ID) {}

  bool runOnFunction(Function &F) override {
    SmallVector<Instruction *, 8> Erase;
    bool Changed = false;
    if (::getenv("LGGPU_DOT4_TRACE"))
      errs() << "lggpu-dot4: enter " << F.getName() << " allow=" << AllowDp4a
             << "\n";
    for (Instruction &I : instructions(F)) {
      if (!I.getType()->isIntegerTy(32))
        continue;
      if (!isa<BinaryOperator>(I) || I.getOpcode() != Instruction::Add)
        continue;

      SmallVector<Value *, 8> Terms;
      flattenAdds(&I, Terms);
      // Five terms is "one accumulator plus four products"; four is the same
      // group without an accumulator, which is how a kernel that splits a block
      // into eight independent halves writes them -- `int h = p0 + p1 + p2 +
      // p3` has no `+ 0` for instcombine to fold and nothing for the caller's
      // sum to reassociate it with, so the group survives as its own tree.  The
      // nibble branch below accepts both; the byte branch keeps requiring five.
      // Four-bit weights first: inside one flattened add tree, any number of
      // products whose weight factor is a nibble of a word and whose activation
      // factor is a signed byte of another.  They are grouped by (word, half);
      // a group of four covering bytes 0..3 becomes one llvm.lggpu.dp4a.  The
      // tree shape is deliberately not part of the contract: instcombine folds
      // the byte spread away (that is why the q4 kernel compiled to zero dp4a)
      // and the reassociation pass merges the eight halves of a block into one
      // 33-term sum, so the grouping has to be recovered from the terms rather
      // than from the add structure (work/llm15b-ops.md 268).
      if (AllowDp4a && rewriteNibbleGroups(&I, Terms, Erase)) {
        Changed = true;
        continue;
      }
      if (Terms.size() != 5)
        continue;

      // One accumulator, four products that share the same two words and cover
      // bytes 0..3.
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
        } else if (Aw != WordA || Bw != WordB || As != SignedA ||
                   Bs != SignedB) {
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
      // All four signedness combinations have a selector row, so the kind
      // travels with the call rather than being forced to one pairing.
      const unsigned Kind = (SignedA ? 2u : 0u) | (SignedB ? 1u : 0u);

      IRBuilder<> B(&I);
      Module *M = F.getParent();
      FunctionCallee Fn =
          Intrinsic::getOrInsertDeclaration(M, Intrinsic::lggpu_dp4a);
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

} // namespace

namespace llvm {
FunctionPass *createLGGPUDot4Pass() { return new LGGPUDot4(); }
void initializeLGGPUDot4Pass(PassRegistry &Registry) { (void)Registry; }
} // namespace llvm
