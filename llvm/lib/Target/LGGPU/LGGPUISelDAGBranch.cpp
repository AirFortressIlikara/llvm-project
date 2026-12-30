//===-- LGGPUISelDAGBranch.cpp - Branch and comparison selection ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The control-flow rows: the explicit first-lane comparisons, the branches
// themselves (cb / czb and the mask-based form), select_cc, and the carry-add
// row that materialises one.  The condition-to-row tables they need are shared
// with the dispatch unit and declared in LGGPUISelDAGCommon.h; the tables that
// only this unit uses (the 16-bit forms, the condition inversions, the
// branch-condition matcher) are defined here, next to the rows that use them.
//
//===----------------------------------------------------------------------===//

#include "LGGPU.h"
#include "LGGPUISelDAGCommon.h"
#include "LGGPUISelDAGToDAG.h"
#include "llvm/CodeGen/SelectionDAG.h"
#include "llvm/CodeGen/TargetOpcodes.h"
#include "llvm/IR/IntrinsicsLGGPU.h"

using namespace llvm;

// The same ten conditions have a literal-second-source form.  The ISA model
// reads it as `dst = cmp(src, imm)` with the encoded immediate as the *second*
// operand (code/lg200/v_cmp_imm_lt_i32.h), which is the operand order an
// `icmp <cc> %a, C` arrives in, so no operand swap is needed.
//
// Only the rows the vendor actually emits are used: eq, lg, lt and gt, in a
// signed and an unsigned flavour.  Its `le`/`ge` immediate rows have no word in
// the 5,592,058-instruction corpus, and the vendor's own native llc answers
// `icmp sle %a, C` with `v_cmp_imm_gt_i32 C` (the complement, which its mask
// convention wants).  We keep this backend's mask convention -- the compare
// result *is* the branch condition -- so the equivalent attested row is used
// instead: `x <= C` becomes `x < C+1`, `x >= C` becomes `x > C-1`, and the
// same for the unsigned pair.  Those adjustments are exact for every literal
// where the successor/predecessor exists; where it does not (`sle INT_MAX`,
// `sge INT_MIN`, `ule UINT_MAX`, `uge 0`) the comparison is trivially true and
// LLVM folds it away before selection, and the caller falls back to the
// register form rather than failing.
static unsigned cmpImmOpcodeForCC(ISD::CondCode CC, uint32_t &Imm) {
  switch (CC) {
  case ISD::SETEQ:
    return LGGPU::V_CMP_IMM_EQ_I32;
  case ISD::SETNE:
    return LGGPU::V_CMP_IMM_LG_I32;
  case ISD::SETLT:
    return LGGPU::V_CMP_IMM_LT_I32;
  case ISD::SETGT:
    return LGGPU::V_CMP_IMM_GT_I32;
  case ISD::SETULT:
    return LGGPU::V_CMP_IMM_LT_U32;
  case ISD::SETUGT:
    return LGGPU::V_CMP_IMM_GT_U32;
  case ISD::SETLE:
    if (Imm == 0x7fffffffu)
      return 0;
    Imm += 1;
    return LGGPU::V_CMP_IMM_LT_I32;
  case ISD::SETGE:
    if (Imm == 0x80000000u)
      return 0;
    Imm -= 1;
    return LGGPU::V_CMP_IMM_GT_I32;
  case ISD::SETULE:
    if (Imm == 0xffffffffu)
      return 0;
    Imm += 1;
    return LGGPU::V_CMP_IMM_LT_U32;
  case ISD::SETUGE:
    if (Imm == 0u)
      return 0;
    Imm -= 1;
    return LGGPU::V_CMP_IMM_GT_U32;
  default:
    return 0;
  }
}
// The 16-bit integer compare rows.  There is no four-outcome lattice here: the
// signed rows sign-extend each operand from its low 16 bits and the unsigned
// rows mask to them (the public oracle's `oracle_cmp_*_i16/u16` state that),
// and the rest of the 32-bit register is ignored.  So the row follows the
// predicate's signedness directly, exactly like the i32 family.
static unsigned cmpOpcodeForI16CC(ISD::CondCode CC) {
  switch (CC) {
  case ISD::SETEQ:
    return LGGPU::V_CMP_EQ_I16;
  case ISD::SETNE:
    return LGGPU::V_CMP_LG_I16;
  case ISD::SETLT:
    return LGGPU::V_CMP_LT_I16;
  case ISD::SETLE:
    return LGGPU::V_CMP_LE_I16;
  case ISD::SETGT:
    return LGGPU::V_CMP_GT_I16;
  case ISD::SETGE:
    return LGGPU::V_CMP_GE_I16;
  case ISD::SETULT:
    return LGGPU::V_CMP_LT_U16;
  case ISD::SETULE:
    return LGGPU::V_CMP_LE_U16;
  case ISD::SETUGT:
    return LGGPU::V_CMP_GT_U16;
  case ISD::SETUGE:
    return LGGPU::V_CMP_GE_U16;
  default:
    return 0;
  }
}
// The literal-second-source form.  All six relations have a row here (the
// i32 family only has four attested ones and normalises `le`/`ge`), so the
// predicate goes through unchanged -- and the hardware reads only the
// immediate's low 16 bits, which the round's runs probe.
static unsigned cmpImmOpcodeForI16CC(ISD::CondCode CC, uint32_t &Imm) {
  // DAGCombine spells the half sign test x<0 as x<=-1. Recover LT zero,
  // whose literal makes the sign boundary explicit. Ignore unused high bits.
  if (CC == ISD::SETLE && (Imm & 0xffffu) == 0xffffu) {
    Imm = 0;
    return LGGPU::V_CMP_IMM_LT_I16;
  }
  // The complementary sign test x>-1 becomes x>=0. Restore GT -1 so
  // both strict sign predicates have direct immediate instruction paths.
  if (CC == ISD::SETGE && (Imm & 0xffffu) == 0u) {
    Imm = 0xffffu;
    return LGGPU::V_CMP_IMM_GT_I16;
  }
  switch (CC) {
  case ISD::SETEQ:
    return LGGPU::V_CMP_IMM_EQ_I16;
  case ISD::SETNE:
    return LGGPU::V_CMP_IMM_LG_I16;
  case ISD::SETLT:
    return LGGPU::V_CMP_IMM_LT_I16;
  case ISD::SETLE:
    return LGGPU::V_CMP_IMM_LE_I16;
  case ISD::SETGT:
    return LGGPU::V_CMP_IMM_GT_I16;
  case ISD::SETGE:
    return LGGPU::V_CMP_IMM_GE_I16;
  case ISD::SETULT:
    return LGGPU::V_CMP_IMM_LT_U16;
  case ISD::SETULE:
    return LGGPU::V_CMP_IMM_LE_U16;
  case ISD::SETUGT:
    return LGGPU::V_CMP_IMM_GT_U16;
  case ISD::SETUGE:
    return LGGPU::V_CMP_IMM_GE_U16;
  default:
    return 0;
  }
}
// The vendor branches with `czb` (95.7% of 98,922 conditional branches:
// 94,619 czb vs 4,303 cb), i.e. it branches when the mask is ZERO.  So the
// compare has to produce the *complement* of the condition the branch takes.
static ISD::CondCode invertCC(ISD::CondCode CC) {
  switch (CC) {
  case ISD::SETEQ:
    return ISD::SETNE;
  case ISD::SETNE:
    return ISD::SETEQ;
  case ISD::SETLT:
    return ISD::SETGE;
  case ISD::SETGE:
    return ISD::SETLT;
  case ISD::SETLE:
    return ISD::SETGT;
  case ISD::SETGT:
    return ISD::SETLE;
  case ISD::SETULT:
    return ISD::SETUGE;
  case ISD::SETUGE:
    return ISD::SETULT;
  case ISD::SETULE:
    return ISD::SETUGT;
  case ISD::SETUGT:
    return ISD::SETULE;
  default:
    return ISD::SETCC_INVALID;
  }
}
// DAGCombine turns ord(x, finite) into ord(x, x), and likewise for uno.
// A finite zero literal asks exactly the same NaN question as the self-test.
// Keep distinct two-register tests intact: either operand may then be NaN.
static SDValue selfNaNCheckRHS(SelectionDAG *DAG, SDValue LHS, SDValue RHS,
                               ISD::CondCode CC, const SDLoc &DL) {
  if (LHS == RHS && (CC == ISD::SETO || CC == ISD::SETUO))
    return DAG->getConstantFP(0.0, DL, LHS.getValueType());
  return RHS;
}
static unsigned fcmpF64OpcodeForCC(ISD::CondCode CC) {
  return fcmpRowsForCC(CC).F64;
}
static unsigned fcmpF16OpcodeForCC(ISD::CondCode CC) {
  return fcmpRowsForCC(CC).F16;
}
// Undo the negation the DAG puts on a branch condition.
//
// `SelectionDAGBuilder::visitSwitchCase` swaps the successors and negates the
// condition whenever the IR branch's true block is the fall-through block, and
// `DAGCombiner::visitXOR` folds that `xor(setcc, 1)` with
// `ISD::getSetCCInverse`, which for a floating-point operand is `CC ^ 15`
// (all four condition bits flipped; the `N` bit stays, so the negation of the
// NaN-free `lt` is the NaN-free `uge`).  The selector rebuilds the branch's own
// condition from what reaches it, so it applies exactly that operation, bit for
// bit, rather than naming each pair: the `& ~8` step is the one
// `getSetCCInverseImpl` performs when the result would set both the N and the
// U bit (unreachable for a valid input code, kept so the two stay identical).
static ISD::CondCode invertFPCondCode(ISD::CondCode CC) {
  unsigned Inv = unsigned(CC) ^ 15u;
  if (Inv > ISD::SETTRUE2)
    Inv &= ~8u;
  return ISD::CondCode(Inv);
}
// Recover (lhs, rhs, cc) from the boolean value feeding a branch.  DAGCombine
// turns `brcond(setcc)` into `brcond(select_cc a, b, true, false, cc)`, so both
// shapes have to be recognised; the select must really be a boolean
// materialisation (true / false constants), otherwise the condition is not a
// plain comparison and we leave it unselected (loud failure, no wrong code).
/// True when \p Chain already ends in a completion check, i.e. every memory
/// class is drained. A control transfer needs that drain; emitting a second
/// check right after one re-drains an empty pipe, and on this target a check
/// costs about 170 cycles, which is a third of a group-loop iteration.
static bool chainEndsInCompletionCheck(SDValue Chain) {
  return Chain->isMachineOpcode() && Chain->getMachineOpcode() == LGGPU::CHECK;
}
static bool matchBranchCond(SDValue Cond, SDValue &LHS, SDValue &RHS,
                            ISD::CondCode &CC) {
  if (Cond.getOpcode() == ISD::SELECT_CC) {
    auto *TrueC = dyn_cast<ConstantSDNode>(Cond.getOperand(2));
    auto *FalseC = dyn_cast<ConstantSDNode>(Cond.getOperand(3));
    if (!TrueC || !FalseC || !FalseC->isZero())
      return false;
    LHS = Cond.getOperand(0);
    RHS = Cond.getOperand(1);
    CC = cast<CondCodeSDNode>(Cond.getOperand(4))->get();
    return true;
  }
  if (Cond.getOpcode() == ISD::SETCC) {
    LHS = Cond.getOperand(0);
    RHS = Cond.getOperand(1);
    CC = cast<CondCodeSDNode>(Cond.getOperand(2))->get();
    return true;
  }
  return false;
}
bool LGGPUDAGToDAGISel::selectScalarCompare(SDNode *N, SDValue LHS, SDValue RHS,
                                            ISD::CondCode CC,
                                            uint32_t TrueValue) {
  // A constant word's bit test can retain AND(word,1<<index), unlike the
  // variable-word truncation form. Recognize exactly one shifted bit.
  auto *ZeroTest = dyn_cast<ConstantSDNode>(RHS);
  if (TrueValue == 1 && (CC == ISD::SETEQ || CC == ISD::SETNE) && ZeroTest &&
      ZeroTest->isZero() && LHS.getOpcode() == ISD::AND) {
    for (unsigned I = 0; I != 2; ++I) {
      SDValue Shift = LHS.getOperand(I), Word = LHS.getOperand(1 - I);
      if (Shift.getOpcode() != ISD::SHL)
        continue;
      auto *One = dyn_cast<ConstantSDNode>(Shift.getOperand(0));
      if (One && One->getZExtValue() == 1 &&
          selectScalarBitCompare(N, Word, Shift.getOperand(1),
                                 CC == ISD::SETEQ))
        return true;
    }
    // Note: DAGCombine turns `(w & (1 << i)) == 0` into
    // `zext(xor(trunc(srl w, i) to i1, 1))`; LGGPUISelDAGConvert matches that
    // form directly to reach s_bitcmp0_b32 / s_bitcmp1_b32.
  }
  auto *Literal = dyn_cast<ConstantSDNode>(RHS);
  if (N->getValueType(0) != MVT::i32 || LHS.getValueType() != MVT::i32 ||
      RHS.getValueType() != MVT::i32 || !isFirstLaneValue(LHS) ||
      (!Literal && !isFirstLaneValue(RHS)))
    return false;
  unsigned Opcode = 0;
  // A zero-extended boolean uses the unsigned equality rows. Equality itself
  // compares the same bit patterns in either row; signed relations keep CC.
  const bool Boolean = TrueValue == 1;
  switch (CC) {
  case ISD::SETEQ:
    Opcode = Boolean ? LGGPU::SCALAR_CMP_EQ_U32 : LGGPU::SCALAR_CMP_EQ_I32;
    break;
  case ISD::SETNE:
    Opcode = Boolean ? LGGPU::SCALAR_CMP_NE_U32 : LGGPU::SCALAR_CMP_NE_I32;
    break;
  case ISD::SETLT:
    Opcode = LGGPU::SCALAR_CMP_LT_I32;
    break;
  case ISD::SETLE:
    Opcode = LGGPU::SCALAR_CMP_LE_I32;
    break;
  case ISD::SETGT:
    Opcode = LGGPU::SCALAR_CMP_GT_I32;
    break;
  case ISD::SETGE:
    Opcode = LGGPU::SCALAR_CMP_GE_I32;
    break;
  case ISD::SETULT:
    Opcode = LGGPU::SCALAR_CMP_LT_U32;
    break;
  case ISD::SETULE:
    Opcode = LGGPU::SCALAR_CMP_LE_U32;
    break;
  case ISD::SETUGT:
    Opcode = LGGPU::SCALAR_CMP_GT_U32;
    break;
  case ISD::SETUGE:
    Opcode = LGGPU::SCALAR_CMP_GE_U32;
    break;
  default:
    return false;
  }
  SDLoc DL(N);
  if (Literal) {
    // Immediate compare has no explicit RD field: it directly defines SCC.
    // DAGCombine may spell x<=C as x<C+1 (and x>=C as x>C-1).
    // Mask results use inclusive rows, with threshold adjustment inside
    // the signed/unsigned domain. Verified strict booleans keep their row
    // and threshold directly. Adjustment endpoints keep the generic path.
    uint32_t Threshold = uint32_t(Literal->getZExtValue());
    switch (CC) {
    case ISD::SETEQ:
      Opcode = Boolean ? LGGPU::S_CMP_IMM_EQ_U32 : LGGPU::S_CMP_IMM_EQ_I32;
      break;
    case ISD::SETNE:
      Opcode = Boolean ? LGGPU::S_CMP_IMM_NE_U32 : LGGPU::S_CMP_IMM_NE_I32;
      break;
    case ISD::SETLT:
      // A 1/0 result can consume the strict predicate directly. Keep its
      // threshold, while the existing mask path retains its inclusive row.
      if (Boolean) {
        Opcode = LGGPU::S_CMP_IMM_LT_I32;
        break;
      }
      if (Threshold == 0x80000000u)
        return false;
      --Threshold;
      Opcode = LGGPU::S_CMP_IMM_LE_I32;
      break;
    case ISD::SETGT:
      if (Boolean) {
        Opcode = LGGPU::S_CMP_IMM_GT_I32;
        break;
      }
      if (Threshold == 0x7fffffffu)
        return false;
      ++Threshold;
      Opcode = LGGPU::S_CMP_IMM_GE_I32;
      break;
    case ISD::SETULT:
      if (Boolean) {
        Opcode = LGGPU::S_CMP_IMM_LT_U32;
        break;
      }
      if (Threshold == 0)
        return false;
      --Threshold;
      Opcode = LGGPU::S_CMP_IMM_LE_U32;
      break;
    case ISD::SETUGT:
      if (Boolean) {
        Opcode = LGGPU::S_CMP_IMM_GT_U32;
        break;
      }
      if (Threshold == 0xffffffffu)
        return false;
      ++Threshold;
      Opcode = LGGPU::S_CMP_IMM_GE_U32;
      break;
    case ISD::SETLE:
      Opcode = LGGPU::S_CMP_IMM_LE_I32;
      break;
    case ISD::SETGE:
      Opcode = LGGPU::S_CMP_IMM_GE_I32;
      break;
    case ISD::SETULE:
      Opcode = LGGPU::S_CMP_IMM_LE_U32;
      break;
    case ISD::SETUGE:
      Opcode = LGGPU::S_CMP_IMM_GE_U32;
      break;
    default:
      return false;
    }
    RHS = CurDAG->getTargetConstant(Threshold, DL, MVT::i32);
  }
  SDValue One(CurDAG->getMachineNode(
                  LGGPU::S_MOV_IMM_B32, DL, MVT::i32,
                  CurDAG->getTargetConstant(TrueValue, DL, MVT::i32)),
              0);
  SDValue Ops[] = {LHS, RHS};
  SDValue Condition(CurDAG->getMachineNode(Opcode, DL, MVT::Glue, Ops), 0);
  // Scalar moves also change SCC. Glue forces the constant before compare
  // and keeps compare/select adjacent, so no intervening SCC write is legal.
  SDValue SelectOps[] = {One, CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
                         CurDAG->getRegister(LGGPU::SCC, MVT::i32), Condition};
  ReplaceNode(
      N, CurDAG->getMachineNode(LGGPU::S_SELECT_B32, DL, MVT::i32, SelectOps));
  return true;
}
bool LGGPUDAGToDAGISel::selectScalarBitCompare(SDNode *N, SDValue Word,
                                               SDValue Index, bool Clear) {
  auto *Literal = dyn_cast<ConstantSDNode>(Word);
  if (N->getValueType(0) != MVT::i32 || Word.getValueType() != MVT::i32 ||
      Index.getValueType() != MVT::i32 ||
      (!Literal && !isFirstLaneValue(Word)) || !isFirstLaneValue(Index))
    return false;
  SDLoc DL(N);
  SDValue One(
      CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL, MVT::i32,
                             CurDAG->getTargetConstant(1, DL, MVT::i32)),
      0);
  unsigned Opcode =
      Clear ? LGGPU::SCALAR_BITCMP0_B32 : LGGPU::SCALAR_BITCMP1_B32;
  SDValue Ops[] = {Word, Index};
  if (Literal) {
    // Reverse immediate forms take index first and the constant word second.
    // Their RD8 is still scalar-only, with SCC as a separate side effect.
    Opcode = Clear ? LGGPU::SCALAR_BITCMPREV0_IMM_B32
                   : LGGPU::SCALAR_BITCMPREV1_IMM_B32;
    Ops[0] = Index;
    Ops[1] = CurDAG->getTargetConstant(uint32_t(Literal->getZExtValue()), DL,
                                       MVT::i32);
  }
  // RD8 must name a normal scalar register. Its value is unused; SCC is
  // the condition we materialize. Keep that wire destination as a real def.
  SDValue Condition(
      CurDAG->getMachineNode(Opcode, DL, CurDAG->getVTList(MVT::i32, MVT::Glue),
                             Ops),
      1);
  // As with ordinary compares, stage true before the SCC-defining operation.
  // Glue forbids another SCC writer between bit test and result selection.
  SDValue SelectOps[] = {One, CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
                         CurDAG->getRegister(LGGPU::SCC, MVT::i32), Condition};
  ReplaceNode(
      N, CurDAG->getMachineNode(LGGPU::S_SELECT_B32, DL, MVT::i32, SelectOps));
  return true;
}
bool LGGPUDAGToDAGISel::selectBranch(SDNode *N) {
  switch (N->getOpcode()) {
  case ISD::BRCOND: {
    // This path makes a whole-wave mask-empty decision. It does not rewrite
    // the execution mask on each edge or maintain a reconvergence stack;
    // do not interpret it as general divergent SIMT control-flow lowering.
    // Lower one BRCOND in the current basic block.  LLVM's SelectionDAG does
    // not carry a plain `br i1` comparison into the next block, so a shared
    // IR condition is deliberately compared again there.  This keeps each
    // block self-contained: no machine pass has to reason about dominance,
    // register copies, or the lifetime of a predicate across an edge.
    //
    // The instruction sequence for this ONE block is:
    //   v_cmp_<cc> p0, s0, lhs, rhs  ; PJ2 = lane gate, RD8 = per-lane mask
    //   s_and_b32 (scc) p1, p0, s0   ; intersect the mask with the exec gates
    //   check k vm vs sm
    //   czb p1, <dest>               ; branch when no active lane holds
    // PJ2 (p0) is an INPUT to the compare; RD8 (s0) is its OUTPUT.  The old
    // implementation treated PJ2 as a second output and accidentally read an
    // undefined predicate.  The subsequent `s_and_b32` keeps only bits for
    // active lanes.  `czb` jumps if that intersection is empty.
    //
    // Example with one active lane (p0=1): if the inverted comparison marks
    // lane 0, p1=1 and czb falls through; otherwise p1=0 and czb jumps.
    // The condition code is inverted below because LLVM's BRCOND means
    // "jump if Cond is true" while czb means "jump if this mask is empty".
    // This models only wave-uniform branch decisions; arbitrary lane-varying
    // control flow needs a separate design.  An unrecognized condition is left
    // unselected so compilation fails instead of silently choosing a branch.
    SDValue Chain = N->getOperand(0);
    SDValue Cond = N->getOperand(1);
    SDValue Dest = N->getOperand(2);
    SDValue LHS, RHS;
    ISD::CondCode CC;
    if (!matchBranchCond(Cond, LHS, RHS, CC)) {
      // A branch whose condition arrives as a value instead of a fresh
      // comparison: `brcond (CopyFromReg i1 %n)`.  That is what a block-split
      // loop looks like -- the compare ends up owning a register in a different
      // block, so SelectionDAG cannot fold it back into this BRCOND.  Measured
      // 2026-11-07: a per-lane 8x8 tile (64 accumulators) splits the k loop
      // this way and failed with `Cannot select: ch = brcond t327, t319` where
      // t319 was `CopyFromReg t0, Register:i1 %27`, while the same kernel with
      // a 4x8 tile (32 accumulators) kept the compare in the block and
      // compiled.
      //
      // The value is 0/1 by construction (an i1 producer), and a branch is
      // "jump when true", so branching on non-zero is exactly CB.  This is the
      // same wave-uniform decision the comparison path makes; it does not add
      // divergent control flow.  A value of any other type is still left
      // unselected so an unknown shape fails loudly.
      // Only the block-split shape is accepted: a value that arrives through a
      // CopyFromReg.  Anything else (a load i1, an i1 argument) keeps failing
      // loudly -- test/Phase2/unsupported/br_cc_load.ll pins that requirement,
      // and a masked/partial value there would make "branch on non-zero" wrong.
      const MVT VT = Cond.getSimpleValueType();
      if ((VT != MVT::i1 && VT != MVT::i32) ||
          Cond.getOpcode() != ISD::CopyFromReg)
        return false;
      SDLoc DL(N);
      SDValue BranchChain = Chain;
      if (!chainEndsInCompletionCheck(Chain)) {
        SDValue ChkOps[] = {
            CurDAG->getTargetConstant(completionMask(), DL, MVT::i32), Chain};
        BranchChain = SDValue(
            CurDAG->getMachineNode(LGGPU::CHECK, DL, MVT::Other, ChkOps), 0);
      }
      SDValue Ops[] = {Cond, Dest, BranchChain};
      ReplaceNode(N, CurDAG->getMachineNode(LGGPU::CB, DL, MVT::Other, Ops));
      return true;
    }
    // An explicit first-lane word is already uniform. Testing it against
    // zero needs no vector compare or lane-mask intersection: CB/CZB read
    // the whole scalar word directly. CC here describes the actual jump,
    // so use it without the inversion needed by the mask-based path below.
    auto *Zero = dyn_cast<ConstantSDNode>(RHS);
    if (LHS.getValueType() == MVT::i32 && isFirstLaneValue(LHS) && Zero &&
        Zero->isZero() && (CC == ISD::SETEQ || CC == ISD::SETNE)) {
      SDLoc DL(N);
      SDValue BranchChain = Chain;
      if (!chainEndsInCompletionCheck(Chain)) {
        SDValue CheckOps[] = {
            CurDAG->getTargetConstant(completionMask(), DL, MVT::i32), Chain};
        BranchChain = SDValue(
            CurDAG->getMachineNode(LGGPU::CHECK, DL, MVT::Other, CheckOps), 0);
      }
      SDValue Ops[] = {LHS, Dest, BranchChain};
      ReplaceNode(
          N, CurDAG->getMachineNode(CC == ISD::SETNE ? LGGPU::CB : LGGPU::CZB,
                                    DL, MVT::Other, Ops));
      return true;
    }
    // `matchBranchCond` accepts a direct comparison.  We do not
    // manufacture a predicate for load/phi/i1 shapes that this backend cannot
    // represent yet; the unsupported-shape gate checks that those fail loudly.
    // i32 uses the integer compare rows; f32 uses the floating-point rows
    // (every predicate of the family, ordered and unordered alike -- see
    // fcmpRowsForCC above).  The negation is undone because this node's
    // condition is the *negation* of the branch's own condition; the mask then
    // carries the branch's condition and `czb` branches on an empty one.
    const bool IsFP = LHS.getValueType() == MVT::f32;
    const bool IsI64 = LHS.getValueType() == MVT::i64;
    if (!IsFP && !IsI64 && LHS.getValueType() != MVT::i32)
      return false;
    if (IsFP && RHS.getValueType() != MVT::f32)
      return false;
    if (IsI64 && RHS.getValueType() != MVT::i64)
      return false;
    ISD::CondCode InvCC = IsFP ? invertFPCondCode(CC) : invertCC(CC);
    if (InvCC == ISD::SETCC_INVALID)
      return false;
    unsigned CmpOpc =
        IsFP ? fcmpOpcodeForCC(InvCC)
             : (IsI64 ? cmpOpcodeForI64CC(InvCC) : cmpOpcodeForCC(InvCC));
    if (!CmpOpc)
      return false;
    SDLoc DL(N);
    // The compare's PJ2 operand is the lane gate, not a result: measured on
    // the 2K3000, presetting that predicate leaves it unchanged across the
    // instruction.  So the gate is the exec mask the entry block is handed
    // (P0), and the compare has exactly one result, the per-lane mask in RD8.
    // Handing it a fresh predicate instead reads a register nothing defines.
    SDValue Gate = CurDAG->getRegister(LGGPU::P0, MVT::i32);
    SDVTList CmpVTs = CurDAG->getVTList(MVT::i32);
    SDValue Mask;
    bool UsedImmediate = false;
    // A 64-bit literal has no immediate row here; it is materialised into a
    // pair by the generic constant path and compared as a register.
    auto *IntImm = (IsFP || IsI64) ? nullptr : dyn_cast<ConstantSDNode>(RHS);
    if (IsFP)
      RHS = selfNaNCheckRHS(CurDAG, LHS, RHS, InvCC, DL);
    auto *FpImm = IsFP ? dyn_cast<ConstantFPSDNode>(RHS) : nullptr;
    if (IntImm) {
      // A literal right-hand side takes the immediate row instead of
      // materialising the constant into a VGPR and comparing two registers.
      // That is the vendor's own shape for constant thresholds, and it is
      // the single biggest immediate family in the corpus.  LLVM
      // canonicalises an integer compare's constant onto the right-hand
      // side (flipping the predicate when it has to), so the register source
      // stays LHS and the literal keeps the ISA model's second-operand role.
      uint32_t ImmBits = uint32_t(IntImm->getZExtValue());
      if (unsigned ImmOpc = cmpImmOpcodeForCC(InvCC, ImmBits)) {
        SDValue ImmOp = CurDAG->getTargetConstant(ImmBits, DL, MVT::i32);
        SDValue CmpOps[] = {Gate, LHS, ImmOp};
        Mask = SDValue(CurDAG->getMachineNode(ImmOpc, DL, CmpVTs, CmpOps), 0);
        UsedImmediate = true;
      }
    } else if (FpImm) {
      // The f32 threshold rides in IK32 as its bit pattern; the predicate to
      // row mapping is the register form's (see fcmpImmOpcodeForCC).
      APInt Bits = FpImm->getValueAPF().bitcastToAPInt();
      if (unsigned ImmOpc = fcmpImmOpcodeForCC(InvCC);
          ImmOpc && Bits.getBitWidth() == 32) {
        SDValue ImmOp = CurDAG->getTargetConstant(uint32_t(Bits.getZExtValue()),
                                                  DL, MVT::i32);
        SDValue CmpOps[] = {Gate, LHS, ImmOp};
        Mask = SDValue(CurDAG->getMachineNode(ImmOpc, DL, CmpVTs, CmpOps), 0);
        UsedImmediate = true;
      }
    }
    if (!UsedImmediate) {
      SDValue Mod2 = CurDAG->getTargetConstant(0, DL, MVT::i32);
      SDValue Clmp1 = CurDAG->getTargetConstant(0, DL, MVT::i32);
      // The 64-bit rows take even-based vector *pairs*; `gen_td` types those
      // fields VGPR64Op, so the i64 value must be handed over as the pair
      // itself (MCInstLower collapses it to the base for the encoding).  Do NOT
      // pass an extracted `sub0` here: the two halves of an i64 REG_SEQUENCE
      // can be folded into unrelated registers, so "the low half's register" is
      // not the pair the hardware would read.
      SDValue CmpOps[] = {Gate, LHS, RHS, Mod2, Clmp1};
      Mask = SDValue(CurDAG->getMachineNode(CmpOpc, DL, CmpVTs, CmpOps), 0);
    }
    // Intersect the per-lane compare result with the *same* exec mask, which is
    // the vendor's second step: `v_cmp.ne.i32 p0, s6, v0, v1` followed by
    // `s_and.b32 p1, p0, s6, scc`.  Measured over the whole corpus, 90,738 of
    // the 116,964 (v_cmp -> s_and_b32) adjacencies have the compare's operands
    // on both sides of the and, and at the 73,034 branch sites that follow an
    // s_and_b32 the intersect result is a predicate 100% of the time
    // (`s_and_b32 p1, p0, s4` -> `czb p1`).  gen_td constrains the destination
    // to PRED so we get that same shape (`s_and_b32 pN, ...`).  Keeping the
    // result as a predicate matters: a vector-to-predicate move is not a
    // substitute and produced an invalid instruction in an earlier attempt.
    SDValue AndOps[] = {Gate, Mask};
    SDNode *And =
        CurDAG->getMachineNode(LGGPU::S_AND_B32, DL, MVT::i32, AndOps);
    // Wait for all completion classes before transferring wave control.
    // The target does not model per-class outstanding operations here.
    // The chain operand orders CHECK before the branch even though the compare
    // mask itself is passed as a separate value operand.
    //
    // The chain orders the wait before CZB, not before the chain-free compare.
    // A scheduler may place CHECK on either side of that compare without
    // changing this dependency; require the branch to wait in both shapes.
    SDValue ChkMask = CurDAG->getTargetConstant(completionMask(), DL, MVT::i32);
    SDValue BranchChain = Chain;
    if (!chainEndsInCompletionCheck(Chain)) {
      SDValue ChkOps[] = {ChkMask, Chain};
      BranchChain = SDValue(
          CurDAG->getMachineNode(LGGPU::CHECK, DL, MVT::Other, ChkOps), 0);
    }
    // czb: branch to Dest when the (inverted) mask is zero.  Declared
    // operands first, chain LAST (see the load/store cases).
    SDValue BrOps[] = {SDValue(And, 0), Dest, BranchChain};
    SDNode *Br = CurDAG->getMachineNode(LGGPU::CZB, DL, MVT::Other, BrOps);
    ReplaceNode(N, Br);
    return true;
  }
  case ISD::BR_CC: {
    // Two shapes reach a BR_CC here:
    //
    //  * a 64-bit integer comparison.  BR_CC is legal for i64, so DAGCombine
    //    keeps `br_cc setuge:ch, a, b, F` instead of folding it into BRCOND
    //    (measured; the i32/f32 comparisons do fold).  The 64-bit rows take
    //    even-based vector *pairs*: the field names the base and the hardware
    //    reads the neighbouring register as the high half, exactly like the
    //    flat address operand.  gen_td types the field VGPR64Op, so the pair
    //    (not an extracted half) is what gets handed over.
    //
    //  * an i1 condition that is not a comparison: `br i1 <value>, T, F` with
    //    a non-comparison value keeps a BR_CC against a constant (seen:
    //    `br_cc setne:ch, t6, Constant:i1<-1>, F`).  The one i1 producer this
    //    backend models is `llvm.is.fpclass`, whose per-lane class mask drives
    //    the same idiom.  Anything else (a load i1, an i1 argument) stays
    //    unselected and fails by name -- that is what
    //    `unsupported/br_cc_load.ll` pins.
    //
    // Polarity: `czb` jumps to `Dest` when the intersected mask is empty, and
    // the DAG's condition is the *negation* of the branch's own condition (the
    // i32/f32 path inverts it back with `invertCC`), so the mask handed to the
    // compare must be that same negation.
    SDValue Chain = N->getOperand(0);
    ISD::CondCode CC = cast<CondCodeSDNode>(N->getOperand(1))->get();
    SDValue LHS = N->getOperand(2);
    SDValue RHS = N->getOperand(3);
    SDValue Dest = N->getOperand(4);
    SDLoc DL(N);
    SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
    SDValue Mod2 = CurDAG->getTargetConstant(0, DL, MVT::i32);
    SDValue Clmp1 = CurDAG->getTargetConstant(0, DL, MVT::i32);
    SDVTList CmpVTs = CurDAG->getVTList(MVT::i32);
    SDValue Mask;
    if (LHS.getValueType() == MVT::i64 && RHS.getValueType() == MVT::i64) {
      ISD::CondCode InvCC = invertCC(CC);
      unsigned CmpOpc = cmpOpcodeForI64CC(InvCC);
      if (!CmpOpc)
        return false;
      // Pairs, not halves: see the BRCOND comment above (gen_td types these
      // fields VGPR64Op, and an extracted sub0 need not sit next to its high
      // half).
      SDValue CmpOps[] = {Pred, LHS, RHS, Mod2, Clmp1};
      Mask = SDValue(CurDAG->getMachineNode(CmpOpc, DL, CmpVTs, CmpOps), 0);
    } else if (LHS.getValueType() == MVT::f64 &&
               RHS.getValueType() == MVT::f64) {
      // The f64 rows take the same even-based vector pairs as the i64 ones,
      // and f64 has no immediate compare row.  The DAG condition is negated
      // the same way it is for f32 (getSetCCInverse flips all four condition
      // bits for a floating-point type), so the same bitwise undo applies --
      // `invertCC` here would be wrong: it flips only L/G/E and would answer
      // `SETUGT` where the f64 predicate is `SETOGE`.
      ISD::CondCode InvCC = invertFPCondCode(CC);
      unsigned CmpOpc = fcmpF64OpcodeForCC(InvCC);
      if (!CmpOpc)
        return false;
      SDValue CmpOps[] = {Pred, LHS, RHS, Mod2, Clmp1};
      Mask = SDValue(CurDAG->getMachineNode(CmpOpc, DL, CmpVTs, CmpOps), 0);
    } else if (LHS.getValueType() == MVT::f16 &&
               RHS.getValueType() == MVT::f16) {
      // The half rows read a single 32-bit register each and take the value
      // from its low 16 bits. A half literal likewise carries its IEEE bits
      // in IK32's low half; its immediate row shares the predicate mapping.
      ISD::CondCode InvCC = invertFPCondCode(CC);
      RHS = selfNaNCheckRHS(CurDAG, LHS, RHS, InvCC, DL);
      auto *Literal = dyn_cast<ConstantFPSDNode>(RHS);
      unsigned CmpOpc =
          Literal ? fcmpRowsForCC(InvCC).F16Imm : fcmpF16OpcodeForCC(InvCC);
      if (!CmpOpc)
        return false;
      if (Literal) {
        APInt Bits = Literal->getValueAPF().bitcastToAPInt();
        SDValue Imm =
            CurDAG->getTargetConstant(Bits.getZExtValue(), DL, MVT::i32);
        SDValue Ops[] = {Pred, LHS, Imm};
        Mask = SDValue(CurDAG->getMachineNode(CmpOpc, DL, CmpVTs, Ops), 0);
      } else {
        SDValue Ops[] = {Pred, LHS, RHS, Mod2, Clmp1};
        Mask = SDValue(CurDAG->getMachineNode(CmpOpc, DL, CmpVTs, Ops), 0);
      }
    } else if (LHS.getValueType() == MVT::i16 &&
               RHS.getValueType() == MVT::i16) {
      // 16-bit integer compares: the value sits in the low half of a 32-bit
      // register, and every relation has a literal-second-source row, so a
      // constant right-hand side takes the immediate row instead of being
      // materialised into a register first.
      ISD::CondCode InvCC = invertCC(CC);
      auto *Imm = dyn_cast<ConstantSDNode>(RHS);
      uint32_t ImmBits = Imm ? uint32_t(Imm->getZExtValue()) : 0;
      unsigned CmpOpc = Imm ? cmpImmOpcodeForI16CC(InvCC, ImmBits) : 0;
      if (CmpOpc) {
        SDValue ImmOp = CurDAG->getTargetConstant(ImmBits, DL, MVT::i32);
        SDValue CmpOps[] = {Pred, LHS, ImmOp};
        Mask = SDValue(CurDAG->getMachineNode(CmpOpc, DL, CmpVTs, CmpOps), 0);
      } else {
        CmpOpc = cmpOpcodeForI16CC(InvCC);
        if (!CmpOpc)
          return false;
        SDValue CmpOps[] = {Pred, LHS, RHS, Mod2, Clmp1};
        Mask = SDValue(CurDAG->getMachineNode(CmpOpc, DL, CmpVTs, CmpOps), 0);
      }
    } else if ((CC == ISD::SETEQ || CC == ISD::SETNE) &&
               LHS.getValueType() == MVT::i1 && RHS.getValueType() == MVT::i1 &&
               (LHS.getOpcode() == ISD::TRUNCATE ||
                RHS.getOpcode() == ISD::TRUNCATE)) {
      // `br i1 (trunc iN W to i1)`: the condition is bit 0 of W.  BR_CC is
      // legal for i1, so DAGCombine keeps that branch as a compare against 0
      // (or against -1, which is i1 true) instead of folding it back into a
      // BRCOND -- and the i1 form has no compare row of its own.  An ordinary
      // `if (i & 1)` reached selection as
      // `br_cc seteq t17, Constant:i1<0>` and aborted the compiler.  Only the
      // truncate shape is admitted; a load or an i1 argument still fails by
      // name, which test/Phase2/unsupported/br_cc_load.ll pins.
      SDValue Value = LHS;
      auto *Constant = dyn_cast<ConstantSDNode>(RHS);
      if (!Constant) {
        Value = RHS;
        Constant = dyn_cast<ConstantSDNode>(LHS);
      }
      if (!Constant || Value.getOpcode() != ISD::TRUNCATE)
        return false;
      SDValue ValueMask = booleanMask(Value, DL);
      if (!ValueMask)
        return false;
      // mask = NOT(DAG condition): czb branches when the mask is empty, so the
      // mask must mark the lanes where the branch's own condition is false.
      // On the one-bit domain, NOT(Value CC Constant) is the value itself
      // exactly when (CC == SETEQ) == (Constant is zero).
      const bool MaskIsValue = (CC == ISD::SETEQ) == Constant->isZero();
      if (MaskIsValue) {
        Mask = ValueMask;
      } else {
        SDValue Ones = CurDAG->getTargetConstant(0xffffffffu, DL, MVT::i32);
        SDValue XorOps[] = {Pred, ValueMask, Ones};
        Mask = SDValue(
            CurDAG->getMachineNode(LGGPU::V_XOR_IMM_B32, DL, MVT::i32, XorOps),
            0);
      }
    } else if (CC == ISD::SETEQ || CC == ISD::SETNE) {
      SDValue Value = LHS;
      auto *Constant = dyn_cast<ConstantSDNode>(RHS);
      if (!Constant) {
        // Try the other order: one side is the i1 value, the other a constant.
        Value = RHS;
        Constant = dyn_cast<ConstantSDNode>(LHS);
      }
      if (!Constant || Value.getOpcode() != ISD::IS_FPCLASS)
        return false;
      if (Value.getValueType() != MVT::i1)
        return false;
      // (Value CC Constant) == Value  iff  (CC == SETEQ) == (Constant is true).
      const bool CondIsValue = (CC == ISD::SETEQ) == !Constant->isZero();
      SDValue ClassValue = Value.getOperand(0);
      auto *MaskConst = dyn_cast<ConstantSDNode>(Value.getOperand(1));
      const bool IsHalf = ClassValue.getValueType() == MVT::f16;
      const bool IsDouble = ClassValue.getValueType() == MVT::f64;
      if (!MaskConst ||
          (!IsHalf && !IsDouble && ClassValue.getValueType() != MVT::f32))
        return false;
      uint32_t MaskBits = uint32_t(MaskConst->getZExtValue());
      // mask = NOT(DAG condition): the class test's own mask, or its
      // complement.
      if (CondIsValue)
        MaskBits = ~MaskBits;
      // The class mask lives in the row's general-source field, which takes a
      // register or an inline constant; only registers are modelled in codegen
      // here, so the mask is materialised into a scalar (the vendor does the
      // same for masks outside the inline range, e.g. 0x1f8 / 0x204 / 0x100).
      // The immediate is the mask itself, not an encoded slot: S_MOV_IMM_B32
      // carries a plain 32-bit literal.
      SDValue MaskImm = CurDAG->getTargetConstant(MaskBits, DL, MVT::i32);
      SDValue MovOps[] = {MaskImm};
      SDValue MaskReg =
          SDValue(CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL,
                                         CurDAG->getVTList(MVT::i32), MovOps),
                  0);
      // v_cmpclass: PJ2 = lane gate, GJ11 = the native-width value, GK11 = the
      // class mask, RD8 = the per-lane result mask.
      SDValue CmpOps[] = {Pred, ClassValue, MaskReg, Mod2, Clmp1};
      Mask = SDValue(CurDAG->getMachineNode(IsHalf     ? LGGPU::V_CMPCLASS_F16
                                            : IsDouble ? LGGPU::V_CMPCLASS_F64
                                                       : LGGPU::V_CMPCLASS_F32,
                                            DL, CmpVTs, CmpOps),
                     0);
    } else {
      return false;
    }
    // Intersect the per-lane mask with the exec gate, fence, and branch when
    // the intersection is empty (`czb`), which is Dest's condition here.
    SDValue AndOps[] = {Pred, Mask};
    SDNode *And =
        CurDAG->getMachineNode(LGGPU::S_AND_B32, DL, MVT::i32, AndOps);
    SDValue ChkMask = CurDAG->getTargetConstant(completionMask(), DL, MVT::i32);
    SDValue BranchChain = Chain;
    if (!chainEndsInCompletionCheck(Chain)) {
      SDValue ChkOps[] = {ChkMask, Chain};
      BranchChain = SDValue(
          CurDAG->getMachineNode(LGGPU::CHECK, DL, MVT::Other, ChkOps), 0);
    }
    SDValue BrOps[] = {SDValue(And, 0), Dest, BranchChain};
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::CZB, DL, MVT::Other, BrOps));
    return true;
  }
  case ISD::BR: {
    // Unconditional branch `b <label>`.
    // The target is an ISD::BasicBlock value: InstrEmitter turns it into an
    // MO_MachineBasicBlock, LGGPUMCInstLower makes that an MCSymbolRefExpr,
    // and the code emitter records an MCFixup that
    // LGGPUMCTargetDesc::applyFixup resolves into the instruction-unit
    // PC-relative field. Conditional branches use the mask-intersection
    // paths above rather than this unconditional opcode.
    SDLoc DL(N);
    SDValue Chain = N->getOperand(0);
    SDValue Target = N->getOperand(1);
    // Declared operands first, chain LAST (countOperands strips a trailing
    // MVT::Other; same convention as the load/store cases above).
    SDValue Ops[] = {Target, Chain};
    SDNode *Res = CurDAG->getMachineNode(LGGPU::B, DL, MVT::Other, Ops);
    ReplaceNode(N, Res);
    return true;
  }
  default:
    return false;
  }
}
bool LGGPUDAGToDAGISel::selectSelectCC(SDNode *N) {
  // `select i1 (icmp ...), a, b` reaches selection as SELECT_CC: the i1
  // condition is not a legal type here, and the type legalizer turns the
  // SELECT into a compare plus a masked value select.  The comparison
  // machinery is the branch idiom's, with one decisive difference: `czb`
  // consumes the *intersected* mask and needs the *inverted* condition
  // (it jumps when the mask is empty), while `v_select_b32` consumes the
  // compare result per lane, so the direct condition is used and no
  // `s_and_b32` intersect is needed -- the select row's PJ2 gate already
  // limits the write to active lanes.  The vendor `llc` emits exactly
  // `v_cmp.<cc> p0, sN, lhs, rhs` followed by
  // `v_select.b32 p0, vd, sN, true, false`, with the compare's scalar mask
  // reused as the select's GA11 condition source.
  //
  // Direction of the select comes from the public ISA oracle
  // (`unofficial-loongarch-intrinsics-guide/code/lg200/ops/oracle.cpp`,
  // `oracle_select_b32`): GA11's low 16 bits `0xffff` select src0 (GJ11) and
  // `0` selects src1 (GK11), so the true value goes in GJ11 and the false
  // value in GK11 -- the same order the vendor's text prints.  The KCD
  // readback pins that direction for both condition outcomes.
  SDValue LHS = N->getOperand(0);
  SDValue RHS = N->getOperand(1);
  SDValue TrueV = N->getOperand(2);
  SDValue FalseV = N->getOperand(3);
  ISD::CondCode CC = cast<CondCodeSDNode>(N->getOperand(4))->get();
  EVT VT = N->getValueType(0);
  // v4i32 quad select: not lowered.  A guard that picks between two quads
  // would come from an if-converted guarded region (the ticket wrapper's
  // done-flag store is enough).  Both packings that were tried -- REG_SEQUENCE
  // over the quad with sub0..sub3, and REG_SEQUENCE over VGPR64 halves followed
  // by the quad-level sublo64/subhi64 -- die in
  // InstrEmitter::ConstrainForSubReg with "No legal register class for VT
  // supports that SubIdx": the generated tables carry no sub-class-with-sub-
  // reg-index relation for these tuple classes, so a value assembled from
  // 32-bit words cannot be constrained into one.  Fixing that means changing
  // the register classes in LGGPURegisterInfo.td, which tools/gen_td.py
  // generates.
  //
  // The lowering itself is not kept here.  It used to follow this guard as
  // unreachable code -- about 130 lines after `return false`, which no compiler
  // and no reader can tell is dead, and which claimed in its comment that "two
  // shapes reach here".  The source-level fix is to not build a quad select:
  // the only producer was a guarded region, and the ticket form the record
  // kernel uses has no guard.  Until the register classes can build a quad, the
  // honest outcome is the old "Cannot select" diagnostic; a resurrection should
  // start from that analysis, not from a copy of the dead text.
  if (VT == MVT::v4i32)
    return false;
  // the comparison has its own half-word rows (cmpOpcodeForI16CC). The
  // SIMT branch lowering produces these for divergent i16 values.
  if (VT != MVT::i32 && VT != MVT::f32 && VT != MVT::i64 && VT != MVT::i16 &&
      VT != MVT::i1)
    return false;
  const bool IsFP = LHS.getValueType() == MVT::f32;
  const bool IsI16 = LHS.getValueType() == MVT::i16;
  const bool IsI64 = LHS.getValueType() == MVT::i64;
  const bool IsBool = LHS.getValueType() == MVT::i1;
  if (!IsFP && !IsI16 && !IsI64 && !IsBool && LHS.getValueType() != MVT::i32)
    return false;
  if (IsFP && RHS.getValueType() != MVT::f32)
    return false;
  if (TrueV.getValueType() != VT || FalseV.getValueType() != VT)
    return false;
  // A scalar comparison establishes SCC; select materializes 0xffff/0.
  // Recognize that exact result; the helper checks scalar input provenance.
  // This avoids manufacturing vector constants and a per-lane select.
  // Zero-extended first-lane booleans are handled in ZERO_EXTEND above.
  // Other mask representations and varying inputs keep the generic path.
  auto *TrueMask = dyn_cast<ConstantSDNode>(TrueV);
  auto *FalseMask = dyn_cast<ConstantSDNode>(FalseV);
  if (TrueMask && TrueMask->getZExtValue() == 0xffffu && FalseMask &&
      FalseMask->isZero()) {
    if (selectScalarCompare(N, LHS, RHS, CC, 0xffff))
      return true;
  }
  // Integer comparisons use the signed/unsigned rows of the predicate; f32
  // uses the floating-point rows, and here the DAG condition is *not*
  // negated (a select has no fall-through to swap), so the row is the
  // condition's own.  No inversion here: the mask *is* the select condition.
  unsigned CmpOpc = IsFP    ? fcmpOpcodeForCC(CC)
                    : IsI16 ? cmpOpcodeForI16CC(CC)
                    : IsI64 ? cmpOpcodeForI64CC(CC)
                            : cmpOpcodeForCC(CC);
  if (!CmpOpc && !IsBool)
    return false;
  SDLoc DL(N);
  SDValue Gate = CurDAG->getRegister(LGGPU::P0, MVT::i32);
  SDValue Mod2 = CurDAG->getTargetConstant(0, DL, MVT::i32);
  SDValue Clmp1 = CurDAG->getTargetConstant(0, DL, MVT::i32);
  // The compare's RD8 result (the per-lane mask) is a plain value here, not
  // an operand of a branch, so it is consumed directly by the select's GA11.
  SDVTList CmpVTs = CurDAG->getVTList(MVT::i32);
  SDValue Mask;
  if (IsBool) {
    auto *K = dyn_cast<ConstantSDNode>(RHS);
    if (!K || (CC != ISD::SETEQ && CC != ISD::SETNE))
      return false;
    Mask = booleanMask(LHS, DL);
    if (!Mask) {
      if (::getenv("LGGPU_SELECT_TRACE")) {
        errs() << "lggpu-select: no mask for LHS opcode "
               << LHS->getOperationName(CurDAG) << " vt " << LHS.getValueType();
        if (LHS->getNumOperands() > 0)
          errs() << " operand0 vt " << LHS.getOperand(0).getValueType()
                 << " op " << LHS.getOperand(0)->getOperationName(CurDAG);
        errs() << "\n";
      }
      return false;
    }
    if ((CC == ISD::SETEQ) == K->isZero()) {
      SDValue All(CurDAG->getMachineNode(
                      LGGPU::S_MOV_IMM_B32, DL, MVT::i32,
                      CurDAG->getTargetConstant(0xffffffffu, DL, MVT::i32)),
                  0);
      Mask = SDValue(
          CurDAG->getMachineNode(LGGPU::S_XOR_B32, DL, MVT::i32, {Mask, All}),
          0);
    }
  }
  auto *Literal = IsFP || IsI64 ? nullptr : dyn_cast<ConstantSDNode>(RHS);
  unsigned ImmOpc = 0;
  uint32_t ImmBits = Literal ? uint32_t(Literal->getZExtValue()) : 0;
  if (Literal && IsI16) {
    // DAGCombine turns unsigned x<C into x<=C-1 and x>C into x>=C+1.
    // Recover strict half comparisons for SELECT; branch selection keeps
    // its existing inclusive rows. Guard the endpoints before adjusting:
    // wrapping a threshold would change the condition on every half value.
    ImmBits &= 0xffffu;
    if (CC == ISD::SETULE && ImmBits != 0xffffu) {
      ++ImmBits;
      ImmOpc = LGGPU::V_CMP_IMM_LT_U16;
    } else if (CC == ISD::SETUGE && ImmBits != 0u) {
      --ImmBits;
      ImmOpc = LGGPU::V_CMP_IMM_GT_U16;
    } else {
      ImmOpc = cmpImmOpcodeForI16CC(CC, ImmBits);
    }
  } else if (Literal) {
    // SELECT consumes the condition directly, without branch inversion.
    // Recover inclusive rows when DAGCombine has
    // rewritten x<=C to x<C+1 (or x>=C to x>C-1). Guard endpoints.
    switch (CC) {
    case ISD::SETLT:
      if (ImmBits != 0x80000000u) {
        --ImmBits;
        ImmOpc = LGGPU::V_CMP_IMM_LE_I32;
      }
      break;
    case ISD::SETGT:
      if (ImmBits != 0x7fffffffu) {
        ++ImmBits;
        ImmOpc = LGGPU::V_CMP_IMM_GE_I32;
      }
      break;
    case ISD::SETULT:
      if (ImmBits != 0u) {
        --ImmBits;
        ImmOpc = LGGPU::V_CMP_IMM_LE_U32;
      }
      break;
    case ISD::SETUGT:
      if (ImmBits != 0xffffffffu) {
        ++ImmBits;
        ImmOpc = LGGPU::V_CMP_IMM_GE_U32;
      }
      break;
    case ISD::SETLE:
      ImmOpc = LGGPU::V_CMP_IMM_LE_I32;
      break;
    case ISD::SETGE:
      ImmOpc = LGGPU::V_CMP_IMM_GE_I32;
      break;
    case ISD::SETULE:
      ImmOpc = LGGPU::V_CMP_IMM_LE_U32;
      break;
    case ISD::SETUGE:
      ImmOpc = LGGPU::V_CMP_IMM_GE_U32;
      break;
    case ISD::SETEQ:
      ImmOpc = LGGPU::V_CMP_IMM_EQ_I32;
      break;
    case ISD::SETNE:
      ImmOpc = LGGPU::V_CMP_IMM_LG_I32;
      break;
    default:
      break;
    }
  } else if (IsFP && !IsBool &&
             (LHS.getValueType() == MVT::f32 ||
              LHS.getValueType() == MVT::f16)) {
    if (auto *FPLit = dyn_cast<ConstantFPSDNode>(RHS)) {
      const FcmpRows Rows = fcmpRowsForCC(CC);
      APInt Bits = FPLit->getValueAPF().bitcastToAPInt();
      if (LHS.getValueType() == MVT::f32 && Rows.F32Imm &&
          Bits.getBitWidth() == 32) {
        ImmOpc = Rows.F32Imm;
        ImmBits = uint32_t(Bits.getZExtValue());
      } else if (LHS.getValueType() == MVT::f16 && Rows.F16Imm &&
                 Bits.getBitWidth() == 16) {
        ImmOpc = Rows.F16Imm;
        ImmBits = uint32_t(Bits.getZExtValue()) & 0xffffu;
      }
    }
  }
  if (IsBool) {
    // booleanMask already supplies the lane mask used by both select words.
  } else if (ImmOpc) {
    SDValue Imm = CurDAG->getTargetConstant(ImmBits, DL, MVT::i32);
    SDValue Ops[] = {Gate, LHS, Imm};
    Mask = SDValue(CurDAG->getMachineNode(ImmOpc, DL, CmpVTs, Ops), 0);
  } else {
    SDValue Ops[] = {Gate, LHS, RHS, Mod2, Clmp1};
    Mask = SDValue(CurDAG->getMachineNode(CmpOpc, DL, CmpVTs, Ops), 0);
  }
  if (VT == MVT::i1) {
    // A predicate-valued select has no instruction of its own: the only
    // select row takes 32-bit register arms. Both arms and the result are
    // lane masks here (that is what an i1 value is in this backend), so run
    // the same row in the mask domain and move the word into PRED, exactly
    // like the generic i1 path does for any other predicate node. DAG
    // combine builds these while folding "and" of two predicates, which is
    // what CTS atomic_cmpxchg's retry loop reaches.
    SDValue T = booleanMask(TrueV, DL);
    SDValue F = booleanMask(FalseV, DL);
    if (!T || !F)
      return false;
    SDValue Sel =
        SDValue(CurDAG->getMachineNode(LGGPU::V_SELECT_B32, DL, MVT::i32,
                                       {Gate, T, F, Mask, Mod2, Clmp1}),
                0);
    ReplaceNode(
        N, CurDAG->getMachineNode(
               TargetOpcode::COPY_TO_REGCLASS, DL, MVT::i1, Sel,
               CurDAG->getTargetConstant(LGGPU::PREDRegClassID, DL, MVT::i32)));
    return true;
  }
  if (VT == MVT::i64) {
    // Pointer selects must keep both words from the same lane. Reuse one
    // comparison mask for the low and high halves; truncating the address
    // would silently redirect guarded SIMT memory accesses.
    auto SelectWord = [&](unsigned Sub) {
      SDValue T = CurDAG->getTargetExtractSubreg(Sub, DL, MVT::i32, TrueV);
      SDValue F = CurDAG->getTargetExtractSubreg(Sub, DL, MVT::i32, FalseV);
      return SDValue(CurDAG->getMachineNode(LGGPU::V_SELECT_B32, DL, MVT::i32,
                                            {Gate, T, F, Mask, Mod2, Clmp1}),
                     0);
    };
    SDValue Lo = SelectWord(sub0), Hi = SelectWord(sub1);
    SDValue Pair[] = {
        CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32), Lo,
        CurDAG->getTargetConstant(sub0, DL, MVT::i32), Hi,
        CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                          MVT::i64, Pair));
    return true;
  }
  SDValue SelOps[] = {Gate, TrueV, FalseV, Mask, Mod2, Clmp1};
  ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_SELECT_B32, DL, VT, SelOps));
  return true;
}
bool LGGPUDAGToDAGISel::selectScalarCarryAdd(SDNode *N) {
  // Combine a scalar value, one literal, and an explicit low carry bit.
  // DAGCombine can move the literal to either level of the two additions.
  // Match all three terms instead of depending on the original IR spelling.
  for (unsigned I = 0; I != 2; ++I) {
    SDValue Inner = N->getOperand(I);
    if (Inner.getOpcode() != ISD::ADD)
      continue;
    SDValue Terms[] = {Inner.getOperand(0), Inner.getOperand(1),
                       N->getOperand(1 - I)};
    SDValue Data, CarryWord;
    ConstantSDNode *Literal = nullptr;
    for (SDValue Term : Terms) {
      if (auto *C = dyn_cast<ConstantSDNode>(Term)) {
        Literal = C;
      } else if (isFirstLaneValue(Term)) {
        Data = Term;
      } else if (Term.getOpcode() == ISD::AND) {
        auto *Mask = dyn_cast<ConstantSDNode>(Term.getOperand(1));
        if (Mask && Mask->getZExtValue() == 1 &&
            isFirstLaneValue(Term.getOperand(0)))
          CarryWord = Term.getOperand(0);
      }
    }
    if (!Data || !CarryWord || !Literal)
      continue;
    SDLoc DL(N);
    // AND computes carry&1 and sets SCC to that bit. The immediate row
    // reads SCC; Glue protects it from intervening scalar clobbers.
    SDValue StageOps[] = {CarryWord,
                          CurDAG->getTargetConstant(1, DL, MVT::i32)};
    SDNode *Stage = CurDAG->getMachineNode(
        LGGPU::S_AND_IMM_B32, DL, CurDAG->getVTList(MVT::i32, MVT::Glue),
        StageOps);
    SDValue Ops[] = {
        Data, CurDAG->getTargetConstant(Literal->getZExtValue(), DL, MVT::i32),
        SDValue(Stage, 1)};
    ReplaceNode(
        N, CurDAG->getMachineNode(LGGPU::S_ADDC_IMM_U32, DL, MVT::i32, Ops));
    return true;
  }

  // LLVM spells wrapping a-b-1 as a+(~b). Preserve the minuend and the
  // original subtrahend, and stage the fixed verified borrow context.
  for (unsigned I = 0; I != 2; ++I) {
    SDValue A = N->getOperand(I), Complement = N->getOperand(1 - I);
    if (Complement.getOpcode() != ISD::XOR)
      continue;
    auto *All = dyn_cast<ConstantSDNode>(Complement.getOperand(1));
    SDValue B = Complement.getOperand(0);
    if (!All || !All->isAllOnes() || !isFirstLaneValue(A) ||
        !isFirstLaneValue(B))
      continue;
    SDLoc DL(N);
    SDNode *Borrow = CurDAG->getMachineNode(
        LGGPU::S_MOV_IMM_B32, DL, CurDAG->getVTList(MVT::i32, MVT::Glue),
        CurDAG->getTargetConstant(1, DL, MVT::i32));
    SDValue Ops[] = {A, B, SDValue(Borrow, 0), SDValue(Borrow, 1)};
    ReplaceNode(N,
                CurDAG->getMachineNode(LGGPU::S_SUBB_U32, DL, MVT::i32, Ops));
    return true;
  }

  // Wrapping (a+b)+1, with two explicit first-lane values. The constant
  // may be reassociated into either inner operand, so inspect both levels.
  for (unsigned I = 0; I != 2; ++I) {
    SDValue Inner = N->getOperand(I), Other = N->getOperand(1 - I);
    if (Inner.getOpcode() != ISD::ADD)
      continue;
    SDValue A, B;
    auto *OuterOne = dyn_cast<ConstantSDNode>(Other);
    if (OuterOne && OuterOne->getZExtValue() == 1) {
      A = Inner.getOperand(0);
      B = Inner.getOperand(1);
    } else {
      for (unsigned J = 0; J != 2; ++J) {
        auto *One = dyn_cast<ConstantSDNode>(Inner.getOperand(J));
        if (One && One->getZExtValue() == 1) {
          A = Inner.getOperand(1 - J);
          B = Other;
        }
      }
    }
    if (!A || !B || !isFirstLaneValue(A) || !isFirstLaneValue(B))
      continue;
    SDLoc DL(N);
    // RA8 is explicit in this encoding. Stage the verified value 1 and
    // keep its SCC=1 state adjacent too: this rule does not assume arbitrary
    // carry values or independence from implicit condition state.
    SDNode *Carry = CurDAG->getMachineNode(
        LGGPU::S_MOV_IMM_B32, DL, CurDAG->getVTList(MVT::i32, MVT::Glue),
        CurDAG->getTargetConstant(1, DL, MVT::i32));
    SDValue Ops[] = {A, B, SDValue(Carry, 0), SDValue(Carry, 1)};
    ReplaceNode(N,
                CurDAG->getMachineNode(LGGPU::S_ADDC_U32, DL, MVT::i32, Ops));
    return true;
  }
  return false;
}

// Moved out of Select(): the return sequence (CHECK then EXIT).  It is a branch
// in the only sense that matters here -- the function leaves from it.
bool LGGPUDAGToDAGISel::selectReturnGlue(SDNode *N) {
  // Vendor shape: a `check k|vm|vs|sm(15)` guard sits immediately before the
  // return.  The matching entry guard is emitted by the AsmPrinter
  // (emitFunctionBodyStart); both are byte-identical to the vendor's
  // 0x4032000f form.  This used to be a bare `Pat<(LGGPURetGlue), (EXIT)>`.
  SDLoc DL(N);
  SDValue Chain = N->getOperand(0);
  SDValue Mask = CurDAG->getTargetConstant(15, DL, MVT::i32);
  SDValue CheckOps[] = {Mask, Chain}; // declared operand then chain LAST
  SDNode *Check =
      CurDAG->getMachineNode(LGGPU::CHECK, DL, MVT::Other, CheckOps);
  // The return-value registers are passed to EXIT as operands so that the
  // copies placing them are live.  Without this they are eliminated: a
  // function like `define i32 @f(i32 %a, i32 %b) { ret i32 %b }` emitted no
  // copy from v1 to v0 and silently returned %a.
  SmallVector<SDValue, 4> ExitOps;
  for (unsigned i = 1, e = N->getNumOperands(); i != e; ++i)
    ExitOps.push_back(N->getOperand(i));
  ExitOps.push_back(SDValue(Check, 0)); // chain LAST
  SDNode *Exit = CurDAG->getMachineNode(LGGPU::EXIT, DL, MVT::Other, ExitOps);
  ReplaceNode(N, Exit);
  return true;
}
