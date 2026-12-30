//===-- LGGPUISelDAGConvert.cpp - Conversion and 64-bit row selection -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The rows that change a value's width or shape: extends and truncates, the
// unary and conversion family, and the 64-bit group (carry-chain add/subtract,
// the four-product multiply, the split bitwise and shift rows, and integer to
// f32).
//
// The helper tables these rows need travel with them: the opcode-to-row maps
// (binOpToOpcode, unaryOpToOpcode), the IEEE-mode predicate for the legacy
// float rows (permitsLegacyF32), the four immediate-shape recognisers,
// buildF64Pair and the packed-byte/packed-dot4 matchers.  They are defined here
// because no other unit names them; the ones a second unit needs stayed in the
// dispatch unit and are declared in LGGPUISelDAGCommon.h.
//
//===----------------------------------------------------------------------===//

#include "LGGPU.h"
#include "LGGPUISelDAGCommon.h"
#include "LGGPUISelDAGToDAG.h"
#include "llvm/CodeGen/SelectionDAG.h"
#include "llvm/Support/KnownBits.h"
#include "llvm/CodeGen/TargetOpcodes.h"
#include "llvm/IR/IntrinsicsLGGPU.h"

using namespace llvm;

// Legacy floating rows have non-IEEE zero/Inf behavior. Current KCD probes
// show input subnormal preservation, so never infer FTZ from the row name.
// Waive exceptional values/zero signs and require IEEE input/output mode.
bool permitsLegacyF32(SelectionDAG *DAG, const SDNode *N) {
  const SDNodeFlags F = N->getFlags();
  return DAG->getDenormalMode(MVT::f32) == DenormalMode::getIEEE() &&
         F.hasNoNaNs() && F.hasNoInfs() && F.hasNoSignedZeros();
}
// Recover one byte from a packed word. The width, shift and sign are part of
// the expression: merely observing an 8-bit mask elsewhere is insufficient.
static bool packedByte(SDValue V, SDValue &Word, unsigned &Index,
                       bool &Signed) {
  Signed = false;
  if (V.getOpcode() == ISD::SIGN_EXTEND_INREG) {
    if (cast<VTSDNode>(V.getOperand(1))->getVT() != MVT::i8)
      return false;
    Signed = true;
    V = V.getOperand(0);
  } else if (V.getOpcode() == ISD::SRA) {
    auto *Right = dyn_cast<ConstantSDNode>(V.getOperand(1));
    if (!Right || Right->getZExtValue() != 24)
      return false;
    Word = V.getOperand(0);
    unsigned Left = 0;
    if (Word.getOpcode() == ISD::SHL) {
      auto *Count = dyn_cast<ConstantSDNode>(Word.getOperand(1));
      if (!Count || Count->getZExtValue() > 24 || Count->getZExtValue() % 8)
        return false;
      Left = Count->getZExtValue();
      Word = Word.getOperand(0);
    }
    Index = (24 - Left) / 8;
    Signed = true;
    return true;
  }
  bool Masked = false;
  if (V.getOpcode() == ISD::AND) {
    auto *Mask = dyn_cast<ConstantSDNode>(V.getOperand(1));
    if (!Mask || Mask->getZExtValue() != 255)
      return false;
    Masked = true;
    V = V.getOperand(0);
  }
  Index = 0;
  if (V.getOpcode() == ISD::SRL) {
    auto *Count = dyn_cast<ConstantSDNode>(V.getOperand(1));
    if (!Count || Count->getZExtValue() > 24 || Count->getZExtValue() % 8)
      return false;
    Index = Count->getZExtValue() / 8;
    V = V.getOperand(0);
  }
  Word = V;
  return Signed || Masked || Index == 3;
}
// Flatten only single-use additions. Four distinct equal-index products must
// use the same two packed words and the same sign interpretation throughout.
// A fifth term is the accumulator; no unrecognized term may be dropped.
bool packedDot4(SDValue V, SDValue &A, SDValue &B, SDValue &Acc, bool &ASigned,
                bool &BSigned) {
  SmallVector<SDValue, 8> Pending{V}, Terms;
  while (!Pending.empty()) {
    SDValue Term = Pending.pop_back_val();
    if (Term.getOpcode() == ISD::ADD &&
        (Term == V || Term.getNode()->hasOneUse())) {
      Pending.push_back(Term.getOperand(1));
      Pending.push_back(Term.getOperand(0));
    } else {
      Terms.push_back(Term);
    }
    if (Pending.size() + Terms.size() > 5)
      return false;
  }
  unsigned Seen = 0;
  for (SDValue Term : Terms) {
    SDValue X, Y;
    unsigned XI, YI;
    bool XS, YS;
    if (Term.getOpcode() != ISD::MUL ||
        !packedByte(Term.getOperand(0), X, XI, XS) ||
        !packedByte(Term.getOperand(1), Y, YI, YS)) {
      if (Acc)
        return false;
      Acc = Term;
      continue;
    }
    if (XI != YI || (Seen & (1u << XI)))
      return false;
    if (!Seen) {
      A = X;
      B = Y;
      ASigned = XS;
      BSigned = YS;
    } else if (X == B && Y == A && XS == BSigned && YS == ASigned) {
      std::swap(X, Y);
      std::swap(XS, YS);
    }
    if (X != A || Y != B || XS != ASigned || YS != BSigned)
      return false;
    Seen |= 1u << XI;
  }
  return Seen == 15;
}
// Map LLVM IR binary op → LG200 opcode (using generated defs that carry
// the correct row mapping for the MC encoder).
unsigned binOpToOpcode(unsigned ISDOpcode) {
  switch (ISDOpcode) {
  case ISD::ADD:
    return LGGPU::V_ADD_I32;
  case ISD::SUB:
    return LGGPU::V_SUB_I32;
  case ISD::MUL:
    return LGGPU::V_MUL_I32;
  case ISD::AND:
    return LGGPU::V_AND_B32;
  case ISD::OR:
    return LGGPU::V_OR_B32;
  case ISD::XOR:
    return LGGPU::V_XOR_B32;
  case ISD::SHL:
    return LGGPU::V_SLL_B32;
  case ISD::SRL:
    return LGGPU::V_SRL_B32;
  case ISD::SRA:
    return LGGPU::V_SRA_B32;
  case ISD::ROTR:
    return LGGPU::V_ROTR_B32;
  case ISD::MULHU:
    return LGGPU::V_MUL_HI_U32;
  case ISD::MULHS:
    return LGGPU::V_MUL_HI_I32;
  case ISD::SMIN:
    return LGGPU::V_MIN_I32;
  case ISD::SMAX:
    return LGGPU::V_MAX_I32;
  case ISD::UMIN:
    return LGGPU::V_MIN_U32;
  case ISD::UMAX:
    return LGGPU::V_MAX_U32;
  case ISD::FADD:
    return LGGPU::V_ADD_F32;
  case ISD::FSUB:
    return LGGPU::V_SUB_F32;
  case ISD::FMUL:
    return LGGPU::V_MUL_F32;
  case ISD::FMINNUM:
    return LGGPU::V_MIN_F32;
  case ISD::FMAXNUM:
    return LGGPU::V_MAX_F32;
  // The rows propagate a NaN and order -0 below +0, so they implement IEEE
  // minimum/maximum exactly; that is what FMINIMUM/FMAXIMUM mean.
  case ISD::FMINIMUM:
    return LGGPU::V_MIN_F32;
  case ISD::FMAXIMUM:
    return LGGPU::V_MAX_F32;
  case ISD::FCOPYSIGN:
    return LGGPU::V_COPYSIGN_F32;
  case ISD::FLDEXP:
    return LGGPU::V_LDEXP_F32;
  default:
    return 0;
  }
}
// These rows have one source and the same PJ2/GJ11/VD8/modifier fields.
// Keeping the mapping here makes the selector below only describe that shared
// operand shape; it cannot accidentally reuse a binary ALU's second source.
static unsigned unaryOpToOpcode(unsigned ISDOpcode) {
  switch (ISDOpcode) {
  case ISD::BITREVERSE:
    return LGGPU::V_BFREV_B32;
  case ISD::CTLZ_ZERO_UNDEF:
    return LGGPU::V_CLZ_U32;
  case ISD::CTTZ_ZERO_UNDEF:
    return LGGPU::V_CTZ_U32;
  case ISD::CTPOP:
    return LGGPU::V_BCNT1_U32;
  case ISD::ABS:
    return LGGPU::V_ABS_I32;
  case ISD::FABS:
    return LGGPU::V_ABS_F32;
  case ISD::FEXP2:
    return LGGPU::V_EXP2_F32;
  case ISD::FLOG2:
    return LGGPU::V_LOG2_F32;
  case ISD::FCEIL:
    return LGGPU::V_CEIL_F32;
  case ISD::FFLOOR:
    return LGGPU::V_FLOOR_F32;
  case ISD::FTRUNC:
    return LGGPU::V_TRUNC_F32;
  case ISD::FROUNDEVEN:
    return LGGPU::V_RNDNE_F32;
  case ISD::FSQRT:
    return LGGPU::V_SQRT_F32;
  default:
    return 0;
  }
}
// Rebuild an f64 pair with a new high half.  The sign-bit operations below
// touch only the high half (sign + exponent) and carry the low half through, so
// the pair is reassembled rather than rebuilt from scratch.
static SDValue buildF64Pair(SelectionDAG *DAG, const SDLoc &DL, SDValue Lo,
                            SDValue Hi) {
  SDValue SeqOps[] = {
      DAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32), Lo,
      DAG->getTargetConstant(sub0, DL, MVT::i32), Hi,
      DAG->getTargetConstant(sub1, DL, MVT::i32)};
  return SDValue(
      DAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL, MVT::f64, SeqOps), 0);
}
// Match complete 8- or 16-bit saturation and retain the original i32 source.
// Signed packing needs both bounds; a mask alone only truncates.
SDValue saturatedInteger(SDValue Value, bool Signed, unsigned Bits) {
  auto Bound = [](SDValue V, unsigned Opcode, uint32_t Bits) -> SDValue {
    if (V.getOpcode() != Opcode || !V.getNode()->hasOneUse())
      return SDValue();
    for (unsigned I = 0; I != 2; ++I)
      if (auto *C = dyn_cast<ConstantSDNode>(V.getOperand(I)))
        if (C->getZExtValue() == Bits)
          return V.getOperand(1 - I);
    return SDValue();
  };
  // Bits is 8 or 16. Encode the negative bound as its full i32 bit pattern.
  if (!Signed)
    return Bound(Value, ISD::UMIN, (1u << Bits) - 1);
  uint32_t Max = (1u << (Bits - 1)) - 1;
  uint32_t Min = 0u - (1u << (Bits - 1));
  if (SDValue Inner = Bound(Value, ISD::SMIN, Max))
    return Bound(Inner, ISD::SMAX, Min);
  if (SDValue Inner = Bound(Value, ISD::SMAX, Min))
    return Bound(Inner, ISD::SMIN, Max);
  return SDValue();
}
// Recognize a widened half bit pattern produced by explicit finite RTZ
// rounding. Only the high packed component may have unspecified upper bits:
// its later shift by 16 discards them. The low component must be zero-extended.
SDValue packedRTZSource(SDValue Value, bool High) {
  if (Value.getValueType() != MVT::i32 ||
      (Value.getOpcode() != ISD::ZERO_EXTEND &&
       !(High && Value.getOpcode() == ISD::ANY_EXTEND)))
    return SDValue();
  SDValue Bits = Value.getOperand(0);
  if (Bits.getValueType() != MVT::i16 || Bits.getOpcode() != ISD::BITCAST)
    return SDValue();
  SDValue Half = Bits.getOperand(0);
  if (Half.getValueType() != MVT::f16 ||
      Half.getOpcode() != ISD::FPTRUNC_ROUND ||
      Half.getOperand(0).getValueType() != MVT::f32 ||
      !Half.getNode()->getFlags().hasNoNaNs() ||
      !Half.getNode()->getFlags().hasNoInfs())
    return SDValue();
  auto *Mode = dyn_cast<ConstantSDNode>(Half.getOperand(1));
  if (!Mode || Mode->getZExtValue() != unsigned(RoundingMode::TowardZero))
    return SDValue();
  return Half.getOperand(0);
}
// Normalized packing rounds an exact f32 product (UNORM: 65535, SNORM:
// 32767). SNORM clamps the input to [-1,1], so -2 becomes -32767,
// not -32768. Require an explicit f64
// product in IR; a rounded f32 product has hardware counterexamples near
// midpoints. Both clamp bounds and finite input assumptions are required.
SDValue normalized16Source(SDValue Value, bool Signed) {
  if (Value.getValueType() != MVT::i32 ||
      Value.getOpcode() != (Signed ? ISD::FP_TO_SINT : ISD::FP_TO_UINT))
    return SDValue();
  SDValue Round = Value.getOperand(0);
  if (Round.getOpcode() != ISD::FROUNDEVEN || Round.getValueType() != MVT::f64)
    return SDValue();
  SDValue Product = Round.getOperand(0);
  if (Product.getOpcode() != ISD::FMUL || Product.getValueType() != MVT::f64)
    return SDValue();
  SDValue Wide;
  for (unsigned I = 0; I != 2; ++I)
    if (auto *C = dyn_cast<ConstantFPSDNode>(Product.getOperand(I)))
      if (C->getValueAPF().isExactlyValue(Signed ? 32767.0 : 65535.0))
        Wide = Product.getOperand(1 - I);
  if (!Wide || Wide.getOpcode() != ISD::FP_EXTEND ||
      Wide.getOperand(0).getValueType() != MVT::f32)
    return SDValue();
  auto Bound = [](SDValue V, unsigned Opcode, double Limit) -> SDValue {
    // Accept FMINIMUM/FMAXIMUM as well as FMINNUM/FMAXNUM.  A float clamp
    // written with nnan+ninf (the shape a saturating unorm/snorm conversion
    // produces) never reaches the selector as FMINNUM: the custom lowering
    // either expands it into a NaN-fixup select chain or, with nsz, rewrites it
    // into FMINIMUM.  Matching only FMINNUM therefore made the non-immediate
    // V_PACK_UNORM16_F32 / _SNORM16_F32 patterns unreachable.  With nnan there
    // is no NaN to suppress, so minimum/maximum and minnum/maxnum agree on the
    // surviving value.
    const bool Min = Opcode == ISD::FMINNUM;
    const bool Max = Opcode == ISD::FMAXNUM;
    if (Min ? (V.getOpcode() != ISD::FMINNUM && V.getOpcode() != ISD::FMINIMUM)
        : Max
            ? (V.getOpcode() != ISD::FMAXNUM && V.getOpcode() != ISD::FMAXIMUM)
            : V.getOpcode() != Opcode)
      return SDValue();
    if (!V.getNode()->getFlags().hasNoNaNs() ||
        !V.getNode()->getFlags().hasNoInfs())
      return SDValue();
    for (unsigned I = 0; I != 2; ++I)
      if (auto *C = dyn_cast<ConstantFPSDNode>(V.getOperand(I)))
        if (C->getValueAPF().isExactlyValue(Limit))
          return V.getOperand(1 - I);
    return SDValue();
  };
  SDValue Clamp = Wide.getOperand(0);
  if (SDValue Inner = Bound(Clamp, ISD::FMINNUM, 1.0))
    return Bound(Inner, ISD::FMAXNUM, Signed ? -1.0 : 0.0);
  if (SDValue Inner = Bound(Clamp, ISD::FMAXNUM, Signed ? -1.0 : 0.0))
    return Bound(Inner, ISD::FMINNUM, 1.0);
  return SDValue();
}
// Return the original i32 source only when IR explicitly narrows it to 24
// bits.  MUL24/MAD24 truncate both sources themselves, so choosing them for
// unrestricted i32 operands would silently lose the high byte.
SDValue source24(SDValue Value, bool Signed) {
  if (!Value.getNode()->hasOneUse())
    return SDValue();
  if (!Signed && Value.getOpcode() == ISD::AND) {
    auto *Mask = dyn_cast<ConstantSDNode>(Value.getOperand(1));
    SDValue Source = Value.getOperand(0);
    if (!Mask) {
      Mask = dyn_cast<ConstantSDNode>(Value.getOperand(0));
      Source = Value.getOperand(1);
    }
    if (Mask && Mask->getZExtValue() == 0x00ffffffu)
      return Source;
  }
  if (Signed && Value.getOpcode() == ISD::SIGN_EXTEND_INREG &&
      cast<VTSDNode>(Value.getOperand(1))->getVT().getSizeInBits() == 24)
    return Value.getOperand(0);
  if (Signed && Value.getOpcode() == ISD::SRA) {
    auto *Right = dyn_cast<ConstantSDNode>(Value.getOperand(1));
    SDValue Left = Value.getOperand(0);
    if (Right && Right->getZExtValue() == 8 && Left.getOpcode() == ISD::SHL &&
        Left.getNode()->hasOneUse()) {
      auto *Count = dyn_cast<ConstantSDNode>(Left.getOperand(1));
      if (Count && Count->getZExtValue() == 8)
        return Left.getOperand(0);
    }
  }
  return SDValue();
}
// Read low/high words under the same P0 gate, preserving the scalar pair class.
SDValue LGGPUDAGToDAGISel::readFirstLaneI64(SDValue Address, const SDLoc &DL) {
  SDValue Halves[2];
  unsigned Subs[] = {sub0, sub1};
  for (unsigned I = 0; I != 2; ++I) {
    SDValue Word =
        CurDAG->getTargetExtractSubreg(Subs[I], DL, MVT::i32, Address);
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), Word,
                     CurDAG->getTargetConstant(0, DL, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32)};
    Halves[I] = SDValue(
        CurDAG->getMachineNode(LGGPU::V_FIRSTV2S_B32, DL, MVT::i32, Ops), 0);
  }
  // SGPR64 forces consecutive even/odd words; two unrelated SGPRs cannot
  // stand in for a native scalar pair operand.
  SDValue PairOps[] = {
      CurDAG->getTargetConstant(LGGPU::SGPR64RegClassID, DL, MVT::i32),
      Halves[0], CurDAG->getTargetConstant(sub0, DL, MVT::i32), Halves[1],
      CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
  return SDValue(
      CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL, MVT::i64, PairOps),
      0);
}
// 64-bit add/subtract as the vendor's carry chain: the low half is the plain
// form, which *writes* the carry field, and the high half is the carry form,
// which *reads the same field back*.  Two independent measurements fix that
// direction:
//   - over the whole vendor corpus the plain/carry pairs land on the same field
//     in 99.05% (v_add_u32 -> v_addc_u32) and 100.00% (v_sub_u32 -> v_subb_u32)
//     of occurrences, against a 3.93% baseline for unrelated neighbours;
//   - the vendor's own llc, run natively on the target machine, emits exactly
//     `v_add.u32 p0, v4, v0, v2, s6` followed by
//     `v_addc.u32 p0, v5, v1, v3, s6`.
// The halves are taken apart with EXTRACT_SUBREG and put back with
// REG_SEQUENCE.  Both are *machine* nodes, which matters twice over: i64 is a
// legal type here, so the type legalizer will not split or join it for us, and
// a target-independent `undef` seed would reach the emitter unselected.  The
// first operand of REG_SEQUENCE is the destination register class (not a
// value) -- InstrEmitter::EmitRegSequence reads it with
// getConstantOperandVal(0).
static cl::opt<bool> ScalarAddrImm(
    "lggpu-scalar-addr-imm", cl::init(true), cl::Hidden,
    cl::desc("Materialize constant i64 add/sub right-hand operands in SGPRs "
             "to reduce VGPR pressure"));

static std::optional<uint32_t> extractConstI32(SDValue V) {
  if (auto *C = dyn_cast<ConstantSDNode>(V))
    return uint32_t(C->getZExtValue());
  if (V.isMachineOpcode() && V.getMachineOpcode() == LGGPU::V_MOV_IMM_B32 &&
      V.getNumOperands() >= 2) {
    if (auto *C = dyn_cast<ConstantSDNode>(V.getOperand(1)))
      return uint32_t(C->getZExtValue());
  }
  if (V.isMachineOpcode() && V.getMachineOpcode() == LGGPU::S_MOV_IMM_B32 &&
      V.getNumOperands() >= 1) {
    if (auto *C = dyn_cast<ConstantSDNode>(V.getOperand(0)))
      return uint32_t(C->getZExtValue());
  }
  return std::nullopt;
}

static std::optional<std::pair<uint32_t, uint32_t>>
extractConstI64(SDValue V) {
  if (auto *C = dyn_cast<ConstantSDNode>(V)) {
    uint64_t Val = C->getZExtValue();
    return std::make_pair(uint32_t(Val), uint32_t(Val >> 32));
  }
  if (V.isMachineOpcode() && V.getMachineOpcode() == TargetOpcode::REG_SEQUENCE &&
      V.getNumOperands() == 5) {
    auto Lo = extractConstI32(V.getOperand(1));
    auto Hi = extractConstI32(V.getOperand(3));
    if (Lo && Hi)
      return std::make_pair(*Lo, *Hi);
  }
  return std::nullopt;
}

void LGGPUDAGToDAGISel::selectI64AddSub(SDNode *N) {
  SDLoc DL(N);
  const bool IsAdd = N->getOpcode() == ISD::ADD;
  SDValue LHS = N->getOperand(0);
  SDValue RHS = N->getOperand(1);

  SDValue LLo = CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32, LHS);
  SDValue RLo = CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32, RHS);
  SDValue LHi = CurDAG->getTargetExtractSubreg(sub1, DL, MVT::i32, LHS);
  SDValue RHi = CurDAG->getTargetExtractSubreg(sub1, DL, MVT::i32, RHS);

  SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
  SDValue Mod2 = CurDAG->getTargetConstant(0, DL, MVT::i32);
  SDValue Clmp1 = CurDAG->getTargetConstant(0, DL, MVT::i32);

  // Carry-free fast path for the GEMM addressing shape `base + (i32 idx)`.
  //
  // The address add is the only 64-bit ADD these kernels contain -- every index
  // is already 32-bit (gen_gemm.py emits `Ap + ia`) -- and the carry row exists
  // solely for the possibility that the low word wraps past 4 GiB.  Pattern
  // matching cannot recover that here: by the time this node is selected the
  // right operand is already a machine node (`shl nsw` over a selected
  // ZERO_EXTEND), so the fact that its high word is zero is no longer visible
  // (measured: RHi arrives as EXTRACT_SUBREG of a selected node, not a
  // constant).  The flag is therefore the host assertion itself: with it on,
  // the buffer is guaranteed to sit inside one 4 GiB window, so the high half
  // is the untouched left high word and `v_addc_u32` is dead weight.
  //
  // ADD only.  Subtraction keeps the borrow row unconditionally, so this cannot
  // silently mis-handle a borrow.  Off by default: enabling it without the
  // guarantee would silently mis-address across a 4 GiB boundary.
  bool CarryFree = IsAdd && LGGPUAssumeNoHighCarry;
  // Also prove carry-free automatically when adding a 32-bit constant whose
  // set bits are all known zero in the other operand (e.g. align-16 ptr + 4/8/12,
  // or `(x << 4) + 12`): no carry can leave any bit position, so a single
  // V_ADD_IMM_U32 suffices without V_ADDC_U32 or a carry register.
  if (IsAdd && !CarryFree) {
    if (auto ConstRHS = extractConstI64(RHS);
        ConstRHS && ConstRHS->second == 0) {
      KnownBits Known = CurDAG->computeKnownBits(LHS);
      if ((APInt(32, ConstRHS->first) & ~Known.Zero.trunc(32)).isZero())
        CarryFree = true;
    } else if (auto ConstLHS = extractConstI64(LHS);
               ConstLHS && ConstLHS->second == 0) {
      KnownBits Known = CurDAG->computeKnownBits(RHS);
      if ((APInt(32, ConstLHS->first) & ~Known.Zero.trunc(32)).isZero())
        CarryFree = true;
    }
  }

  if (CarryFree) {
    SDValue LoSum;
    SDValue KeptHi = LHi;
    if (auto ConstRHS = extractConstI64(RHS);
        ConstRHS && ConstRHS->second == 0) {
      SDValue ImmOps[] = {
          Pred, LLo, CurDAG->getTargetConstant(ConstRHS->first, DL, MVT::i32)};
      LoSum = SDValue(
          CurDAG->getMachineNode(LGGPU::V_ADD_IMM_U32, DL, MVT::i32, ImmOps),
          0);
      KeptHi = LHi;
    } else if (auto ConstLHS = extractConstI64(LHS);
               ConstLHS && ConstLHS->second == 0) {
      // Commuted `const_offset + base_ptr`: keep the pointer's high word.
      SDValue ImmOps[] = {
          Pred, RLo, CurDAG->getTargetConstant(ConstLHS->first, DL, MVT::i32)};
      LoSum = SDValue(
          CurDAG->getMachineNode(LGGPU::V_ADD_IMM_U32, DL, MVT::i32, ImmOps),
          0);
      KeptHi = RHi;
    } else {
      SDValue LoOps[] = {Pred, LLo, RLo, Mod2, Clmp1};
      SDVTList LoVTs = CurDAG->getVTList(MVT::i32, MVT::i32);
      SDNode *Lo = CurDAG->getMachineNode(LGGPU::V_ADD_U32, DL, LoVTs, LoOps);
      LoSum = SDValue(Lo, 0);
      // Never drop a non-zero RHS high word when the LHS high word is known 0.
      if (auto LHiConst = extractConstI32(LHi); LHiConst && *LHiConst == 0)
        KeptHi = RHi;
    }
    SDValue SeqOps[] = {
        CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32), LoSum,
        CurDAG->getTargetConstant(sub0, DL, MVT::i32), KeptHi,
        CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
    SDNode *Pair = CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                          MVT::i64, SeqOps);
    ReplaceNode(N, Pair);
    return;
  }

  if (ScalarAddrImm) {
    if (auto ConstRHS = extractConstI64(RHS)) {
      SDNode *LoMov = CurDAG->getMachineNode(
          LGGPU::S_MOV_IMM_B32, DL, MVT::i32,
          CurDAG->getTargetConstant(ConstRHS->first, DL, MVT::i32));
      RLo = SDValue(
          CurDAG->getMachineNode(
              TargetOpcode::COPY_TO_REGCLASS, DL, MVT::i32, SDValue(LoMov, 0),
              CurDAG->getTargetConstant(LGGPU::SGPRRegClassID, DL, MVT::i32)),
          0);
      if (ConstRHS->second == 0) {
        RHi = CurDAG->getRegister(LGGPU::ZERO, MVT::i32);
      } else {
        SDNode *HiMov = CurDAG->getMachineNode(
            LGGPU::S_MOV_IMM_B32, DL, MVT::i32,
            CurDAG->getTargetConstant(ConstRHS->second, DL, MVT::i32));
        RHi = SDValue(
            CurDAG->getMachineNode(
                TargetOpcode::COPY_TO_REGCLASS, DL, MVT::i32, SDValue(HiMov, 0),
                CurDAG->getTargetConstant(LGGPU::SGPRRegClassID, DL, MVT::i32)),
            0);
      }
    }
  }

  // Low half: two results -- 0 is the sum, 1 is the carry it leaves behind.
  SDValue LoOps[] = {Pred, LLo, RLo, Mod2, Clmp1};
  SDVTList LoVTs = CurDAG->getVTList(MVT::i32, MVT::i32);
  SDNode *Lo = CurDAG->getMachineNode(
      IsAdd ? LGGPU::V_ADD_U32 : LGGPU::V_SUB_U32, DL, LoVTs, LoOps);

  SDValue Carry(Lo, 1);

  // nuw subtraction keeps the ordinary low-word borrow producer, whose
  // output is modelled and verified. For the high word, the reverse row
  // computes source2 - source1 - borrow: swap only those two words. This is
  // the same native reverse spelling used by the i32 nuw subtraction path;
  // it does not assume V_SUBREV produces an allocatable borrow result.
  const bool ReverseHigh = !IsAdd && N->getFlags().hasNoUnsignedWrap();
  SDValue HiOps[] = {
      Pred, ReverseHigh ? RHi : LHi, ReverseHigh ? LHi : RHi, Carry, Mod2,
      Clmp1};
  SDNode *Hi = CurDAG->getMachineNode(
      IsAdd ? LGGPU::V_ADDC_U32
            : (ReverseHigh ? LGGPU::V_SUBBREV_U32 : LGGPU::V_SUBB_U32),
      DL, MVT::i32, HiOps);

  // Put the two halves back into the pair.  Note the class index first.
  SDValue SeqOps[] = {
      CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
      SDValue(Lo, 0), CurDAG->getTargetConstant(sub0, DL, MVT::i32),
      SDValue(Hi, 0), CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
  SDNode *Pair =
      CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL, MVT::i64, SeqOps);
  ReplaceNode(N, Pair);
}
void LGGPUDAGToDAGISel::selectI64Mul(SDNode *N) {
  SDLoc DL(N);
  SDValue A = N->getOperand(0), B = N->getOperand(1);
  SDValue A0 = CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32, A);
  SDValue A1 = CurDAG->getTargetExtractSubreg(sub1, DL, MVT::i32, A);
  SDValue B0 = CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32, B);
  SDValue B1 = CurDAG->getTargetExtractSubreg(sub1, DL, MVT::i32, B);
  auto Binary = [&](unsigned Opcode, SDValue L, SDValue R) -> SDValue {
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), L, R,
                     CurDAG->getTargetConstant(0, DL, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32)};
    SDVTList Results = Opcode == LGGPU::V_ADD_U32
                           ? CurDAG->getVTList(MVT::i32, MVT::i32)
                           : CurDAG->getVTList(MVT::i32);
    return SDValue(CurDAG->getMachineNode(Opcode, DL, Results, Ops), 0);
  };
  // (A0 + 2^32*A1)*(B0 + 2^32*B1), discarding bits >=64.
  // The unsigned high half of A0*B0 is required even for signed IR mul:
  // modulo-2^64 multiplication has the same bits for either signedness.
  SDValue Low = Binary(LGGPU::V_MUL_I32, A0, B0);
  SDValue High = Binary(LGGPU::V_MUL_HI_U32, A0, B0);
  High = Binary(LGGPU::V_ADD_U32, High, Binary(LGGPU::V_MUL_I32, A0, B1));
  High = Binary(LGGPU::V_ADD_U32, High, Binary(LGGPU::V_MUL_I32, A1, B0));
  SDValue Ops[] = {
      CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32), Low,
      CurDAG->getTargetConstant(sub0, DL, MVT::i32), High,
      CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
  ReplaceNode(
      N, CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL, MVT::i64, Ops));
}
static bool isConstZeroI32(SDValue V) {
  if (auto *C = dyn_cast<ConstantSDNode>(V))
    return C->isZero();
  if (auto Val = extractConstI32(V))
    return *Val == 0;
  return false;
}

static bool matchZExtI32(SDValue V, SDValue &Out) {
  if (V.getOpcode() == ISD::ZERO_EXTEND &&
      V.getOperand(0).getValueType() == MVT::i32) {
    Out = V.getOperand(0);
    return true;
  }
  if (V.isMachineOpcode() && V.getMachineOpcode() == TargetOpcode::REG_SEQUENCE &&
      V.getNumOperands() == 5 && isConstZeroI32(V.getOperand(3))) {
    Out = V.getOperand(1);
    return true;
  }
  return false;
}

static bool matchShlZExtI32By32(SDValue V, SDValue &Out) {
  if (V.getOpcode() == ISD::SHL) {
    if (auto Sh = extractConstI32(V.getOperand(1)); Sh && *Sh == 32)
      return matchZExtI32(V.getOperand(0), Out);
  }
  if (V.isMachineOpcode() && V.getMachineOpcode() == LGGPU::V_SLL_B64 &&
      V.getNumOperands() >= 3) {
    if (auto Sh = extractConstI32(V.getOperand(2)); Sh && *Sh == 32)
      return matchZExtI32(V.getOperand(1), Out);
  }
  return false;
}

void LGGPUDAGToDAGISel::selectI64Bitwise(SDNode *N) {
  SDLoc DL(N);
  unsigned Opcode = binOpToOpcode(N->getOpcode());
  assert(Opcode && "i64 bitwise operation needs a 32-bit opcode");
  SDValue LHS = N->getOperand(0);
  SDValue RHS = N->getOperand(1);

  // Fold `(zext i32 lo) | (zext i32 hi << 32)` (in either order) straight into
  // a VGPR64 pair, avoiding v_sll_b64 + two v_or_b32 instructions.
  if (N->getOpcode() == ISD::OR) {
    SDValue Lo, Hi;
    if ((matchZExtI32(LHS, Lo) && matchShlZExtI32By32(RHS, Hi)) ||
        (matchZExtI32(RHS, Lo) && matchShlZExtI32By32(LHS, Hi))) {
      SDValue SeqOps[] = {
          CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32), Lo,
          CurDAG->getTargetConstant(sub0, DL, MVT::i32), Hi,
          CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                            MVT::i64, SeqOps));
      return;
    }
  }

  SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
  SDValue Mod2 = CurDAG->getTargetConstant(0, DL, MVT::i32);
  SDValue Clmp1 = CurDAG->getTargetConstant(0, DL, MVT::i32);

  // Fast path for constant 64-bit masks: drop identity halves (0 insns), fold
  // absorbing constants directly to V_MOV_IMM_B32, invert with V_NOT_B32, and
  // lower remaining words to V_{AND,OR,XOR}_IMM_B32 (no temp VGPRs).
  auto ConstOpt = extractConstI64(RHS);
  SDValue Var = LHS;
  if (!ConstOpt) {
    ConstOpt = extractConstI64(LHS);
    Var = RHS;
  }
  if (ConstOpt) {
    const unsigned Opc = N->getOpcode();
    const unsigned ImmOpc = Opc == ISD::AND  ? LGGPU::V_AND_IMM_B32
                            : Opc == ISD::OR ? LGGPU::V_OR_IMM_B32
                                             : LGGPU::V_XOR_IMM_B32;
    auto HalfConst = [&](unsigned Sub, uint32_t C) -> SDValue {
      SDValue A = CurDAG->getTargetExtractSubreg(Sub, DL, MVT::i32, Var);
      if ((Opc == ISD::AND && C == 0xffffffffu) ||
          ((Opc == ISD::OR || Opc == ISD::XOR) && C == 0u))
        return A;
      if ((Opc == ISD::AND && C == 0u) ||
          (Opc == ISD::OR && C == 0xffffffffu)) {
        SDValue MovOps[] = {Pred, CurDAG->getTargetConstant(C, DL, MVT::i32)};
        return SDValue(CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL,
                                              MVT::i32, MovOps),
                       0);
      }
      if (Opc == ISD::XOR && C == 0xffffffffu) {
        SDValue NotOps[] = {Pred, A};
        return SDValue(
            CurDAG->getMachineNode(LGGPU::V_NOT_B32, DL, MVT::i32, NotOps), 0);
      }
      SDValue ImmOps[] = {Pred, A, CurDAG->getTargetConstant(C, DL, MVT::i32)};
      return SDValue(CurDAG->getMachineNode(ImmOpc, DL, MVT::i32, ImmOps), 0);
    };
    SDValue Lo = HalfConst(sub0, ConstOpt->first);
    SDValue Hi = HalfConst(sub1, ConstOpt->second);
    SDValue SeqOps[] = {
        CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32), Lo,
        CurDAG->getTargetConstant(sub0, DL, MVT::i32), Hi,
        CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                          MVT::i64, SeqOps));
    return;
  }

  auto Half = [&](unsigned Sub) -> SDValue {
    SDValue A = CurDAG->getTargetExtractSubreg(Sub, DL, MVT::i32, LHS);
    SDValue B = CurDAG->getTargetExtractSubreg(Sub, DL, MVT::i32, RHS);
    SDValue Ops[] = {Pred, A, B, Mod2, Clmp1};
    return SDValue(CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops), 0);
  };
  SDValue Lo = Half(sub0);
  SDValue Hi = Half(sub1);
  SDValue SeqOps[] = {
      CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32), Lo,
      CurDAG->getTargetConstant(sub0, DL, MVT::i32), Hi,
      CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
  SDNode *Pair =
      CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL, MVT::i64, SeqOps);
  ReplaceNode(N, Pair);
}
void LGGPUDAGToDAGISel::selectI64Shift(SDNode *N) {
  unsigned Opcode;
  switch (N->getOpcode()) {
  case ISD::SHL:
    Opcode = LGGPU::V_SLL_B64;
    break;
  case ISD::SRL:
    Opcode = LGGPU::V_SRL_B64;
    break;
  case ISD::SRA:
    Opcode = LGGPU::V_SRA_B64;
    break;
  default:
    llvm_unreachable("not an i64 shift");
  }
  SDLoc DL(N);
  // LLVM only defines an i64 shift for counts below 64.  The low 32 bits
  // therefore carry every defined count, matching the instruction's GK11
  // scalar input.  The shift value itself stays a VGPR64 pair.
  SDValue Count;
  if (auto *C = dyn_cast<ConstantSDNode>(N->getOperand(1))) {
    const uint64_t ShiftAmt = C->getZExtValue();
    // Exact 32-bit shifts are just a word swap plus a zero/sign fill word;
    // when only the shifted word is used, the fill word is dead (0 insns).
    if (ShiftAmt == 32) {
      SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
      SDValue Zero(CurDAG->getMachineNode(
                       LGGPU::V_MOV_IMM_B32, DL, MVT::i32,
                       {Pred, CurDAG->getTargetConstant(0, DL, MVT::i32)}),
                   0);
      SDValue Lo, Hi;
      if (N->getOpcode() == ISD::SHL) {
        Lo = Zero;
        Hi = CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32,
                                            N->getOperand(0));
      } else if (N->getOpcode() == ISD::SRL) {
        Lo = CurDAG->getTargetExtractSubreg(sub1, DL, MVT::i32,
                                            N->getOperand(0));
        Hi = Zero;
      } else {
        Lo = CurDAG->getTargetExtractSubreg(sub1, DL, MVT::i32,
                                            N->getOperand(0));
        SDValue Sh31(CurDAG->getMachineNode(
                         LGGPU::V_MOV_IMM_B32, DL, MVT::i32,
                         {Pred, CurDAG->getTargetConstant(31, DL, MVT::i32)}),
                     0);
        Hi = SDValue(
            CurDAG->getMachineNode(
                LGGPU::V_SRA_B32, DL, MVT::i32,
                {Pred, Lo, Sh31, CurDAG->getTargetConstant(0, DL, MVT::i32),
                 CurDAG->getTargetConstant(0, DL, MVT::i32)}),
            0);
      }
      SDValue SeqOps[] = {
          CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32), Lo,
          CurDAG->getTargetConstant(sub0, DL, MVT::i32), Hi,
          CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                            MVT::i64, SeqOps));
      return;
    }
    // A constant count needs only its low half.  Materialising the full i64
    // pair first creates a dead high-half move that register allocation may
    // fold onto the same physical register as the live low-half move.
    SDValue Imm = CurDAG->getTargetConstant(uint32_t(ShiftAmt), DL, MVT::i32);
    SDValue MovOps[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), Imm};
    Count = SDValue(
        CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, MVT::i32, MovOps), 0);
  } else {
    Count = N->getOperand(1);
    if (Count.getValueType() == MVT::i64)
      Count = CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32, Count);
  }
  SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(0),
                   Count, CurDAG->getTargetConstant(0, DL, MVT::i32),
                   CurDAG->getTargetConstant(0, DL, MVT::i32)};
  SDNode *Res = CurDAG->getMachineNode(Opcode, DL, MVT::i64, Ops);
  ReplaceNode(N, Res);
}
void LGGPUDAGToDAGISel::selectI64ToF32(SDNode *N) {
  // The hardware converts 32-bit integers only. Both words of the pair are
  // exact 32-bit values, so the conversion is rebuilt as hi * 2^32 + lo: the
  // high word carries the scale, the low word the remaining bits. Below 2^32
  // the high product is zero and the sum is the exactly rounded result; above
  // that the two roundings can differ from one correct rounding by one ulp.
  // A signed conversion arrives here as this unsigned form with its sign moved
  // into the f32 sign bit by the OpenCL lowering pass, which owns the i64
  // magnitude sequence.
  SDLoc DL(N);
  if (N->getOpcode() != ISD::UINT_TO_FP)
    report_fatal_error(
        "signed 64-bit to f32 conversion needs the sign-magnitude "
        "lowering, which the legalizer did not apply here",
        false);
  SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
  SDValue Mod2 = CurDAG->getTargetConstant(0, DL, MVT::i32);
  SDValue Clmp1 = CurDAG->getTargetConstant(0, DL, MVT::i32);
  SDValue LowWord =
      CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32, N->getOperand(0));
  SDValue HighWord =
      CurDAG->getTargetExtractSubreg(sub1, DL, MVT::i32, N->getOperand(0));
  SDValue LowPart =
      SDValue(CurDAG->getMachineNode(LGGPU::V_FCVT_F32_U32, DL, MVT::f32,
                                     {Pred, LowWord, Mod2, Clmp1}),
              0);
  SDValue HighPart =
      SDValue(CurDAG->getMachineNode(LGGPU::V_FCVT_F32_U32, DL, MVT::f32,
                                     {Pred, HighWord, Mod2, Clmp1}),
              0);
  // 2^32 is exact in f32 (0x4f800000); the move row takes the literal as i32.
  SDValue Scale =
      SDValue(CurDAG->getMachineNode(
                  LGGPU::V_MOV_IMM_B32, DL, MVT::i32,
                  {Pred, CurDAG->getTargetConstant(0x4f800000u, DL, MVT::i32)}),
              0);
  SDValue Scaled =
      SDValue(CurDAG->getMachineNode(LGGPU::V_MUL_F32, DL, MVT::f32,
                                     {Pred, HighPart, Scale, Mod2, Clmp1}),
              0);
  SDValue Sum =
      SDValue(CurDAG->getMachineNode(LGGPU::V_ADD_F32, DL, MVT::f32,
                                     {Pred, Scaled, LowPart, Mod2, Clmp1}),
              0);
  ReplaceNode(N, Sum.getNode());
}
void LGGPUDAGToDAGISel::selectBFE(SDNode *N, unsigned Opcode, SDValue Value,
                                  SDValue Offset, unsigned Width) {
  SDLoc DL(N);
  if (Width == 1 && Opcode == LGGPU::V_BFE_U32 &&
      selectScalarBitCompare(N, Value, Offset, false))
    return;
  if (isFirstLaneValue(Value) && isFirstLaneValue(Offset)) {
    // Preserve the three-source value,offset,width order in scalar BFE.
    // Materialize the derived width explicitly, just as in the vector path.
    SDValue WidthOps[] = {CurDAG->getTargetConstant(Width, DL, MVT::i32)};
    SDValue WidthReg(
        CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL, MVT::i32, WidthOps),
        0);
    SDValue Ops[] = {Value, Offset, WidthReg};
    unsigned ScalarOpcode =
        Opcode == LGGPU::V_BFE_U32 ? LGGPU::S_BFE_U32 : LGGPU::S_BFE_I32;
    ReplaceNode(N, CurDAG->getMachineNode(ScalarOpcode, DL, MVT::i32, Ops));
    return;
  }
  // The width is derived during selection.  Emit its register move here;
  // a newly created Constant may be missed by the DAG selection walk.
  SDValue WidthOps[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                        CurDAG->getTargetConstant(Width, DL, MVT::i32)};
  SDValue WidthReg(
      CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, MVT::i32, WidthOps), 0);
  SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                   Value,
                   Offset,
                   WidthReg,
                   CurDAG->getTargetConstant(0, DL, MVT::i32),
                   CurDAG->getTargetConstant(0, DL, MVT::i32)};
  ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops));
}
bool LGGPUDAGToDAGISel::selectExtendTrunc(SDNode *N) {
  switch (N->getOpcode()) {
  case ISD::ANY_EXTEND:
  case ISD::ZERO_EXTEND: {
    // Legal i1 conditions may remain SELECT_CC beneath an i32 extension.
    // Consume that condition as a whole: SCC is a flag, not an allocatable
    // predicate value whose raw bits can be copied into an LLVM boolean.
    SDValue Source = N->getOperand(0);
    if (N->getValueType(0) == MVT::i64 && Source.getValueType() == MVT::i32) {
      // An i64 is a real consecutive pair. Keeping only the low register
      // leaves a stale/undefined high word; bit31 is not a sign bit here.
      // Constrain the low copy to VGPR so uniform SGPR values can also be
      // copied into the vector pair through the normal copy lowering.
      SDLoc DL(N);
      SDValue Low(
          CurDAG->getMachineNode(
              TargetOpcode::COPY_TO_REGCLASS, DL, MVT::i32, Source,
              CurDAG->getTargetConstant(LGGPU::VGPRRegClassID, DL, MVT::i32)),
          0);
      SDValue Zero(
          CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, MVT::i32,
                                 {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                                  CurDAG->getTargetConstant(0, DL, MVT::i32)}),
          0);
      SDValue PairOps[] = {
          CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32), Low,
          CurDAG->getTargetConstant(sub0, DL, MVT::i32), Zero,
          CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
      // Zero is also a legal choice for ANY_EXTEND's unspecified high half.
      ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                            MVT::i64, PairOps));
      return true;
    }
    if (N->getOpcode() == ISD::ZERO_EXTEND &&
        N->getValueType(0) == MVT::i32 && Source.getValueType() == MVT::i1) {
      // Match DAGCombine's canonical bit-test lowering:
      //   zext(xor(trunc(srl w, i) to i1, 1)) -> s_bitcmp0_b32
      //   zext(trunc(srl w, i) to i1)         -> s_bitcmp1_b32
      SDValue Bit = Source;
      bool Clear = false;
      if (Source.getOpcode() == ISD::XOR && Source.getNumOperands() == 2) {
        if (auto *AllOnes = dyn_cast<ConstantSDNode>(Source.getOperand(1));
            AllOnes && AllOnes->isAllOnes()) {
          Bit = Source.getOperand(0);
          Clear = true;
        }
      }
      if (Bit.getOpcode() == ISD::TRUNCATE &&
          Bit.getOperand(0).getValueType() == MVT::i32) {
        SDValue Sh = Bit.getOperand(0);
        if (Sh.getOpcode() == ISD::SRL &&
            selectScalarBitCompare(N, Sh.getOperand(0), Sh.getOperand(1),
                                   Clear))
          return true;
      }
    }
    if (N->getOpcode() == ISD::ZERO_EXTEND &&
        Source.getValueType() == MVT::i1 &&
        (Source.getOpcode() == ISD::SELECT_CC ||
         Source.getOpcode() == ISD::SETCC)) {
      // Narrow compares may retain SETCC; i32 legalization uses SELECT_CC.
      bool Canonical = Source.getOpcode() == ISD::SETCC;
      if (!Canonical) {
        auto *True = dyn_cast<ConstantSDNode>(Source.getOperand(2));
        auto *False = dyn_cast<ConstantSDNode>(Source.getOperand(3));
        Canonical = True && True->isAllOnes() && False && False->isZero();
      }
      if (Canonical) {
        SDValue LHS = Source.getOperand(0), RHS = Source.getOperand(1);
        unsigned CondIndex = Source.getOpcode() == ISD::SETCC ? 2 : 4;
        ISD::CondCode CC =
            cast<CondCodeSDNode>(Source.getOperand(CondIndex))->get();
        if (selectScalarCompare(N, LHS, RHS, CC, 1))
          return true;
        EVT InputVT = LHS.getValueType();
        if (N->getValueType(0) == MVT::i32 && RHS.getValueType() == InputVT &&
            (InputVT == MVT::i16 || InputVT == MVT::i32 ||
             InputVT == MVT::i64) &&
            (CC == ISD::SETEQ || CC == ISD::SETNE)) {
          SDLoc DL(N);
          const bool Half = InputVT == MVT::i16, Wide = InputVT == MVT::i64;
          const bool Equal = CC == ISD::SETEQ;
          SDValue Gate = CurDAG->getRegister(LGGPU::P0, MVT::i32);
          SDValue Zero = CurDAG->getTargetConstant(0, DL, MVT::i32);
          // Signed/unsigned equality predicates are bit-identical. Use the
          // unsigned rows for 0/1 booleans; existing 0xffff masks keep theirs.
          SDValue One(CurDAG->getMachineNode(
                          LGGPU::S_MOV_IMM_B32, DL, MVT::i32,
                          CurDAG->getTargetConstant(1, DL, MVT::i32)),
                      0);
          unsigned Opcode;
          SDValue Mask;
          // No 64-bit immediate row: a literal remains a normal i64 value
          // and is materialized into a complete even-based VGPR pair.
          auto *Literal = dyn_cast<ConstantSDNode>(RHS);
          if (Literal && !Wide) {
            Opcode = Half ? (Equal ? LGGPU::V_CMP_IMM_EQ_U16
                                   : LGGPU::V_CMP_IMM_LG_U16)
                          : (Equal ? LGGPU::V_CMP_IMM_EQ_U32
                                   : LGGPU::V_CMP_IMM_LG_U32);
            SDValue Ops[] = {Gate, LHS,
                             CurDAG->getTargetConstant(Literal->getZExtValue(),
                                                       DL, MVT::i32)};
            Mask =
                SDValue(CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops), 0);
          } else {
            Opcode = Wide ? (Equal ? LGGPU::V_CMP_EQ_U64 : LGGPU::V_CMP_LG_U64)
                     : Half
                         ? (Equal ? LGGPU::V_CMP_EQ_U16 : LGGPU::V_CMP_LG_U16)
                         : (Equal ? LGGPU::V_CMP_EQ_U32 : LGGPU::V_CMP_LG_U32);
            SDValue Ops[] = {Gate, LHS, RHS, Zero, Zero};
            Mask =
                SDValue(CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops), 0);
          }
          // The scalar mask represents lanes. V_SELECT consumes it per lane;
          // ANDing its low bit would incorrectly broadcast lane zero's answer.
          SDValue Ops[] = {
              Gate, One,  CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
              Mask, Zero, Zero};
          ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_SELECT_B32, DL,
                                                MVT::i32, Ops));
          return true;
        }
      }
    }
    if (N->getOpcode() == ISD::ZERO_EXTEND &&
        Source.getValueType() == MVT::i1) {
      // A 0/1 boolean is one i32 select against the compare mask.  An i64
      // result is that same word with a zero high half: the value comes from a
      // pointer or 64-bit compare, whose mask is already a lane mask.
      if (N->getValueType(0) == MVT::i32 || N->getValueType(0) == MVT::i64) {
        SDLoc DL(N);
        if (SDValue Mask = booleanMask(Source, DL)) {
          SDValue Gate = CurDAG->getRegister(LGGPU::P0, MVT::i32);
          SDValue Zero = CurDAG->getTargetConstant(0, DL, MVT::i32);
          SDValue One(CurDAG->getMachineNode(
                          LGGPU::S_MOV_IMM_B32, DL, MVT::i32,
                          CurDAG->getTargetConstant(1, DL, MVT::i32)),
                      0);
          SDValue Word(
              CurDAG->getMachineNode(
                  LGGPU::V_SELECT_B32, DL, MVT::i32,
                  {Gate, One, CurDAG->getRegister(LGGPU::ZERO, MVT::i32), Mask,
                   Zero, Zero}),
              0);
          if (N->getValueType(0) == MVT::i32) {
            ReplaceNode(N, Word.getNode());
            return true;
          }
          SDValue High(CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL,
                                              MVT::i32, {Gate, Zero}),
                       0);
          SDValue PairOps[] = {
              CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
              Word, CurDAG->getTargetConstant(sub0, DL, MVT::i32), High,
              CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
          ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                                MVT::i64, PairOps));
          return true;
        }
      }
      // Testing a clear bit canonicalizes to xor(trunc(srl(word,index)),1).
      // A set bit may retain the same truncation without the complement.
      SDValue Bit = Source;
      bool Clear = false;
      if (Bit.getOpcode() == ISD::XOR) {
        auto *Flip = dyn_cast<ConstantSDNode>(Bit.getOperand(1));
        if (Flip && Flip->isAllOnes()) {
          Clear = true;
          Bit = Bit.getOperand(0);
        }
      }
      if (Bit.getOpcode() == ISD::TRUNCATE) {
        SDValue Shift = Bit.getOperand(0);
        if (Shift.getOpcode() == ISD::SRL &&
            selectScalarBitCompare(N, Shift.getOperand(0), Shift.getOperand(1),
                                   Clear))
          return true;
      }
    }
    // i16 occupies a full VGPR but only its low half is defined. Clear the
    // unspecified high half when exposing the bit pattern as an i32 value.
    if (N->getValueType(0) != MVT::i32 ||
        N->getOperand(0).getValueType() != MVT::i16)
      return false;
    SDLoc DL(N);
    if (N->getOpcode() == ISD::ANY_EXTEND) {
      // Legalization may leave the upper bits unspecified when the caller
      // immediately shifts them away. Preserve the low half with a copy.
      ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::COPY, DL, MVT::i32,
                                            {N->getOperand(0)}));
      return true;
    }
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(0),
                     CurDAG->getTargetConstant(0xffff, DL, MVT::i32)};
    ReplaceNode(
        N, CurDAG->getMachineNode(LGGPU::V_AND_IMM_B32, DL, MVT::i32, Ops));
    return true;
  }

  case ISD::TRUNCATE: {
    // i1 is the low bit of a mask, and every comparison in this DAG is built at
    // the width of its operands (setcc on i64 yields i64) while the IR type is
    // i1, so a `truncate to i1` sits between a 64-bit compare and the select or
    // branch that consumes it. Select the compare itself - its mask idiom
    // already lands in a predicate register - instead of materialising a
    // numeric truncation that the ISA has no row for.
    if (N->getValueType(0) == MVT::i1) {
      // i1 is a bit in a predicate register, and S_AND_B32 is exactly the row
      // that moves a bit from a general register into one.
      SDLoc DL(N);
      SDValue Src = N->getOperand(0);
      if (Src.getValueType() != MVT::i32)
        Src = CurDAG->getNode(ISD::TRUNCATE, DL, MVT::i32, Src);
      SDValue One(
          CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL, MVT::i32,
                                 CurDAG->getTargetConstant(1, DL, MVT::i32)),
          0);
      ReplaceNode(
          N, CurDAG->getMachineNode(LGGPU::S_AND_B32, DL, MVT::i1, Src, One));
      return true;
    }
    // i16 uses the low half of the same VGPR. Consumers such as CMP_U16
    // ignore the unspecified high half; widening above explicitly clears it.
    if (N->getValueType(0) == MVT::i16 &&
        N->getOperand(0).getValueType() == MVT::i32) {
      ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::COPY, SDLoc(N),
                                            MVT::i16, {N->getOperand(0)}));
      return true;
    }
    // i64 -> i16 is the low word of the pair, then the same i32 -> i16 copy.
    // The two rows above did not compose: the i64 source had no row at all, so
    // `trunc i64 to i16` aborted ISel.  Extract the low word first so the
    // value handed to the COPY is a plain 32-bit value, not a subregister view
    // of a 64-bit pair.
    if (N->getValueType(0) == MVT::i16 &&
        N->getOperand(0).getValueType() == MVT::i64) {
      SDLoc DL(N);
      SDValue Word =
          CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32, N->getOperand(0));
      ReplaceNode(
          N, CurDAG->getMachineNode(TargetOpcode::COPY, DL, MVT::i16, {Word}));
      return true;
    }
    // The shift-count convention is i32 for both i32 and i64 shifts.  An
    // i64 IR count is truncated to its low half before selection.
    if (N->getValueType(0) == MVT::i32 &&
        N->getOperand(0).getValueType() == MVT::i64) {
      SDValue Source = N->getOperand(0);
      unsigned Part = sub0;
      // Extracting the high word needs no full 64-bit shift and count move.
      // The exact SRL-by-32 shape preserves the original bit pattern.
      if (Source.getOpcode() == ISD::SRL)
        if (auto *Count = dyn_cast<ConstantSDNode>(Source.getOperand(1)))
          if (Count->getZExtValue() == 32) {
            Source = Source.getOperand(0);
            Part = sub1;
          }
      SDValue Word =
          CurDAG->getTargetExtractSubreg(Part, SDLoc(N), MVT::i32, Source);
      ReplaceNode(N, Word.getNode());
      return true;
    }
    return false;
  }

  case ISD::SIGN_EXTEND: {
    if (N->getValueType(0) == MVT::i64 &&
        N->getOperand(0).getValueType() == MVT::i32) {
      SDLoc DL(N);
      SDValue Gate = CurDAG->getRegister(LGGPU::P0, MVT::i32);
      SDValue Low(
          CurDAG->getMachineNode(
              TargetOpcode::COPY_TO_REGCLASS, DL, MVT::i32, N->getOperand(0),
              CurDAG->getTargetConstant(LGGPU::VGPRRegClassID, DL, MVT::i32)),
          0);
      SDValue Count(CurDAG->getMachineNode(
                        LGGPU::V_MOV_IMM_B32, DL, MVT::i32,
                        {Gate, CurDAG->getTargetConstant(31, DL, MVT::i32)}),
                    0);
      SDValue High(
          CurDAG->getMachineNode(LGGPU::V_SRA_B32, DL, MVT::i32,
                                 {Gate, Low, Count,
                                  CurDAG->getTargetConstant(0, DL, MVT::i32),
                                  CurDAG->getTargetConstant(0, DL, MVT::i32)}),
          0);
      SDValue Ops[] = {
          CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32), Low,
          CurDAG->getTargetConstant(sub0, DL, MVT::i32), High,
          CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                            MVT::i64, Ops));
      return true;
    }

    // A direct i16 argument already occupies one VGPR. Read its sign bit,
    // rather than requiring a preceding i32 truncation to form INREG.
    if (N->getValueType(0) != MVT::i32 ||
        N->getOperand(0).getValueType() != MVT::i16)
      return false;
    SDLoc DL(N);
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(0),
                     CurDAG->getTargetConstant(0, DL, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32)};
    ReplaceNode(
        N, CurDAG->getMachineNode(LGGPU::V_SEXT_I32_I16, DL, MVT::i32, Ops));
    return true;
  }

  case ISD::SIGN_EXTEND_INREG: {
    // A signed 32-bit index widened to size_t may reach us as INREG i64.
    // Its old high word is unspecified. Keep the low word and construct a
    // fresh all-zero/all-one high word from bit31; do not copy that old half.
    if (N->getValueType(0) == MVT::i64 &&
        cast<VTSDNode>(N->getOperand(1))->getVT() == MVT::i32) {
      SDLoc DL(N);
      SDValue Gate = CurDAG->getRegister(LGGPU::P0, MVT::i32);
      SDValue Low =
          CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32, N->getOperand(0));
      SDValue CountOps[] = {Gate, CurDAG->getTargetConstant(31, DL, MVT::i32)};
      SDValue Count(
          CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, MVT::i32, CountOps),
          0);
      SDValue ShiftOps[] = {Gate, Low, Count,
                            CurDAG->getTargetConstant(0, DL, MVT::i32),
                            CurDAG->getTargetConstant(0, DL, MVT::i32)};
      SDValue High(
          CurDAG->getMachineNode(LGGPU::V_SRA_B32, DL, MVT::i32, ShiftOps), 0);
      SDValue PairOps[] = {
          CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32), Low,
          CurDAG->getTargetConstant(sub0, DL, MVT::i32), High,
          CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                            MVT::i64, PairOps));
      return true;
    }
    // `sext (i1 x) to i64` -- a boolean widened to a full 64-bit mask. The
    // input half carries the bit in position 0, so move it to position 31 and
    // shift it back arithmetically: both halves become all-ones or all-zeroes.
    // The old high word must not be copied. Three instructions, and both rows
    // already exist.
    if (N->getValueType(0) == MVT::i64 &&
        cast<VTSDNode>(N->getOperand(1))->getVT() == MVT::i1) {
      SDLoc DL(N);
      SDValue Gate = CurDAG->getRegister(LGGPU::P0, MVT::i32);
      SDValue Low =
          CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32, N->getOperand(0));
      SDValue CountOps[] = {Gate, CurDAG->getTargetConstant(31, DL, MVT::i32)};
      SDValue Count(
          CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, MVT::i32, CountOps),
          0);
      SDValue ShlOps[] = {Gate, Low, Count,
                          CurDAG->getTargetConstant(0, DL, MVT::i32),
                          CurDAG->getTargetConstant(0, DL, MVT::i32)};
      SDValue Shifted(
          CurDAG->getMachineNode(LGGPU::V_SLL_B32, DL, MVT::i32, ShlOps), 0);
      SDValue SraOps[] = {Gate, Shifted, Count,
                          CurDAG->getTargetConstant(0, DL, MVT::i32),
                          CurDAG->getTargetConstant(0, DL, MVT::i32)};
      SDValue Mask(
          CurDAG->getMachineNode(LGGPU::V_SRA_B32, DL, MVT::i32, SraOps), 0);
      SDValue PairOps[] = {
          CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
          Mask, CurDAG->getTargetConstant(sub0, DL, MVT::i32), Mask,
          CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                            MVT::i64, PairOps));
      return true;
    }
    // LLVM keeps an i32 value and records the narrow sign bit as a ValueType
    // operand. An explicit first-lane source permits the scalar i8/i16 row.
    // A preceding arithmetic shift permits BFE;
    // without that shift only the existing i8/i16 sign-extension rows apply.
    if (N->getValueType(0) != MVT::i32)
      return false;
    EVT Narrow = cast<VTSDNode>(N->getOperand(1))->getVT();
    SDValue Shift = N->getOperand(0);
    unsigned Width = Narrow.getSizeInBits();
    if (isFirstLaneValue(Shift) && (Narrow == MVT::i8 || Narrow == MVT::i16)) {
      // Discard the original high bits, then replicate bit 7 or 15. This is
      // sign extension, not zero extension; the latter remains an AND mask.
      unsigned Opcode =
          Narrow == MVT::i8 ? LGGPU::S_SEXT_I32_I8 : LGGPU::S_SEXT_I32_I16;
      SDValue Ops[] = {Shift};
      ReplaceNode(N, CurDAG->getMachineNode(Opcode, SDLoc(N), MVT::i32, Ops));
      return true;
    }
    if (Shift.getNode()->hasOneUse() && Width > 0 && Width < 32) {
      bool MatchSRL = false;
      if (Shift.getOpcode() == ISD::SRL) {
        if (auto *Off = dyn_cast<ConstantSDNode>(Shift.getOperand(1)))
          MatchSRL = Off->getZExtValue() <= 32u - Width;
      }
      if (Shift.getOpcode() == ISD::SRA || MatchSRL) {
        // Signed BFE shifts arithmetically before extending the extracted
        // field.  SRL agrees bit-for-bit with SRA whenever offset + width
        // does not exceed 32 (all extracted bits lie inside the original word).
        // Ordinary i8/i16 extensions below keep their established rows when
        // there is no shift to absorb.
        selectBFE(N, LGGPU::V_BFE_I32, Shift.getOperand(0), Shift.getOperand(1),
                  Width);
        return true;
      }
    }
    unsigned Opcode = Narrow == MVT::i8    ? LGGPU::V_SEXT_I32_I8
                      : Narrow == MVT::i16 ? LGGPU::V_SEXT_I32_I16
                                           : 0;
    if (!Opcode)
      return false;
    SDLoc DL(N);
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(0),
                     CurDAG->getTargetConstant(0, DL, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops));
    return true;
  }

  default:
    return false;
  }
}
bool LGGPUDAGToDAGISel::selectUnaryAndConvert(SDNode *N) {
  switch (N->getOpcode()) {
  case ISD::FMA: {
    // FMA has the binary ALU's predicate and modifiers plus a third general
    // source (GA11).  Keep this explicit; silently lowering to FMUL+FADD
    // would lose the single-rounding semantics tested by the KCD probe.
    // f32 is one register, f64 an even-based pair; the row layout (PJ2, GJ11,
    // GK11, GA11, mod2, clmp1) is the same, so only the opcode and the value
    // type differ.
    const bool F64 = N->getValueType(0) == MVT::f64;
    if (!F64 && N->getValueType(0) != MVT::f32)
      return false;
    SDLoc DL(N);
    if (!F64 && permitsLegacyF32(CurDAG, N)) {
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                       N->getOperand(0),
                       N->getOperand(1),
                       N->getOperand(2),
                       CurDAG->getTargetConstant(0, DL, MVT::i32),
                       CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_FMA_LEGACY_F32, DL,
                                            MVT::f32, Ops));
      return true;
    }
    if (!F64 && !LGGPUNondestructiveFma &&
        CurDAG->getDenormalMode(MVT::f32) == DenormalMode::getIEEE()) {
      // KCD confirms that MAC preserves subnormal inputs and results.
      // Its accumulator is an explicit final SSA input tied to the output,
      // rather than a third
      // encoded source. This keeps the read visible to register allocation.
      // A constant multiplier belongs in IK32, not in an extra register.
      // Multiplication is symmetric, so accept a literal on either side.
      // The addend still remains an explicit tied accumulator input.
      SDValue Src = N->getOperand(0);
      auto *Literal = dyn_cast<ConstantFPSDNode>(N->getOperand(1));
      if (!Literal) {
        Literal = dyn_cast<ConstantFPSDNode>(N->getOperand(0));
        Src = N->getOperand(1);
      }
      if (Literal) {
        SDValue ImmOps[] = {
            CurDAG->getRegister(LGGPU::P0, MVT::i32), Src,
            CurDAG->getTargetConstant(
                Literal->getValueAPF().bitcastToAPInt().getZExtValue(), DL,
                MVT::i32),
            N->getOperand(2)};
        ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_MAC_IMM_F32, DL,
                                              MVT::f32, ImmOps));
        return true;
      }
      SDValue MacOps[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                          N->getOperand(0),
                          N->getOperand(1),
                          CurDAG->getTargetConstant(0, DL, MVT::i32),
                          CurDAG->getTargetConstant(0, DL, MVT::i32),
                          N->getOperand(2)};
      ReplaceNode(
          N, CurDAG->getMachineNode(LGGPU::V_MAC_F32, DL, MVT::f32, MacOps));
      return true;
    }
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                     N->getOperand(0),
                     N->getOperand(1),
                     N->getOperand(2),
                     CurDAG->getTargetConstant(0, DL, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32)};
    const unsigned Opcode = F64 ? LGGPU::V_FMA_F64 : LGGPU::V_FMA_F32;
    ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, N->getValueType(0), Ops));
    return true;
  }

  case ISD::FDIV: {
    // These instructions are estimates, not correctly rounded division.
    // Require every fast-math permission on the division so a lone `arcp`
    // (which only permits rewriting a/b as a*(1/b)) cannot select them.
    const EVT VT = N->getValueType(0);
    const bool F64 = VT == MVT::f64;
    const SDNodeFlags F = N->getFlags();
    // `contract` is deliberately NOT required: it licenses FMA formation, which
    // has nothing to do with whether a reciprocal is allowed to be an estimate.
    // Requiring it meant that `-cl-fast-relaxed-math`, which sets every other
    // permission, still could not select V_RCP_F32 -- measured 2026-11-14 with
    // the IR showing `fdiv reassoc nnan ninf nsz arcp afn`, i.e. all six
    // permissions that do matter were already there.  The remaining six are
    // what make the estimate sound.
    if ((VT != MVT::f32 && !F64) || !F.hasAllowReciprocal() ||
        !F.hasApproximateFuncs() || !F.hasNoNaNs() || !F.hasNoInfs() ||
        !F.hasNoSignedZeros() || !F.hasAllowReassociation())
      return false;
    // The f64 reciprocal preserves subnormal input and output. Do not
    // silently satisfy either FTZ request with this single native word.
    if (F64 && CurDAG->getDenormalMode(VT) != DenormalMode::getIEEE())
      return false;
    auto *One = dyn_cast<ConstantFPSDNode>(N->getOperand(0));
    if (!One || !One->getValueAPF().isExactlyValue(1.0))
      return false;
    SDValue Src = N->getOperand(1);
    unsigned Opcode = F64 ? LGGPU::V_RCP_F64 : LGGPU::V_RCP_F32;
    if (Src.getOpcode() == ISD::FSQRT) {
      // The sqrt itself must also permit an approximate implementation.
      if (!Src.getNode()->getFlags().hasApproximateFuncs())
        return false;
      Src = Src.getOperand(0);
      Opcode = F64 ? LGGPU::V_RSQ_F64 : LGGPU::V_RSQ_F32;
    }
    SDLoc DL(N);
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), Src,
                     CurDAG->getTargetConstant(0, DL, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, VT, Ops));
    return true;
  }

  case ISD::SINT_TO_FP:
  case ISD::UINT_TO_FP:
  case ISD::FP_TO_SINT:
  case ISD::FP_TO_UINT: {
    // One 32-bit source and one 32-bit result, with the same predicate and
    // modifier fields.  Check both types before selecting a conversion row.
    const bool ToFP =
        N->getOpcode() == ISD::SINT_TO_FP || N->getOpcode() == ISD::UINT_TO_FP;
    EVT DstVT = N->getValueType(0);
    EVT SrcVT = N->getOperand(0).getValueType();
    // An i64 source has no conversion row of its own; the split sequence below
    // rebuilds it from two i32 rows and keeps its sign in the f32 sign bit.
    if (ToFP && SrcVT == MVT::i64 && DstVT == MVT::f32) {
      selectI64ToF32(N);
      return true;
    }
    // Both supported pairs use i32 integers: i32 <-> f32 and i32 <-> f64.
    // Out-of-range fptosi is poison in IR, so hardware saturation is not
    // part of this conversion contract.
    // i32 <-> f32 and i32 <-> f64 only.  The catalogue's four 16-bit integer
    // <-> half rows are NOT selected: encoded exactly as the catalogue
    // describes, they leave the destination alone on this hardware. Generic
    // i16/half casts are expanded through i32/f32 by the IR preparation pass.
    const bool F64 = ToFP ? DstVT == MVT::f64 : SrcVT == MVT::f64;
    if (F64 ? (ToFP ? (DstVT != MVT::f64 || SrcVT != MVT::i32)
                    : (DstVT != MVT::i32 || SrcVT != MVT::f64))
            : (ToFP ? (DstVT != MVT::f32 || SrcVT != MVT::i32)
                    : (DstVT != MVT::i32 || SrcVT != MVT::f32)))
      return false;
    unsigned Opcode;
    switch (N->getOpcode()) {
    case ISD::SINT_TO_FP:
      Opcode = F64 ? LGGPU::V_FCVT_F64_I32 : LGGPU::V_FCVT_F32_I32;
      break;
    case ISD::UINT_TO_FP:
      Opcode = F64 ? LGGPU::V_FCVT_F64_U32 : LGGPU::V_FCVT_F32_U32;
      break;
    case ISD::FP_TO_SINT:
      Opcode = F64 ? LGGPU::V_FCVT_I32_F64 : LGGPU::V_FCVT_I32_F32;
      break;
    case ISD::FP_TO_UINT:
      Opcode = F64 ? LGGPU::V_FCVT_U32_F64 : LGGPU::V_FCVT_U32_F32;
      break;
    default:
      llvm_unreachable("conversion operation checked above");
    }
    SDValue Src = N->getOperand(0);
    // u80..u83 convert one unsigned byte from the original word. Require
    // exactly 0xff and a byte-aligned logical shift. Only >>24 may omit the
    // mask: its remaining high 24 bits are known zero after DAGCombine.
    if (N->getOpcode() == ISD::UINT_TO_FP && !F64) {
      SDValue Byte = Src;
      bool Masked = false;
      if (Byte.getOpcode() == ISD::AND)
        if (auto *Mask = dyn_cast<ConstantSDNode>(Byte.getOperand(1)))
          if (Mask->getZExtValue() == 255) {
            Masked = true;
            Byte = Byte.getOperand(0);
          }
      unsigned Index = 0;
      bool IsByte = Masked;
      if (Byte.getOpcode() == ISD::SRL) {
        auto *Shift = dyn_cast<ConstantSDNode>(Byte.getOperand(1));
        IsByte = Shift &&
                 (Shift->getZExtValue() == 8 || Shift->getZExtValue() == 16 ||
                  Shift->getZExtValue() == 24);
        if (IsByte) {
          Index = Shift->getZExtValue() / 8;
          IsByte = Masked || Index == 3;
          Byte = Byte.getOperand(0);
        }
      }
      if (IsByte) {
        static const unsigned Rows[] = {
            LGGPU::V_FCVT_F32_U80, LGGPU::V_FCVT_F32_U81, LGGPU::V_FCVT_F32_U82,
            LGGPU::V_FCVT_F32_U83};
        Opcode = Rows[Index];
        Src = Byte;
      }
    }
    // floor(double(float x) + 0.5) defines nearest integer with ties toward
    // +infinity. Widening is essential: float addition can round 0.5-epsilon
    // up to 1 before FLOOR. Only this exact widened expression selects RPI.
    if (N->getOpcode() == ISD::FP_TO_SINT && F64 &&
        Src.getOpcode() == ISD::FFLOOR) {
      SDValue Sum = Src.getOperand(0);
      if (Sum.getOpcode() == ISD::FADD) {
        auto *Half = dyn_cast<ConstantFPSDNode>(Sum.getOperand(1));
        SDValue Wide = Sum.getOperand(0);
        if (!Half) {
          Half = dyn_cast<ConstantFPSDNode>(Sum.getOperand(0));
          Wide = Sum.getOperand(1);
        }
        if (Half && Half->getValueAPF().isExactlyValue(0.5) &&
            Wide.getOpcode() == ISD::FP_EXTEND &&
            Wide.getOperand(0).getValueType() == MVT::f32) {
          Opcode = LGGPU::V_FCVT_I32RPI_F32;
          Src = Wide.getOperand(0);
        }
      }
    }
    // FLOOR preserves subnormals, so fold only under IEEE input mode:
    // floor(-tiny) must be -1, rather than the 0 required by input FTZ.
    // RPI is excluded from ceil and roundeven: KCD returned -2 for -1.75, so
    // its name does not justify using it for ceil (which must return -1). KCD
    // also returned 3 for 2.5, excluding roundeven (which must return 2).
    if (N->getOpcode() == ISD::FP_TO_SINT && !F64 &&
        Src.getOpcode() == ISD::FFLOOR && Src.getNode()->hasOneUse() &&
        CurDAG->getDenormalMode(SrcVT).Input == DenormalMode::IEEE) {
      Opcode = LGGPU::V_FCVT_I32FLR_F32;
      Src = Src.getOperand(0);
    }
    SDLoc DL(N);
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), Src,
                     CurDAG->getTargetConstant(0, DL, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, N->getValueType(0), Ops));
    return true;
  }

  case ISD::BITREVERSE:
  case ISD::ABS:
  case ISD::CTLZ_ZERO_UNDEF:
  case ISD::CTTZ_ZERO_UNDEF:
  case ISD::CTPOP:
  case ISD::FABS:
  case ISD::FEXP2:
  case ISD::FLOG2:
  case ISD::FCEIL:
  case ISD::FFLOOR:
  case ISD::FTRUNC:
  case ISD::FROUNDEVEN:
  case ISD::FSQRT: {
    // Unary vector shape: PJ2, GJ11, mod2, clmp1, with VD8 as the implicit
    // result.  The bit operations are i32; all FP operations are f32.
    EVT VT = N->getValueType(0);
    bool IsFP =
        N->getOpcode() == ISD::FABS || N->getOpcode() == ISD::FEXP2 ||
        N->getOpcode() == ISD::FLOG2 || N->getOpcode() == ISD::FCEIL ||
        N->getOpcode() == ISD::FFLOOR || N->getOpcode() == ISD::FTRUNC ||
        N->getOpcode() == ISD::FROUNDEVEN || N->getOpcode() == ISD::FSQRT;
    if (N->getOpcode() == ISD::FABS && VT == MVT::f64) {
      // f64 absolute value clears only the sign bit of the *high* half; the low
      // half is carried through.  (The f32 row is a hardware unary row.)
      SDLoc DL(N);
      SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
      SDValue Mask = CurDAG->getTargetConstant(0x7fffffffu, DL, MVT::i32);
      SDValue Lo =
          CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32, N->getOperand(0));
      SDValue Hi =
          CurDAG->getTargetExtractSubreg(sub1, DL, MVT::i32, N->getOperand(0));
      SDValue Ops[] = {Pred, Hi, Mask};
      SDValue NewHi = SDValue(
          CurDAG->getMachineNode(LGGPU::V_AND_IMM_B32, DL, MVT::i32, Ops), 0);
      ReplaceNode(N, buildF64Pair(CurDAG, DL, Lo, NewHi).getNode());
      return true;
    }
    if (IsFP && VT == MVT::f64) {
      // Unary f64 rows share a pair input and pair output. SQRT is an
      // approximation: never use it for a correctly rounded intrinsic.
      unsigned Op64 = 0;
      switch (N->getOpcode()) {
      case ISD::FCEIL:
        Op64 = LGGPU::V_CEIL_F64;
        break;
      case ISD::FFLOOR:
        Op64 = LGGPU::V_FLOOR_F64;
        break;
      case ISD::FTRUNC:
        Op64 = LGGPU::V_TRUNC_F64;
        break;
      case ISD::FROUNDEVEN:
        Op64 = LGGPU::V_RNDNE_F64;
        break;
      case ISD::FSQRT: {
        const SDNodeFlags F = N->getFlags();
        if (F.hasAllowReciprocal() && F.hasApproximateFuncs() &&
            F.hasNoNaNs() && F.hasNoInfs() && F.hasNoSignedZeros() &&
            F.hasAllowReassociation() && F.hasAllowContract() &&
            CurDAG->getDenormalMode(VT).Input == DenormalMode::IEEE)
          Op64 = LGGPU::V_SQRT_F64;
        break;
      }
      default:
        break;
      }
      if (!Op64)
        return false;
      SDLoc DL64(N);
      SDValue P64 = CurDAG->getRegister(LGGPU::P0, MVT::i32);
      SDValue M64 = CurDAG->getTargetConstant(0, DL64, MVT::i32);
      SDValue C64 = CurDAG->getTargetConstant(0, DL64, MVT::i32);
      SDValue Ops64[] = {P64, N->getOperand(0), M64, C64};
      ReplaceNode(N, CurDAG->getMachineNode(Op64, DL64, MVT::f64, Ops64));
      return true;
    }
    if (VT != (IsFP ? MVT::f32 : MVT::i32))
      return false;
    if ((N->getOpcode() == ISD::FEXP2 || N->getOpcode() == ISD::FLOG2) &&
        !N->getFlags().hasApproximateFuncs())
      return false;
    SDLoc DL(N);
    SDValue Src = N->getOperand(0);
    if (N->getOpcode() == ISD::ABS && VT == MVT::i32) {
      // This IR explicitly takes the absolute value after i32 subtraction.
      // Native signed ABSDIFF matches its wrapping semantics, including
      // INT_MIN when llvm.abs's poison flag is false.
      SDValue A, B;
      if (Src.getOpcode() == ISD::SUB) {
        A = Src.getOperand(0);
        B = Src.getOperand(1);
      } else if (Src.getOpcode() == ISD::ADD) {
        // LLVM canonicalizes x-C to x+(-C). Encode the original C bits.
        for (unsigned I = 0; I != 2; ++I)
          if (auto *K = dyn_cast<ConstantSDNode>(Src.getOperand(I))) {
            A = Src.getOperand(1 - I);
            B = CurDAG->getTargetConstant(
                uint32_t(0u - uint32_t(K->getZExtValue())), DL, MVT::i32);
            break;
          }
      }
      if (A && B) {
        if (isFirstLaneValue(A) && isFirstLaneValue(B)) {
          SDValue Ops[] = {A, B};
          ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_ABSDIFF_I32, DL,
                                                MVT::i32, Ops));
          return true;
        }
        auto *Literal = dyn_cast<ConstantSDNode>(B);
        SDValue Value = A;
        if (!Literal) {
          Literal = dyn_cast<ConstantSDNode>(A);
          Value = B;
        }
        if (Literal) {
          if (isFirstLaneValue(Value)) {
            // ABS after wrapping subtraction is the native signed operation.
            // Keep this separate from ABDS's full-magnitude expansion above.
            SDValue Ops[] = {
                Value, CurDAG->getTargetConstant(
                           uint32_t(Literal->getZExtValue()), DL, MVT::i32)};
            ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_ABSDIFF_IMM_I32, DL,
                                                  MVT::i32, Ops));
            return true;
          }
          SDValue Ops[] = {
              CurDAG->getRegister(LGGPU::P0, MVT::i32), Value,
              CurDAG->getTargetConstant(uint32_t(Literal->getZExtValue()), DL,
                                        MVT::i32)};
          ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_ABSDIFF_IMM_I32, DL,
                                                MVT::i32, Ops));
          return true;
        }
        SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                         A,
                         B,
                         CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
                         CurDAG->getTargetConstant(0, DL, MVT::i32),
                         CurDAG->getTargetConstant(0, DL, MVT::i32)};
        ReplaceNode(
            N, CurDAG->getMachineNode(LGGPU::V_ABSDIFF_I32, DL, MVT::i32, Ops));
        return true;
      }
    }
    unsigned Opcode = unaryOpToOpcode(N->getOpcode());
    if ((N->getOpcode() == ISD::CTPOP ||
         N->getOpcode() == ISD::CTLZ_ZERO_UNDEF ||
         N->getOpcode() == ISD::CTTZ_ZERO_UNDEF) &&
        Src.getOpcode() == ISD::XOR) {
      // Counting bits of ~x can use the zero-count, leading-one, or
      // trailing-one row directly.  Match only a complete i32 complement;
      // the LLVM zero-undef count form still excludes an all-ones input.
      auto *Mask = dyn_cast<ConstantSDNode>(Src.getOperand(1));
      if (Mask && Mask->getZExtValue() == 0xffffffffu) {
        Src = Src.getOperand(0);
        switch (N->getOpcode()) {
        case ISD::CTPOP:
          Opcode = LGGPU::V_BCNT0_U32;
          break;
        case ISD::CTLZ_ZERO_UNDEF:
          Opcode = LGGPU::V_CLO_U32;
          break;
        case ISD::CTTZ_ZERO_UNDEF:
          Opcode = LGGPU::V_CTO_U32;
          break;
        default:
          llvm_unreachable("count operation checked above");
        }
      }
    }
    if (VT == MVT::i32 && Opcode == LGGPU::V_CLZ_U32 &&
        Src.getOpcode() == ISD::XOR && Src.getNode()->hasOneUse()) {
      // a ^ (a >>s 31) is a for nonnegative inputs and ~a for negative
      // inputs. CLB counts that leading run, including the sign bit.
      // The zero-undef IR excludes a == 0 and a == -1; keep that domain.
      for (unsigned I = 0; I != 2; ++I) {
        SDValue Sign = Src.getOperand(I), A = Src.getOperand(1 - I);
        if (Sign.getOpcode() != ISD::SRA || !Sign.getNode()->hasOneUse() ||
            Sign.getOperand(0) != A)
          continue;
        auto *Count = dyn_cast<ConstantSDNode>(Sign.getOperand(1));
        if (Count && Count->getZExtValue() == 31) {
          Src = A;
          Opcode = LGGPU::V_CLB_U32;
          break;
        }
      }
    }
    if (VT == MVT::i32 && isFirstLaneValue(Src)) {
      // The complement match above has already removed ~x for zero-bit
      // counting. Only the listed native unary operations are scalar here;
      // keep ordinary varying inputs and other unary operations unchanged.
      unsigned ScalarOpcode = 0;
      switch (Opcode) {
      // ABS keeps the LLVM low-word result even for INT_MIN when its
      // intrinsic poison flag is false; KCD checks that boundary explicitly.
      case LGGPU::V_ABS_I32:
        ScalarOpcode = LGGPU::S_ABS_I32;
        break;
      case LGGPU::V_BFREV_B32:
        ScalarOpcode = LGGPU::S_BFREV_B32;
        break;
      case LGGPU::V_BCNT1_U32:
        ScalarOpcode = LGGPU::S_BCNT_1_B32;
        break;
      case LGGPU::V_BCNT0_U32:
        ScalarOpcode = LGGPU::S_BCNT_0_B32;
        break;
      // These DAG nodes have zero-undef semantics: no zero-input promise.
      case LGGPU::V_CLZ_U32:
        ScalarOpcode = LGGPU::S_CLZ_B32;
        break;
      case LGGPU::V_CTZ_U32:
        ScalarOpcode = LGGPU::S_CTZ_B32;
        break;
      // The earlier complete complement match exposes the original lane
      // value for one-bit runs, without emitting a separate scalar NOT.
      case LGGPU::V_CLO_U32:
        ScalarOpcode = LGGPU::S_CLO_B32;
        break;
      case LGGPU::V_CTO_U32:
        ScalarOpcode = LGGPU::S_CTO_B32;
        break;
      // The earlier sign-normalization match retains its original lane
      // input and zero-undef domain (neither zero nor all ones).
      case LGGPU::V_CLB_U32:
        ScalarOpcode = LGGPU::S_CLB_B32;
        break;
      default:
        break;
      }
      if (ScalarOpcode) {
        SDValue ScalarOps[] = {Src};
        ReplaceNode(N, CurDAG->getMachineNode(ScalarOpcode, DL, VT, ScalarOps));
        return true;
      }
    }
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), Src,
                     CurDAG->getTargetConstant(0, DL, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, VT, Ops));
    return true;
  }

  case ISD::FSHR: {
    // `llvm.fshr.i32(a, b, s)` concatenates a:b and shifts right by s; the
    // catalogue's `v_bitalign_b32(lo, hi, n)` is `((hi << 32) | lo) >> (n &
    // 31)` (ISA oracle, cases 0/1/4).  So a is the high half, b the low half,
    // and the count passes straight through -- the masked count is the row's
    // own behaviour, not something the selector reproduces.
    if (N->getValueType(0) != MVT::i32)
      return false;
    SDLoc DL(N);
    SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
    SDValue Mod2 = CurDAG->getTargetConstant(0, DL, MVT::i32);
    SDValue Clmp1 = CurDAG->getTargetConstant(0, DL, MVT::i32);
    SDValue Count = N->getOperand(2);
    unsigned Opcode = LGGPU::V_BITALIGN_B32;
    // A wrapped i32 byte count times eight has exactly the same modulo-32
    // shift as BYTEALIGN's (byte_count & 3) * 8. Keep the original count;
    // passing the shifted bit count would incorrectly apply the scale twice.
    if (Count.getOpcode() == ISD::SHL && Count.getNode()->hasOneUse())
      if (auto *Scale = dyn_cast<ConstantSDNode>(Count.getOperand(1)))
        if (Scale->getZExtValue() == 3) {
          Count = Count.getOperand(0);
          Opcode = LGGPU::V_BYTEALIGN_B32;
        }
    SDValue Ops[] = {Pred, N->getOperand(1), N->getOperand(0), Count, Mod2,
                     Clmp1};
    SDNode *Res = CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops);
    ReplaceNode(N, Res);
    return true;
  }

  case ISD::FFREXP: {
    // `llvm.frexp` arrives as a two-result node: result 0 is the
    // normalised mantissa (f32/f64), result 1 the signed exponent (i32). The
    // catalogue has one row per component and neither result needs a
    // conversion, so both rows are emitted and each result is replaced
    // separately -- `ReplaceNode` only handles single-result nodes.
    EVT MantVT = N->getValueType(0);
    if ((MantVT != MVT::f32 && MantVT != MVT::f64) ||
        N->getValueType(1) != MVT::i32)
      return false;
    const bool F64 = MantVT == MVT::f64;
    SDLoc DL(N);
    SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
    SDValue Mod2 = CurDAG->getTargetConstant(0, DL, MVT::i32);
    SDValue Clmp1 = CurDAG->getTargetConstant(0, DL, MVT::i32);
    SDValue Ops[] = {Pred, N->getOperand(0), Mod2, Clmp1};
    SDValue Mant = SDValue(CurDAG->getMachineNode(F64 ? LGGPU::V_FREXP_MANT_F64
                                                      : LGGPU::V_FREXP_MANT_F32,
                                                  DL, MantVT, Ops),
                           0);
    SDValue Exp =
        SDValue(CurDAG->getMachineNode(F64 ? LGGPU::V_FREXP_EXP_I32_F64
                                           : LGGPU::V_FREXP_EXP_I32_F32,
                                       DL, MVT::i32, Ops),
                0);
    CurDAG->ReplaceAllUsesOfValueWith(SDValue(N, 0), Mant);
    CurDAG->ReplaceAllUsesOfValueWith(SDValue(N, 1), Exp);
    CurDAG->RemoveDeadNode(N);
    return true;
  }

  case ISD::BITCAST: {
    // f64 <-> i64 shares the even-based pair, so the cast is a register copy.
    // A plain use replacement would have to change the value type; a COPY keeps
    // the class (and the allocator coalesces it away).
    // f32 <-> i32 also shares one full VGPR: preserve the representation,
    // including NaN payloads, instead of selecting a numeric conversion.
    // half <-> i16 uses the same rule in one VGPR. The high 16 physical bits
    // are unspecified; ZERO_EXTEND above clears them when an i32 is needed.
    EVT From = N->getOperand(0).getValueType();
    EVT To = N->getValueType(0);
    if (!((From == MVT::f64 && To == MVT::i64) ||
          (From == MVT::i64 && To == MVT::f64) ||
          (From == MVT::f32 && To == MVT::i32) ||
          (From == MVT::i32 && To == MVT::f32) ||
          (From == MVT::f16 && To == MVT::i16) ||
          (From == MVT::i16 && To == MVT::f16) ||
          // The 128-bit row is one VGPR128 whichever element type it is spelled
          // with, so v4f32 <-> v4i32 is the same register copy.  Without this
          // the cast is unselectable, which is what a kernel that loads an int4
          // and uses it as float4 hits.
          (From == MVT::v2f32 && To == MVT::v2i32) ||
          (From == MVT::v2i32 && To == MVT::v2f32) ||
          (From == MVT::v2i32 && To == MVT::i64) ||
          (From == MVT::i64 && To == MVT::v2i32) ||
          (From == MVT::v2f32 && To == MVT::f64) ||
          (From == MVT::f64 && To == MVT::v2f32) ||
          (From == MVT::v4f32 && To == MVT::v4i32) ||
          (From == MVT::v4i32 && To == MVT::v4f32)))
      return false;
    SDLoc DL(N);
    SDValue Ops[] = {N->getOperand(0)};
    ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::COPY, DL, To, Ops));
    return true;
  }

  case ISD::FNEG: {
    // Sign-bit work.  f32 is one bit operation on the value itself; f64 keeps
    // the low half and touches only the *high* half of the pair, where the sign
    // and exponent live (the same "both halves" shape as the i64 logic ops).
    const bool Neg = N->getOpcode() == ISD::FNEG;
    EVT VT = N->getValueType(0);
    SDLoc DL(N);
    SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
    SDValue Mask = CurDAG->getTargetConstant(Neg ? 0x80000000u : 0x7fffffffu,
                                             DL, MVT::i32);
    const unsigned Op = Neg ? LGGPU::V_XOR_IMM_B32 : LGGPU::V_AND_IMM_B32;
    if (VT == MVT::f32) {
      SDValue Ops[] = {Pred, N->getOperand(0), Mask};
      ReplaceNode(N, CurDAG->getMachineNode(Op, DL, MVT::f32, Ops));
      return true;
    }
    if (VT != MVT::f64)
      return false;
    SDValue Lo =
        CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32, N->getOperand(0));
    SDValue Hi =
        CurDAG->getTargetExtractSubreg(sub1, DL, MVT::i32, N->getOperand(0));
    SDValue Ops[] = {Pred, Hi, Mask};
    SDValue NewHi = SDValue(CurDAG->getMachineNode(Op, DL, MVT::i32, Ops), 0);
    ReplaceNode(N, buildF64Pair(CurDAG, DL, Lo, NewHi).getNode());
    return true;
  }

  case ISD::FPTRUNC_ROUND: {
    // Pack the rounded source into the low half and +0 into the high half.
    // The result type is half; later bitcasts/widening use only its low bits.
    // Do not route ordinary FP_ROUND here: it rounds to nearest, not zero.
    auto *Mode = dyn_cast<ConstantSDNode>(N->getOperand(1));
    if (N->getValueType(0) != MVT::f16 ||
        N->getOperand(0).getValueType() != MVT::f32 || !Mode ||
        Mode->getZExtValue() != unsigned(RoundingMode::TowardZero) ||
        !N->getFlags().hasNoNaNs() || !N->getFlags().hasNoInfs())
      return false;
    SDLoc DL(N);
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(0),
                     CurDAG->getTargetConstant(0, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_PACK_IMM_F16RTZ_F32, DL,
                                          MVT::f16, Ops));
    return true;
  }

  case ISD::FP_EXTEND:
  case ISD::FP_ROUND: {
    // Widening and narrowing between the three floating-point widths.  `fpext`
    // f32->f64 reads one register and writes a pair (`v_fcvt_f64_f32`), and
    // `fptrunc` is the other way round (`v_fcvt_f32_f64`); half <-> float is
    // the same shape at one register (`v_fcvt_f32_f16` widens, `v_fcvt_f16_f32`
    // narrows, with the half value in the low 16 bits either way).  Narrowing
    // rounds; widening is exact.
    const bool Extend = N->getOpcode() == ISD::FP_EXTEND;
    EVT DstVT = N->getValueType(0);
    EVT SrcVT = N->getOperand(0).getValueType();
    unsigned Opcode = 0;
    if (Extend && DstVT == MVT::f64 && SrcVT == MVT::f32)
      Opcode = LGGPU::V_FCVT_F64_F32;
    else if (Extend && DstVT == MVT::f32 && SrcVT == MVT::f16)
      Opcode = LGGPU::V_FCVT_F32_F16;
    else if (!Extend && DstVT == MVT::f32 && SrcVT == MVT::f64)
      Opcode = LGGPU::V_FCVT_F32_F64;
    else if (!Extend && DstVT == MVT::f16 && SrcVT == MVT::f32)
      Opcode = LGGPU::V_FCVT_F16_F32;
    if (!Opcode)
      return false;
    SDLoc DL(N);
    SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
    SDValue Mod2 = CurDAG->getTargetConstant(0, DL, MVT::i32);
    SDValue Clmp1 = CurDAG->getTargetConstant(0, DL, MVT::i32);
    SDValue Ops[] = {Pred, N->getOperand(0), Mod2, Clmp1};
    ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, DstVT, Ops));
    return true;
  }

  default:
    return false;
  }
}

// Moved out of Select(): immediate materialisation.  There is no 64-bit
// immediate load, so a 64-bit value is two halves joined by REG_SEQUENCE; the
// 32-bit form must carry the node type so an i8/i16 constant is not widened.
bool LGGPUDAGToDAGISel::selectConstantFP(SDNode *N) {
  // Materialize FP constant bits into a VGPR.
  // Output VT must be f32 to match the ConstantFP node's value type
  // (VGPR register class accepts both i32 and f32).
  SDLoc DL(N);
  APFloat Val = cast<ConstantFPSDNode>(N)->getValueAPF();
  SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
  if (N->getValueType(0) == MVT::f64) {
    // Same shape as the i64 constant: no 64-bit immediate load exists, so
    // both halves are materialised and joined with REG_SEQUENCE.  The pair
    // operand class of the consuming row is what keeps them adjacent.
    uint64_t Bits64 = Val.bitcastToAPInt().getZExtValue();
    SDValue LoImm = CurDAG->getTargetConstant(uint32_t(Bits64), DL, MVT::i32);
    SDValue HiImm =
        CurDAG->getTargetConstant(uint32_t(Bits64 >> 32), DL, MVT::i32);
    SDNode *Lo = CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, MVT::i32,
                                        {Pred, LoImm});
    SDNode *Hi = CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, MVT::i32,
                                        {Pred, HiImm});
    SDValue SeqOps[] = {
        CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
        SDValue(Lo, 0), CurDAG->getTargetConstant(sub0, DL, MVT::i32),
        SDValue(Hi, 0), CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                          MVT::f64, SeqOps));
    return true;
  }
  uint32_t Bits = Val.bitcastToAPInt().getZExtValue();
  SDValue Imm = CurDAG->getTargetConstant(Bits, DL, MVT::i32);
  SDValue Ops[] = {Pred, Imm};
  SDNode *Res = CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, MVT::f32, Ops);
  ReplaceNode(N, Res);
  return true;
  return true;
}

bool LGGPUDAGToDAGISel::selectConstant(SDNode *N) {
  SDLoc DL(N);
  EVT VT = N->getValueType(0);
  int64_t Val = cast<ConstantSDNode>(N)->getSExtValue();
  SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
  if (VT == MVT::i64) {
    // The catalogue has no 64-bit immediate load, so materialise both halves
    // and join them with REG_SEQUENCE.  Both nodes must carry the right type:
    // returning an i32-typed V_MOV_IMM_B32 for an i64 constant leaves a
    // type mismatch that aborts in ReplaceAllUsesWith ("Cannot use this
    // version of ReplaceAllUsesWith!") rather than reporting anything useful.
    SDValue LoImm = CurDAG->getTargetConstant(uint32_t(Val), DL, MVT::i32);
    SDValue HiImm =
        CurDAG->getTargetConstant(uint32_t(uint64_t(Val) >> 32), DL, MVT::i32);
    SDNode *Lo = CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, MVT::i32,
                                        {Pred, LoImm});
    SDNode *Hi = CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, MVT::i32,
                                        {Pred, HiImm});
    SDValue SeqOps[] = {
        CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
        SDValue(Lo, 0), CurDAG->getTargetConstant(sub0, DL, MVT::i32),
        SDValue(Hi, 0), CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
    SDNode *Pair = CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                          MVT::i64, SeqOps);
    ReplaceNode(N, Pair);
    return true;
  }
  // Mask to 32 bits.  `Val` is the *sign-extended* value, and a negative one
  // does not fit a 32-bit APInt, so `ret i32 -5` used to abort the compiler in
  // an APInt assertion rather than emit anything.  Two's complement is what the
  // instruction takes.
  SDValue Imm =
      CurDAG->getTargetConstant(uint32_t(uint64_t(Val)), DL, MVT::i32);
  SDValue Ops[] = {Pred, Imm};
  // The result type must match the constant node. An i8/i16 value lives in
  // the low half of a 32-bit register, so the same immediate row defines it;
  // returning an i32-typed node instead aborts in ReplaceAllUsesWith.
  SDNode *Res = CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, VT, Ops);
  ReplaceNode(N, Res);
  return true;
  return true;
}
