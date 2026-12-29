//===-- LGGPUISelDAGALU.cpp - Arithmetic row selection --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The arithmetic rows and the dispatch that chooses between them.
// selectBinaryALU used to be a 1210-line function; it is now a list of calls,
// one per shape family, and every family is defined here next to the dispatch
// that names it:
//
//   immediate forms   scalar, integer, float source, high-multiply, min/max
//   shifts            immediate shift, reverse immediate shift
//   bit manipulation  bit select, bitset, mask construct, BFE narrow, byte
//   replace packing           packed half-or, mul24, dot4, mad families narrow
//   binary, complemented, reverse sub, complement forms three-source median of
//   three, min/max, fract, sub family
//
// Each row states the IR shape it accepts and the operand order it produces.
// The helper tables these rows share live in LGGPUISelDAGConvert.cpp or in
// LGGPUISelDAGCommon.h; the ones a single row needs are defined below it.
//
//===----------------------------------------------------------------------===//

#include "LGGPU.h"
#include "LGGPUISelDAGCommon.h"
#include "LGGPUISelDAGToDAG.h"
#include "llvm/CodeGen/SelectionDAG.h"
#include "llvm/CodeGen/TargetOpcodes.h"
#include "llvm/IR/IntrinsicsLGGPU.h"

using namespace llvm;

bool LGGPUDAGToDAGISel::selectF32ImmediateALU(SDNode *N) {
  if (N->getValueType(0) != MVT::f32)
    return false;
  auto *Literal = dyn_cast<ConstantFPSDNode>(N->getOperand(1));
  if (!Literal)
    return false;
  unsigned Opcode = 0;
  switch (N->getOpcode()) {
  case ISD::FADD:
    Opcode = LGGPU::V_ADD_IMM_F32;
    break;
  case ISD::FMUL:
    Opcode = permitsLegacyF32(CurDAG, N) ? LGGPU::V_MUL_LEGACY_IMM_F32
                                         : LGGPU::V_MUL_IMM_F32;
    break;
  default:
    break;
  }
  APInt Bits = Literal->getValueAPF().bitcastToAPInt();
  // FSub against a literal becomes FAdd with its negated value in
  // DAGCombine. With nnan nsz, recover the direct subtraction row
  // from a negative addend. Flip only the sign bit of the literal;
  // this leaves every magnitude bit and the source direction intact.
  if (N->getOpcode() == ISD::FADD && Bits.getBitWidth() == 32 && Bits[31] &&
      N->getFlags().hasNoNaNs() && N->getFlags().hasNoSignedZeros()) {
    Opcode = LGGPU::V_SUB_IMM_F32;
    Bits.flipBit(31);
  }
  if (!Opcode || Bits.getBitWidth() != 32)
    return false;
  SDLoc DL(N);
  SDValue Ops[] = {
      CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(0),
      CurDAG->getTargetConstant(uint32_t(Bits.getZExtValue()), DL, MVT::i32)};
  ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, MVT::f32, Ops));
  return true;
}

// The plain register row: V_OP p0, src0, src1, [vcc], mod2, clmp1.  The
// reverse f32 subtraction row and the unsigned `nuw` multiply row choose their
// opcode here; everything else is binOpToOpcode.  All four min/max rows use
// the same operand shape as the basic i32 ALU rows, so the operand list is
// built once.
bool LGGPUDAGToDAGISel::selectGenericBinaryRow(SDNode *N) {
  EVT VT = N->getValueType(0);
  unsigned Opcode = binOpToOpcode(N->getOpcode());
  if (VT == MVT::f32 && N->getOpcode() == ISD::FMUL &&
      permitsLegacyF32(CurDAG, N))
    Opcode = LGGPU::V_MUL_LEGACY_F32;
  if (Opcode == 0)
    return false;
  // Both subtraction rows compute left-right when their register sources
  // are placed in the right order.  The reverse row computes GK-GJ, so
  // swap the machine sources below.  `nnan nsz` gives this otherwise
  // equivalent row a deliberate, readable IR entry point; ordinary fsub
  // stays on the regular row.  KCD tests the direction with unequal finite
  // operands, while the row-name check proves which encoding was used.
  const bool ReverseF32Sub = N->getOpcode() == ISD::FSUB && VT == MVT::f32 &&
                             N->getFlags().hasNoNaNs() &&
                             N->getFlags().hasNoSignedZeros();
  if (ReverseF32Sub)
    Opcode = LGGPU::V_SUBREV_F32;
  // Low 32 product bits do not depend on signedness.  Keep ordinary `mul`
  // on the signed row, and use the unsigned row when IR promises `nuw`.
  // This gives the two ISA rows distinct, readable IR entry points without
  // claiming that a low-word result alone can distinguish their semantics.
  if (N->getOpcode() == ISD::MUL && VT == MVT::i32 &&
      N->getFlags().hasNoUnsignedWrap())
    Opcode = LGGPU::V_MUL_U32;
  SDLoc DL(N);
  // Binary op: dst = op src0, src1.  All four min/max rows use the same
  // PJ2/GJ11/GK11/VD8/modifier operand shape as the basic i32 ALU rows.
  // The .td operand lists now declare all operands matching rules.json:
  //   outs: VD8 (dest VGPR)
  //   ins:  PJ2 (pred), GJ11 (src0), GK11 (src1), [RD8 (vcc)], mod2, clmp1
  // We must provide ALL operands so InstrEmitter's count matches.
  // Defaults: pred=P0 (entry lane gate), vcc=ZERO (discard), modifiers=0.
  // getMachineNode args after DL+VT are the explicit input operands;
  // the output (VD8) is implicit via VT.
  SDValue Src0 = N->getOperand(0);
  SDValue Src1 = N->getOperand(1);
  if (ReverseF32Sub)
    std::swap(Src0, Src1);
  // PJ2 uses P0, the function's initial active-lane gate.
  SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
  // Vcc register (RD8): ZERO = "no vcc output" (value encodes as 102).
  SDValue Vcc = CurDAG->getRegister(LGGPU::ZERO, MVT::i32);
  // Modifier immediates: 0 = omitted
  SDValue Mod2 = CurDAG->getTargetConstant(0, DL, MVT::i32);
  SDValue Clmp1 = CurDAG->getTargetConstant(0, DL, MVT::i32);

  // Determine if this instruction has a Vcc operand (7 rules vs 6).
  // Instructions with carry (add_i32, sub_i32, add_u32, etc.) have RD8/Vcc.
  bool HasVcc = (N->getOpcode() == ISD::ADD || N->getOpcode() == ISD::SUB);

  SmallVector<SDValue, 8> Ops;
  Ops.push_back(Pred); // PJ2 (Predicate2)
  Ops.push_back(Src0); // GJ11 (GeneralSource11)
  Ops.push_back(Src1); // GK11 (GeneralSource11)
  if (HasVcc)
    Ops.push_back(Vcc); // RD8 (Vcc8)
  Ops.push_back(Mod2);  // M.mod2 (Modifier)
  Ops.push_back(Clmp1); // M.clmp1 (Modifier)

  SDNode *Res = CurDAG->getMachineNode(Opcode, DL, VT, Ops);
  ReplaceNode(N, Res);
  return true;
}

bool LGGPUDAGToDAGISel::selectNarrowBinaryALU(SDNode *N) {
  // A 16-bit add/sub/mul/logic result is the low half of the 32-bit
  // result, whatever the unused high half of each operand holds: the same
  // VGPR row computes it. The DAG combiner re-narrows arithmetic after
  // operation legalization (`trunc (add (zext i8), C)` becomes an i16 add),
  // so this shape still reaches the selector even though the IR pass
  // promotes narrow arithmetic and the operation actions promote it again
  // (clpeak's char kernel, 2026-11-01). Widen both operands with copies
  // (same register class, so they coalesce) and copy the low half back.
  if (N->getValueType(0) == MVT::i16) {
    unsigned Opc = binOpToOpcode(N->getOpcode());
    switch (N->getOpcode()) {
    case ISD::ADD:
    case ISD::SUB:
    case ISD::MUL:
    case ISD::AND:
    case ISD::OR:
    case ISD::XOR:
    // Shifts use the same widening: the 32-bit row shifts the widened value and
    // the low half is the narrow result.  An amount at or past the narrow width
    // is poison in IR, so no masking is needed here.  Without these the
    // selector aborted on a re-narrowed shift ("Cannot select: i16 = shl").
    case ISD::SHL:
    case ISD::SRL:
    case ISD::SRA:
    case ISD::ROTR:
      if (Opc) {
        SDLoc DL(N);
        auto Widen = [&](SDValue V) {
          return SDValue(
              CurDAG->getMachineNode(TargetOpcode::COPY, DL, MVT::i32, V), 0);
        };
        SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
        SDValue Mod2 = CurDAG->getTargetConstant(0, DL, MVT::i32);
        SDValue Clmp1 = CurDAG->getTargetConstant(0, DL, MVT::i32);
        SDValue Wide;
        // ADD/SUB also define the carry register; the other rows do not.
        if (N->getOpcode() == ISD::ADD || N->getOpcode() == ISD::SUB) {
          SDValue Ops[] = {Pred,
                           Widen(N->getOperand(0)),
                           Widen(N->getOperand(1)),
                           CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
                           Mod2,
                           Clmp1};
          Wide = SDValue(CurDAG->getMachineNode(Opc, DL, MVT::i32, Ops), 0);
        } else {
          SDValue Ops[] = {Pred, Widen(N->getOperand(0)),
                           Widen(N->getOperand(1)), Mod2, Clmp1};
          Wide = SDValue(CurDAG->getMachineNode(Opc, DL, MVT::i32, Ops), 0);
        }
        ReplaceNode(
            N, CurDAG->getMachineNode(TargetOpcode::COPY, DL, MVT::i16, Wide));
        return true;
      }
      break;
    default:
      break;
    }
  }
  return false;
}

// AND/OR with one completely complemented source select ANDN1/ORN1 (complement
// written first) or ANDN2/ORN2 (written second).  The written position decides
// the row; both original values must be explicit first-active-lane reads.
bool LGGPUDAGToDAGISel::selectComplementedALU(SDNode *N) {
  EVT VT = N->getValueType(0);
  if (VT != MVT::i32 ||
      (N->getOpcode() != ISD::AND && N->getOpcode() != ISD::OR))
    return false;
  for (unsigned I = 0; I != 2; ++I) {
    SDValue Complement = N->getOperand(I);
    SDValue Other = N->getOperand(1 - I);
    if (Complement.getOpcode() != ISD::XOR)
      continue;
    auto *Mask = dyn_cast<ConstantSDNode>(Complement.getOperand(1));
    SDValue Original = Complement.getOperand(0);
    if (!Mask || Mask->getZExtValue() != 0xffffffffu ||
        !isFirstLaneValue(Original) || !isFirstLaneValue(Other))
      continue;
    unsigned Opcode;
    SDValue Ops[2];
    if (I == 0) {
      // ~a & b keeps a in native source one.
      Opcode =
          N->getOpcode() == ISD::AND ? LGGPU::S_ANDN1_B32 : LGGPU::S_ORN1_B32;
      Ops[0] = Original;
      Ops[1] = Other;
    } else {
      // a & ~b keeps the complement's original in native source two.
      Opcode =
          N->getOpcode() == ISD::AND ? LGGPU::S_ANDN2_B32 : LGGPU::S_ORN2_B32;
      Ops[0] = Other;
      Ops[1] = Original;
    }
    ReplaceNode(N, CurDAG->getMachineNode(Opcode, SDLoc(N), MVT::i32, Ops));
    return true;
  }
  return false;
}

// AND/OR that read one uniform base and a shifted-bit mask select the native
// bitset rows; the hidden old-value operand is the destination.
bool LGGPUDAGToDAGISel::selectBitsetALU(SDNode *N) {
  EVT VT = N->getValueType(0);
  if (VT != MVT::i32 ||
      (N->getOpcode() != ISD::AND && N->getOpcode() != ISD::OR))
    return false;
  // Bitset reads its old destination and takes a separate bit index.
  // Match exactly one shifted bit (or its full complement for clearing),
  // with two explicit first-lane values. LLVM counts >=32 are poison.
  for (unsigned I = 0; I != 2; ++I) {
    SDValue Base = N->getOperand(I), Mask = N->getOperand(1 - I);
    if (!isFirstLaneValue(Base))
      continue;
    if (N->getOpcode() == ISD::AND) {
      // DAGCombine may rotate the constant ~1 instead of complementing
      // a shifted one. Both forms clear exactly the selected bit.
      if (Mask.getOpcode() == ISD::ROTL) {
        auto *Bits = dyn_cast<ConstantSDNode>(Mask.getOperand(0));
        SDValue Index = Mask.getOperand(1);
        if (Bits && Bits->getZExtValue() == 0xfffffffeu &&
            isFirstLaneValue(Index)) {
          SDValue Ops[] = {Index, Base};
          ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_BITSET0_B32, SDLoc(N),
                                                MVT::i32, Ops));
          return true;
        }
        continue;
      }
      if (Mask.getOpcode() != ISD::XOR)
        continue;
      auto *All = dyn_cast<ConstantSDNode>(Mask.getOperand(1));
      if (!All || !All->isAllOnes())
        continue;
      Mask = Mask.getOperand(0);
    }
    if (Mask.getOpcode() != ISD::SHL || !isFirstLaneValue(Mask.getOperand(1)))
      continue;
    auto *One = dyn_cast<ConstantSDNode>(Mask.getOperand(0));
    if (!One || One->getZExtValue() != 1)
      continue;
    // The hidden old-value operand is tied to RD8 by TableGen. Register
    // allocation therefore initializes the destination from Base before
    // modifying it; MC lowering removes only the redundant tied operand.
    SDValue Ops[] = {Mask.getOperand(1), Base};
    unsigned Opcode = N->getOpcode() == ISD::AND ? LGGPU::S_BITSET0_B32
                                                 : LGGPU::S_BITSET1_B32;
    ReplaceNode(N, CurDAG->getMachineNode(Opcode, SDLoc(N), MVT::i32, Ops));
    return true;
  }
  return false;
}

// A scalar logic expression with one constant side stays in the scalar domain
// and uses the immediate row.  Without this a first-lane value plus a literal
// falls to the vector immediate row and pays a scalar-to-vector copy.  Only an
// explicit first-active-lane value is eligible.  A complete complement of that
// value uses ANDN1/ORN1 for a positive literal or NAND/NOR for a negative
// literal.  Otherwise the literal's sign bit picks between the plain and the
// complemented-immediate native row, mirroring the vector XOR/XNOR tie-break,
// so both native rows get their own IR shape and their own witness.
// `xor x,-1` stays with the NOT rule below.
bool LGGPUDAGToDAGISel::selectImmediateLogicALU(SDNode *N) {
  EVT VT = N->getValueType(0);
  if (VT != MVT::i32 ||
      (N->getOpcode() != ISD::AND && N->getOpcode() != ISD::OR &&
       N->getOpcode() != ISD::XOR))
    return false;
  auto *Imm = dyn_cast<ConstantSDNode>(N->getOperand(1));
  unsigned ImmIndex = 1;
  if (!Imm) {
    Imm = dyn_cast<ConstantSDNode>(N->getOperand(0));
    ImmIndex = 0;
  }
  SDValue Value = N->getOperand(1 - ImmIndex);
  if (!Imm || isa<ConstantSDNode>(Value))
    return false;
  const uint32_t K = uint32_t(Imm->getZExtValue());
  unsigned Opcode = 0;
  uint32_t Encoded = K;
  SDValue Base = Value;
  auto *Mask = Value.getOpcode() == ISD::XOR
                   ? dyn_cast<ConstantSDNode>(Value.getOperand(1))
                   : nullptr;
  if (Mask && N->getOpcode() != ISD::XOR &&
      Mask->getZExtValue() == 0xffffffffu &&
      isFirstLaneValue(Value.getOperand(0))) {
    // Match a complete source complement before deciding between the
    // source-complement row and the equivalent result complement.  De Morgan
    // combines ~(x & C) to ~x | ~C (and likewise NOR).  For a negative
    // literal, encode its non-negative complement in NAND/NOR; positive
    // literals retain the complemented-source row.
    const bool ResultComplement = (K & 0x80000000u) != 0;
    if (ResultComplement) {
      Encoded = ~K;
      Opcode = N->getOpcode() == ISD::AND ? LGGPU::S_NOR_IMM_B32
                                          : LGGPU::S_NAND_IMM_B32;
    } else {
      Opcode = N->getOpcode() == ISD::AND ? LGGPU::S_ANDN1_IMM_B32
                                          : LGGPU::S_ORN1_IMM_B32;
    }
    Base = Value.getOperand(0);
  } else if (isFirstLaneValue(Value) &&
             !(N->getOpcode() == ISD::XOR && K == 0xffffffffu)) {
    const bool Complemented = (K & 0x80000000u) != 0;
    Encoded = Complemented ? ~K : K;
    if (N->getOpcode() == ISD::AND)
      Opcode = Complemented ? LGGPU::S_ANDN2_IMM_B32 : LGGPU::S_AND_IMM_B32;
    else if (N->getOpcode() == ISD::OR)
      Opcode = Complemented ? LGGPU::S_ORN2_IMM_B32 : LGGPU::S_OR_IMM_B32;
    else
      Opcode = Complemented ? LGGPU::S_XNOR_IMM_B32 : LGGPU::S_XOR_IMM_B32;
  }
  if (!Opcode)
    return false;
  SDLoc DL(N);
  SDValue Ops[] = {Base, CurDAG->getTargetConstant(Encoded, DL, MVT::i32)};
  ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops));
  return true;
}

// Reverse immediate shifts encode the value, not the count.  Only an explicit
// first-lane count permits scalar execution.  LLVM's defined i32 shift count
// range is 0..31; rotate counts are defined modulo 32.
bool LGGPUDAGToDAGISel::selectShiftImmediateALU(SDNode *N) {
  EVT VT = N->getValueType(0);
  if (VT != MVT::i32 ||
      (N->getOpcode() != ISD::SHL && N->getOpcode() != ISD::SRL &&
       N->getOpcode() != ISD::SRA && N->getOpcode() != ISD::ROTR))
    return false;
  auto *Value = dyn_cast<ConstantSDNode>(N->getOperand(0));
  SDValue Count = N->getOperand(1);
  if (!Value || !isFirstLaneValue(Count))
    return false;
  unsigned Opcode = N->getOpcode() == ISD::SHL   ? LGGPU::S_SLLREV_IMM_B32
                    : N->getOpcode() == ISD::SRL ? LGGPU::S_SRLREV_IMM_B32
                                                 : LGGPU::S_SRAREV_IMM_B32;
  if (N->getOpcode() == ISD::ROTR)
    Opcode = LGGPU::S_ROTRREV_IMM_B32;
  SDLoc DL(N);
  SDValue Ops[] = {Count, CurDAG->getTargetConstant(
                              uint32_t(Value->getZExtValue()), DL, MVT::i32)};
  ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops));
  return true;
}

// The three commutative-immediate rows: add, integer min/max, and multiply with
// a literal on either side.  They share one shape -- find the constant operand,
// require the other side to be an explicitly first-active-lane value, pick the
// row from the operation and its flags, and replace the node -- and they used
// to be ~60 lines of inline bodies in the middle of selectBinaryALU, between
// the shift row and the scalar-op table.  Extracted so selectBinaryALU reads as
// a dispatch table: one line per shape, in the same order as before.
bool LGGPUDAGToDAGISel::selectCommutativeImmediateALU(SDNode *N) {
  EVT VT = N->getValueType(0);
  if (VT != MVT::i32)
    return false;
  if (N->getOpcode() == ISD::ADD) {
    // ADD commutes. Keep an explicitly uniform value in SGPRs and encode
    // the literal as its exact 32-bit pattern; ordinary ADD wraps modulo
    // 2^32, including negative constants. SCC is an implicit definition.
    for (unsigned I = 0; I != 2; ++I) {
      auto *Imm = dyn_cast<ConstantSDNode>(N->getOperand(I));
      SDValue Value = N->getOperand(1 - I);
      if (!Imm || !isFirstLaneValue(Value))
        continue;
      SDLoc DL(N);
      // LLVM canonicalizes x-C to x+(-C). A negative addend can use
      // native subtraction of its modulo-2^32 magnitude, including INT_MIN.
      const uint32_t K = uint32_t(Imm->getZExtValue());
      const bool Subtract = (K & 0x80000000u) != 0;
      const uint32_t Encoded = Subtract ? uint32_t(0u - K) : K;
      // nsw names the signed value domain, even after x-C becomes x+(-C).
      // SCC remains only an implicit clobber; no overflow value is returned.
      const bool Signed = N->getFlags().hasNoSignedWrap();
      unsigned Opcode =
          Subtract ? (Signed ? LGGPU::S_SUB_IMM_I32 : LGGPU::S_SUB_IMM_U32)
                   : (Signed ? LGGPU::S_ADD_IMM_I32 : LGGPU::S_ADD_IMM_U32);
      SDValue Ops[] = {Value, CurDAG->getTargetConstant(Encoded, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops));
      return true;
    }
    return false;
  }
  if (N->getOpcode() == ISD::SMIN || N->getOpcode() == ISD::SMAX ||
      N->getOpcode() == ISD::UMIN || N->getOpcode() == ISD::UMAX) {
    // Integer min/max commute. Signedness belongs to the LLVM operation,
    // while the literal is encoded as its exact 32-bit pattern.
    for (unsigned I = 0; I != 2; ++I) {
      auto *Imm = dyn_cast<ConstantSDNode>(N->getOperand(I));
      SDValue Value = N->getOperand(1 - I);
      if (!Imm || !isFirstLaneValue(Value))
        continue;
      unsigned Opcode;
      switch (N->getOpcode()) {
      case ISD::SMIN:
        Opcode = LGGPU::S_MIN_IMM_I32;
        break;
      case ISD::SMAX:
        Opcode = LGGPU::S_MAX_IMM_I32;
        break;
      case ISD::UMIN:
        Opcode = LGGPU::S_MIN_IMM_U32;
        break;
      case ISD::UMAX:
        Opcode = LGGPU::S_MAX_IMM_U32;
        break;
      default:
        llvm_unreachable("integer min/max checked above");
      }
      SDLoc DL(N);
      SDValue Ops[] = {Value, CurDAG->getTargetConstant(
                                  uint32_t(Imm->getZExtValue()), DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops));
      return true;
    }
    return false;
  }
  if (N->getOpcode() == ISD::MUL || N->getOpcode() == ISD::MULHS ||
      N->getOpcode() == ISD::MULHU) {
    // Low multiplication wraps; nuw selects the unsigned row on its
    // defined domain. High multiplication instead preserves bits 63:32
    // of the signed/unsigned widened product. Keep negative literals as
    // exact two's-complement bits; the opcode supplies their signedness.
    for (unsigned I = 0; I != 2; ++I) {
      auto *Imm = dyn_cast<ConstantSDNode>(N->getOperand(I));
      SDValue Value = N->getOperand(1 - I);
      if (!Imm || !isFirstLaneValue(Value))
        continue;
      unsigned Opcode = N->getFlags().hasNoUnsignedWrap()
                            ? LGGPU::S_MUL_IMM_U32
                            : LGGPU::S_MUL_IMM_I32;
      if (N->getOpcode() == ISD::MULHS)
        Opcode = LGGPU::S_MUL_HI_IMM_I32;
      else if (N->getOpcode() == ISD::MULHU)
        Opcode = LGGPU::S_MUL_HI_IMM_U32;
      SDLoc DL(N);
      SDValue Ops[] = {Value, CurDAG->getTargetConstant(
                                  uint32_t(Imm->getZExtValue()), DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops));
      return true;
    }
    return false;
  }
  return false;
}

// `0 - x` and `K - x` on one uniform value: the negate row, or the native
// reverse-immediate form (register first, literal second, computes
// literal-register).  Both wrap modulo 2^32 and leave SCC implicit.
bool LGGPUDAGToDAGISel::selectReverseSubALU(SDNode *N) {
  EVT VT = N->getValueType(0);
  if (VT != MVT::i32 || N->getOpcode() != ISD::SUB)
    return false;
  auto *Imm = dyn_cast<ConstantSDNode>(N->getOperand(0));
  SDValue Value = N->getOperand(1);
  if (!Imm || !isFirstLaneValue(Value))
    return false;
  if (Imm->isZero()) {
    // Plain `0-x` wraps modulo 2^32, including INT_MIN. The dedicated
    // negate row takes only the explicit uniform value; SCC is implicit.
    SDValue Ops[] = {Value};
    ReplaceNode(
        N, CurDAG->getMachineNode(LGGPU::S_INEG_I32, SDLoc(N), MVT::i32, Ops));
    return true;
  }
  // The native reverse form takes register first, literal second,
  // and computes literal-register. Preserve the IR subtraction order.
  SDLoc DL(N);
  SDValue Ops[] = {Value, CurDAG->getTargetConstant(
                              uint32_t(Imm->getZExtValue()), DL, MVT::i32)};
  unsigned Opcode = N->getFlags().hasNoSignedWrap() ? LGGPU::S_SUBREV_IMM_I32
                                                    : LGGPU::S_SUBREV_IMM_U32;
  ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops));
  return true;
}

// i32 OR as a u16 pack: one half comes from `shl x, 16` (or a 16-bit-shifted
// literal) and the other from an expression that fits 16 bits, which the PACK
// row builds in one instruction.  Extracted from selectBinaryALU, where it was
// 144 lines between the narrowing rows and the MUL24 rows; the body is
// unchanged, including the commutative half swap and the constant-folding
// rejections (a literal with low bits set is not a high component).
bool LGGPUDAGToDAGISel::selectPackedHalfOr(SDNode *N) {
  if (N->getValueType(0) != MVT::i32 || N->getOpcode() != ISD::OR)
    return false;
  // OR is commutative; hardware sources are ordered low half, high half.
  for (unsigned I = 0; I != 2; ++I) {
    SDValue Hi = N->getOperand(I), Lo = N->getOperand(1 - I);
    auto *HighConstant = dyn_cast<ConstantSDNode>(Hi);
    SDValue HighValue;
    if (HighConstant) {
      // Constant folding has already formed the high half. A literal
      // with low bits set is not a separate high component.
      if (HighConstant->getZExtValue() & 0xffffu)
        continue;
    } else {
      if (Hi.getOpcode() != ISD::SHL || !Hi.getNode()->hasOneUse())
        continue;
      auto *Count = dyn_cast<ConstantSDNode>(Hi.getOperand(1));
      if (!Count || Count->getZExtValue() != 16)
        continue;
      HighValue = Hi.getOperand(0);
    }
    if (HighConstant) {
      SDValue A = normalized16Source(Lo);
      if (A) {
        // The IR constant is already a quantized high half. Recover a
        // normalized f32 representative, because PACK_IMM consumes float
        // bits rather than the integer field itself. Both integers are
        // exact in f32. Rounding H/65535 to f32 changes its scaled value
        // by less than 1/256, so nearest conversion returns H for every
        // H in [0,65535]. APFloat fixes the host-independent rounding mode.
        unsigned H = uint32_t(HighConstant->getZExtValue()) >> 16;
        APFloat Literal{float(H)};
        Literal.divide(APFloat(65535.0f), APFloat::rmNearestTiesToEven);
        SDLoc DL(N);
        SDValue Ops[] = {
            CurDAG->getRegister(LGGPU::P0, MVT::i32), A,
            CurDAG->getTargetConstant(Literal.bitcastToAPInt(), DL, MVT::i32)};
        ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_PACK_IMM_UNORM16_F32, DL,
                                              MVT::i32, Ops));
        return true;
      }
    } else {
      SDValue NormA = normalized16Source(Lo);
      SDValue NormB = normalized16Source(HighValue);
      if (NormA && NormB) {
        SDLoc DL(N);
        SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), NormA, NormB,
                         CurDAG->getTargetConstant(0, DL, MVT::i32),
                         CurDAG->getTargetConstant(0, DL, MVT::i32)};
        ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_PACK_UNORM16_F32, DL,
                                              MVT::i32, Ops));
        return true;
      }
      SDValue A = packedRTZSource(Lo, false);
      SDValue B = packedRTZSource(HighValue, true);
      if (A && B) {
        SDLoc DL(N);
        SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), A, B,
                         CurDAG->getTargetConstant(0, DL, MVT::i32),
                         CurDAG->getTargetConstant(0, DL, MVT::i32)};
        ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_PACK_F16RTZ_F32, DL,
                                              MVT::i32, Ops));
        return true;
      }
    }
    for (bool Signed : {false, true}) {
      SDValue LowValue = Lo;
      if (Signed) {
        // Clear sign extension before OR: a negative low half must
        // not force all bits of the high half to one.
        if (Lo.getOpcode() != ISD::AND || !Lo.getNode()->hasOneUse())
          continue;
        auto *Mask = dyn_cast<ConstantSDNode>(Lo.getOperand(1));
        if (!Mask || Mask->getZExtValue() != 0xffffu)
          continue;
        LowValue = Lo.getOperand(0);
      }
      if (Signed && HighConstant) {
        SDValue A = normalized16Source(LowValue, true);
        int32_t H = int16_t(uint32_t(HighConstant->getZExtValue()) >> 16);
        // SNORM saturates at -32767. The field -32768 has no normalized
        // representative, so it must remain an ordinary integer OR.
        if (A && H != -32768) {
          // H and 32767 are exact f32 integers. Nearest f32 division
          // changes the scaled representative by less than 1/256;
          // the native nearest conversion therefore recovers H.
          APFloat Literal{float(H)};
          Literal.divide(APFloat(32767.0f), APFloat::rmNearestTiesToEven);
          SDLoc DL(N);
          SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), A,
                           CurDAG->getTargetConstant(Literal.bitcastToAPInt(),
                                                     DL, MVT::i32)};
          ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_PACK_IMM_SNORM16_F32,
                                                DL, MVT::i32, Ops));
          return true;
        }
      }
      if (Signed && !HighConstant) {
        SDValue NormA = normalized16Source(LowValue, true);
        SDValue NormB = normalized16Source(HighValue, true);
        if (NormA && NormB) {
          // The low AND above prevents sign extension from overwriting
          // the high component. PACK produces the two fields directly.
          SDLoc DL(N);
          SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), NormA,
                           NormB, CurDAG->getTargetConstant(0, DL, MVT::i32),
                           CurDAG->getTargetConstant(0, DL, MVT::i32)};
          ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_PACK_SNORM16_F32, DL,
                                                MVT::i32, Ops));
          return true;
        }
      }
      SDValue A = saturatedInteger(LowValue, Signed, 16);
      if (!A)
        continue;
      SDLoc DL(N);
      if (HighConstant) {
        // Recover the component before the shift. Signed PACK must see
        // its sign-extended i32 value: 0xfffe means -2, not +65534.
        uint32_t Bits = uint32_t(HighConstant->getZExtValue()) >> 16;
        if (Signed && (Bits & 0x8000u))
          Bits |= 0xffff0000u;
        SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), A,
                         CurDAG->getTargetConstant(Bits, DL, MVT::i32)};
        ReplaceNode(N,
                    CurDAG->getMachineNode(Signed ? LGGPU::V_PACK_IMM_I16_I32
                                                  : LGGPU::V_PACK_IMM_U16_U32,
                                           DL, MVT::i32, Ops));
        return true;
      }
      SDValue B = saturatedInteger(HighValue, Signed, 16);
      if (!B)
        continue;
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), A, B,
                       CurDAG->getTargetConstant(0, DL, MVT::i32),
                       CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(Signed ? LGGPU::V_PACK_I16_I32
                                                   : LGGPU::V_PACK_U16_U32,
                                            DL, MVT::i32, Ops));
      return true;
    }
  }
  return false;
}

// `(a & mask) | (b & ~mask)`: one instruction either way, and which one depends
// on the mask.  Complementary half masks concatenate, so the row is BYTEPERM
// with a byte selector; any other complementary pair is BFI, whose first source
// is the mask and whose second and third supply the set and clear bits.  The
// masks must be complementary, otherwise folding the OR would invent bits that
// neither AND produces in the IR.
//
// Extracted from selectBinaryALU, where it sat between the MUL24 rows and the
// accumulate rows; the body is unchanged.
bool LGGPUDAGToDAGISel::selectBitSelectALU(SDNode *N) {
  if (N->getValueType(0) != MVT::i32)
    return false;
  auto emitBFI = [&](SDValue Mask, SDValue TrueVal, SDValue FalseVal) {
    SDLoc DL(N);
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                     Mask,
                     TrueVal,
                     FalseVal,
                     CurDAG->getTargetConstant(0, DL, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_BFI_B32, DL, MVT::i32, Ops));
  };
  // Canonical InstCombine form: b ^ ((a ^ b) & m) -> v_bfi_b32(m, a, b).
  if (N->getOpcode() == ISD::XOR) {
    for (int Side = 0; Side < 2; ++Side) {
      SDValue B = N->getOperand(Side);
      SDValue And = N->getOperand(1 - Side);
      if (And.getOpcode() != ISD::AND || !And.getNode()->hasOneUse())
        continue;
      for (int ASide = 0; ASide < 2; ++ASide) {
        SDValue Xor = And.getOperand(ASide);
        SDValue Mask = And.getOperand(1 - ASide);
        if (Xor.getOpcode() != ISD::XOR || !Xor.getNode()->hasOneUse())
          continue;
        if (Xor.getOperand(0) == B) {
          emitBFI(Mask, Xor.getOperand(1), B);
          return true;
        }
        if (Xor.getOperand(1) == B) {
          emitBFI(Mask, Xor.getOperand(0), B);
          return true;
        }
      }
    }
    return false;
  }
  if (N->getOpcode() != ISD::OR)
    return false;
  {
    // Bit selection: (a & mask) | (b & ~mask).  BFI's first source is
    // the mask, its second supplies the set bits, and its third supplies
    // the clear bits.  Require complementary masks; otherwise replacing
    // the OR would invent bits that neither AND produces in the IR.
    auto MaskedSource = [](SDValue Value, SDValue &Source,
                           const ConstantSDNode *&Mask) {
      if (Value.getOpcode() != ISD::AND || !Value.getNode()->hasOneUse())
        return false;
      Mask = dyn_cast<ConstantSDNode>(Value.getOperand(1));
      Source = Value.getOperand(0);
      if (!Mask) {
        Mask = dyn_cast<ConstantSDNode>(Value.getOperand(0));
        Source = Value.getOperand(1);
      }
      return Mask != nullptr;
    };
    SDValue A, B;
    const ConstantSDNode *MaskA = nullptr, *MaskB = nullptr;
    if (MaskedSource(N->getOperand(0), A, MaskA) &&
        MaskedSource(N->getOperand(1), B, MaskB) &&
        (uint32_t(MaskA->getZExtValue()) ^ uint32_t(MaskB->getZExtValue())) ==
            0xffffffffu) {
      SDLoc DL(N);
      if (MaskA->getZExtValue() == 0xffffu ||
          MaskB->getZExtValue() == 0xffffu) {
        // Concatenate the low half of one word with the high half of
        // the other. BYTEPERM selectors are bytes, not packed nibbles:
        // 0,1 come from the low source; 6,7 from the high source.
        bool LowA = MaskA->getZExtValue() == 0xffffu;
        SDValue SelectOps[] = {
            CurDAG->getRegister(LGGPU::P0, MVT::i32),
            CurDAG->getTargetConstant(0x07060100u, DL, MVT::i32)};
        SDValue Selector(CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL,
                                                MVT::i32, SelectOps),
                         0);
        SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                         LowA ? A : B,
                         LowA ? B : A,
                         Selector,
                         CurDAG->getTargetConstant(0, DL, MVT::i32),
                         CurDAG->getTargetConstant(0, DL, MVT::i32)};
        ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_BYTEPERM_B32, DL,
                                              MVT::i32, Ops));
        return true;
      }
      // Keep a normal DAG constant so register materialisation emits the
      // mask move.  BFI has three register sources and no IK32 field.
      emitBFI(CurDAG->getConstant(uint32_t(MaskA->getZExtValue()), DL, MVT::i32),
              A, B);
      return true;
    }
    // Variable-mask form: (a & m) | (b & ~m) -> v_bfi_b32(m, a, b).
    auto isBitNot = [](SDValue V, SDValue &Inner) {
      if (V.getOpcode() != ISD::XOR)
        return false;
      if (auto *C = dyn_cast<ConstantSDNode>(V.getOperand(1)))
        if (uint32_t(C->getZExtValue()) == 0xffffffffu) {
          Inner = V.getOperand(0);
          return true;
        }
      if (auto *C = dyn_cast<ConstantSDNode>(V.getOperand(0)))
        if (uint32_t(C->getZExtValue()) == 0xffffffffu) {
          Inner = V.getOperand(1);
          return true;
        }
      return false;
    };
    SDValue L = N->getOperand(0), R = N->getOperand(1);
    if (L.getOpcode() == ISD::AND && L.getNode()->hasOneUse() &&
        R.getOpcode() == ISD::AND && R.getNode()->hasOneUse()) {
      for (int Side = 0; Side < 2; ++Side) {
        SDValue PosAnd = Side == 0 ? L : R;
        SDValue NegAnd = Side == 0 ? R : L;
        for (int NS = 0; NS < 2; ++NS) {
          SDValue M;
          if (!isBitNot(NegAnd.getOperand(NS), M))
            continue;
          SDValue FalseVal = NegAnd.getOperand(1 - NS);
          if (PosAnd.getOperand(0) == M) {
            emitBFI(M, PosAnd.getOperand(1), FalseVal);
            return true;
          }
          if (PosAnd.getOperand(1) == M) {
            emitBFI(M, PosAnd.getOperand(0), FalseVal);
            return true;
          }
        }
      }
    }
  }
  return false;
}

// The scalar rows: an i32 operation whose two sources are both explicit
// first-active-lane results stays in SGPRs, because a single uniform input does
// not make a varying expression uniform -- the rule is kept local and visible
// rather than inferred from wave uniformity.  The descriptor supplies the
// implicit SCC definition and the return copies back to a VGPR; both sources
// stay in IR order, which matters for SUB.
//
// The signed/unsigned choice follows the IR promises and nothing else: MUL
// takes the unsigned row only under nuw, ADD/SUB take the signed row only under
// nsw, and plain wrapping IR keeps the unsigned spelling.  SCC is clobbered,
// not returned as an LLVM overflow result.
//
// Extracted from selectBinaryALU, where it sat between the shift-immediate row
// and the f64 block; body unchanged.
bool LGGPUDAGToDAGISel::selectScalarALU(SDNode *N) {
  if (N->getValueType(0) != MVT::i32)
    return false;
  // Scalar operations require two explicit first-active-lane results.
  // A single uniform input does not make a varying expression uniform.
  // Keep the rule local and visible instead of inferring wave uniformity.
  unsigned ScalarOpcode = 0;
  switch (N->getOpcode()) {
  case ISD::MUL:
    // Both native forms produce the low word. Use the unsigned row only
    // when LLVM's nuw promise is present, matching the vector rule below.
    ScalarOpcode =
        N->getFlags().hasNoUnsignedWrap() ? LGGPU::S_MUL_U32 : LGGPU::S_MUL_I32;
    break;
  case ISD::ADD:
    // Both rows agree on the low word. An explicit signed no-wrap promise
    // selects the signed row; plain wrapping IR keeps its existing row.
    // SCC is clobbered, not returned as an LLVM overflow result.
    ScalarOpcode =
        N->getFlags().hasNoSignedWrap() ? LGGPU::S_ADD_I32 : LGGPU::S_ADD_U32;
    break;
  case ISD::SUB:
    ScalarOpcode =
        N->getFlags().hasNoSignedWrap() ? LGGPU::S_SUB_I32 : LGGPU::S_SUB_U32;
    break;
  // AND retains its existing predicate-only destination contract.
  case ISD::OR:
    ScalarOpcode = LGGPU::S_OR_B32;
    break;
  case ISD::XOR:
    ScalarOpcode = LGGPU::S_XOR_B32;
    break;
  // LLVM defines i32 shifts only below 32; native masking agrees there.
  case ISD::SHL:
    ScalarOpcode = LGGPU::S_SLL_B32;
    break;
  case ISD::SRL:
    ScalarOpcode = LGGPU::S_SRL_B32;
    break;
  case ISD::SRA:
    ScalarOpcode = LGGPU::S_SRA_B32;
    break;
  case ISD::ROTR:
    ScalarOpcode = LGGPU::S_ROTR_B32;
    break;
  case ISD::MULHS:
    ScalarOpcode = LGGPU::S_MUL_HI_I32;
    break;
  case ISD::MULHU:
    ScalarOpcode = LGGPU::S_MUL_HI_U32;
    break;
  case ISD::SMIN:
    ScalarOpcode = LGGPU::S_MIN_I32;
    break;
  case ISD::SMAX:
    ScalarOpcode = LGGPU::S_MAX_I32;
    break;
  case ISD::UMIN:
    ScalarOpcode = LGGPU::S_MIN_U32;
    break;
  case ISD::UMAX:
    ScalarOpcode = LGGPU::S_MAX_U32;
    break;
  default:
    break;
  }
  if (ScalarOpcode && isFirstLaneValue(N->getOperand(0)) &&
      isFirstLaneValue(N->getOperand(1))) {
    // Preserve both sources in IR order (especially SUB). The descriptor
    // supplies the implicit SCC definition; the return copies back to VGPR.
    SDValue Ops[] = {N->getOperand(0), N->getOperand(1)};
    ReplaceNode(N,
                CurDAG->getMachineNode(ScalarOpcode, SDLoc(N), MVT::i32, Ops));
    return true;
  }
  return false;
}

// The general i32 immediate rows: one VGPR source and one full 32-bit literal.
// They have to stay after the NOT/XNOR patterns above, which give `xor x,-1` a
// more specific one-source meaning.
//
// ADD and SUB use only the unsigned rows, and the reason is a hardware
// counterexample rather than a spelling preference: on this part the signed
// `v_add_imm_i32` and `v_sub_imm_i32` do not write their result.  KCD readback
// left the destination at its input value for discriminating inputs, which
// matches why the ISA probe files both as observation-only and why neither
// appears in the vendor corpus.  The unsigned rows are the ones the vendor
// compiler actually emits, and a wrapping add is bit-identical either way; a
// negative ADD literal becomes unsigned SUB with its two's-complement negation.
//
// MUL does take the signed spelling under nsw, because nsw is a promise and not
// saturating arithmetic; signed ADD/SUB stay excluded by the counterexample
// above.
//
// Extracted from selectBinaryALU, where it sat after the high-multiply row;
// body unchanged.
bool LGGPUDAGToDAGISel::selectIntegerImmediateALU(SDNode *N) {
  if (N->getValueType(0) != MVT::i32)
    return false;
  {
    // The immediate rows all have the same simple shape: one VGPR source
    // and one full 32-bit literal.  Keep this after the NOT/XNOR patterns
    // above, which give `xor x,-1` a more specific one-source meaning.
    //
    // ADD/SUB use only unsigned immediate rows. On this part the
    // signed `v_add_imm_i32` and `v_sub_imm_i32` do not write their result:
    // KCD readback left the destination at its input value for discriminating
    // inputs, matching why the ISA probe files both as observation-only and
    // why neither appears in the vendor corpus.  The unsigned rows are the
    // ones the vendor compiler actually emits, and a wrapping add is
    // bit-identical either way. Negative ADD literals use unsigned SUB
    // with their two's-complement negation.
    auto *Literal = dyn_cast<ConstantSDNode>(N->getOperand(1));
    if (Literal) {
      unsigned Opcode = 0;
      uint32_t Imm = uint32_t(Literal->getZExtValue());
      switch (N->getOpcode()) {
      case ISD::ADD:
        // DAGCombine rewrites `sub x,7` into `add x,-7`.
        Opcode = LGGPU::V_ADD_IMM_U32;
        // Subtraction becomes ADD with a negative literal in DAGCombine.
        // Recover unsigned SUB using the negated literal. Wrapping low bits
        // are identical, including 0x80000000; no no-wrap flag is needed.
        if (Imm & 0x80000000u) {
          Opcode = LGGPU::V_SUB_IMM_U32;
          Imm = 0u - Imm;
        }
        break;
      case ISD::SUB:
        Opcode = LGGPU::V_ADD_IMM_U32;
        Imm = 0u - Imm;
        break;
      case ISD::MUL:
        // Both rows write the low product bits. Give signed no-wrap IR
        // the signed spelling; nsw is a promise, not saturating arithmetic.
        // Signed ADD/SUB remain excluded by their hardware counterexamples.
        Opcode = N->getFlags().hasNoSignedWrap() ? LGGPU::V_MUL_IMM_I32
                                                 : LGGPU::V_MUL_IMM_U32;
        break;
      case ISD::AND:
        Opcode = LGGPU::V_AND_IMM_B32;
        break;
      case ISD::OR:
        Opcode = LGGPU::V_OR_IMM_B32;
        break;
      case ISD::XOR:
        // DAGCombine folds ~(a xor C) into a xor ~C. A negative folded
        // literal can use XNOR with its complement: a xor K = ~(a xor ~K).
        // Positive literals retain XOR; the all-ones NOT case was handled
        // above. Both paths preserve every bit of the original expression.
        Opcode =
            (Imm & 0x80000000u) ? LGGPU::V_XNOR_IMM_B32 : LGGPU::V_XOR_IMM_B32;
        if (Imm & 0x80000000u)
          Imm = ~Imm;
        break;
      default:
        break;
      }
      if (Opcode) {
        SDLoc DL(N);
        SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                         N->getOperand(0),
                         CurDAG->getTargetConstant(Imm, DL, MVT::i32)};
        ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops));
        return true;
      }
    }
  }
  return false;
}

// High multiply against a literal: `v_mul_hi_imm_u32` / `_i32` keep the literal
// in IK32 like the other immediate rows, so the constant no longer needs a VGPR
// of its own.  That is the vendor's word for `mulhu(a, 5)` / `mulhs(a, 7)`
// (`v_mul_hi.imm.u32 p0, v0, v0, 0x5`).  Both ops are commutative, so a
// constant on either side is the literal -- the operand order is checked
// explicitly rather than relying on the constant-to-the-right canonicalisation
// -- and a negative literal keeps its two's-complement bits (`mulhs(a, -5)` ->
// IK32 0xfffffffb), which is what the vendor prints as `0xfffffffffffffffb`.
//
// Extracted from selectBinaryALU, where it sat between the min/max immediate
// row and the general immediate rows; body unchanged.
bool LGGPUDAGToDAGISel::selectHighMulImmediateALU(SDNode *N) {
  if (N->getValueType(0) != MVT::i32)
    return false;
  if (N->getOpcode() != ISD::MULHU && N->getOpcode() != ISD::MULHS)
    return false;
  {
    // High multiply against a literal: `v_mul_hi_imm_u32` / `_i32` keep the
    // literal in IK32 like the other immediate rows, so the constant no
    // longer needs a VGPR of its own.  That is the vendor's word for
    // `mulhu(a, 5)` / `mulhs(a, 7)` (`v_mul_hi.imm.u32 p0, v0, v0, 0x5`).
    // Both ops are commutative, so a constant on either side is the literal;
    // the operand order is checked explicitly rather than relying on the
    // constant-to-the-right canonicalisation.  A negative literal keeps its
    // two's-complement bits (`mulhs(a, -5)` -> IK32 0xfffffffb), which is what
    // the vendor prints as `0xfffffffffffffffb`.
    SDValue A = N->getOperand(0), B = N->getOperand(1);
    auto *Literal = dyn_cast<ConstantSDNode>(B);
    SDValue Src = A;
    if (!Literal) {
      Literal = dyn_cast<ConstantSDNode>(A);
      Src = B;
    }
    if (Literal && Literal->getValueType(0) == MVT::i32) {
      unsigned Opcode = N->getOpcode() == ISD::MULHU ? LGGPU::V_MUL_HI_IMM_U32
                                                     : LGGPU::V_MUL_HI_IMM_I32;
      SDLoc DL(N);
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), Src,
                       CurDAG->getTargetConstant(
                           uint32_t(Literal->getZExtValue()), DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops));
      return true;
    }
  }
  return false;
}

// min/max with one constant source: the literal lives in IK32 and the other
// source stays in a VGPR.  Min/max are symmetric, so the constant may be either
// operand.
//
// The strict float forms are admitted here and only with nnan+nsz, and the
// reason is a reachability fact rather than a preference: a float min/max with
// a constant operand never reaches the selector as FMINNUM, because the custom
// lowering turns it into FMINIMUM/FMAXIMUM under nnan+nsz (and into a NaN-fixup
// select chain without them).  Matching only FMINNUM left v_min_imm_f32 /
// v_max_imm_f32 unreachable, so `minnum(x, 0.5)` cost a v_mov_imm_b32 plus the
// register row instead of the single immediate row.
//
// Extracted from selectBinaryALU, where it sat after the rev_imm shift rows;
// body unchanged.
bool LGGPUDAGToDAGISel::selectMinMaxImmediateALU(SDNode *N) {
  const EVT VT = N->getValueType(0);
  const unsigned Op = N->getOpcode();
  if (Op != ISD::SMIN && Op != ISD::SMAX && Op != ISD::UMIN &&
      Op != ISD::UMAX && Op != ISD::FMINNUM && Op != ISD::FMAXNUM &&
      // A float min/max with a constant operand never reaches the selector as
      // FMINNUM: the custom lowering turns it into FMINIMUM/FMAXIMUM under
      // nnan+nsz (and into a NaN-fixup select chain without them).  Matching
      // only FMINNUM left v_min_imm_f32 / v_max_imm_f32 unreachable, so
      // `minnum(x, 0.5)` cost a v_mov_imm_b32 plus the register row instead of
      // the single immediate row.  Admit the strict forms only with nnan+nsz,
      // where minimum/maximum and minnum/maxnum agree.
      !(((Op == ISD::FMINIMUM || Op == ISD::FMAXIMUM) &&
         N->getFlags().hasNoNaNs() && N->getFlags().hasNoSignedZeros())))
    return false;
  {
    // Min/max are symmetric.  One constant source can live in the IK32
    // field, leaving the other source in a VGPR.  The f32 fast-math guard
    // above still applies: it is not safe to fold strict NaN/zero semantics.
    SDValue A = N->getOperand(0), B = N->getOperand(1);
    const ConstantSDNode *IntLit = nullptr;
    const ConstantFPSDNode *FloatLit = nullptr;
    SDValue Src = A;
    if (VT == MVT::i32) {
      IntLit = dyn_cast<ConstantSDNode>(B);
      if (!IntLit) {
        IntLit = dyn_cast<ConstantSDNode>(A);
        Src = B;
      }
    } else {
      FloatLit = dyn_cast<ConstantFPSDNode>(B);
      if (!FloatLit) {
        FloatLit = dyn_cast<ConstantFPSDNode>(A);
        Src = B;
      }
    }
    if (IntLit || FloatLit) {
      unsigned Opcode;
      switch (N->getOpcode()) {
      case ISD::SMIN:
        Opcode = LGGPU::V_MIN_IMM_I32;
        break;
      case ISD::SMAX:
        Opcode = LGGPU::V_MAX_IMM_I32;
        break;
      case ISD::UMIN:
        Opcode = LGGPU::V_MIN_IMM_U32;
        break;
      case ISD::UMAX:
        Opcode = LGGPU::V_MAX_IMM_U32;
        break;
      case ISD::FMINNUM:
      case ISD::FMINIMUM:
        Opcode = LGGPU::V_MIN_IMM_F32;
        break;
      case ISD::FMAXNUM:
      case ISD::FMAXIMUM:
        Opcode = LGGPU::V_MAX_IMM_F32;
        break;
      default:
        llvm_unreachable("min/max opcode checked above");
      }
      uint32_t Bits =
          IntLit ? uint32_t(IntLit->getZExtValue())
                 : uint32_t(
                       FloatLit->getValueAPF().bitcastToAPInt().getZExtValue());
      SDLoc DL(N);
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), Src,
                       CurDAG->getTargetConstant(Bits, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, VT, Ops));
      return true;
    }
  }
  return false;
}

// min(min(a,b),c) and max(max(a,b),c) are one three-source row.  The nested
// call may sit on either side of the outer one, and the inner value must have
// one use, otherwise fusing it would drop the value its other consumer needs.
// For f32 both calls must waive NaN and signed-zero corner cases; KCD witnesses
// only finite inputs.
//
// Extracted from selectBinaryALU, where it sat after the median-of-three row;
// body unchanged.
bool LGGPUDAGToDAGISel::selectThreeSourceMinMaxALU(SDNode *N) {
  const EVT VT = N->getValueType(0);
  const unsigned Op = N->getOpcode();
  if (Op != ISD::SMIN && Op != ISD::SMAX && Op != ISD::UMIN &&
      Op != ISD::UMAX && Op != ISD::FMINNUM && Op != ISD::FMAXNUM)
    return false;
  {
    // min(min(a,b),c) and max(max(a,b),c) have one three-source row.
    // Accept the nested operation on either side of the outer call.  The
    // inner value must have one use, otherwise fusing it would drop the
    // value needed by its other consumer.  For f32, both calls must waive
    // NaN and signed-zero corner cases; KCD witnesses only finite inputs.
    SDValue A = N->getOperand(0), B = N->getOperand(1);
    SDValue Inner = A.getOpcode() == N->getOpcode() ? A : B;
    SDValue Third = A.getOpcode() == N->getOpcode() ? B : A;
    if (Inner.getOpcode() == N->getOpcode() && Inner.getNode()->hasOneUse() &&
        (VT != MVT::f32 || (Inner.getNode()->getFlags().hasNoNaNs() &&
                            Inner.getNode()->getFlags().hasNoSignedZeros()))) {
      unsigned Opcode = 0;
      switch (N->getOpcode()) {
      case ISD::SMIN:
        Opcode = LGGPU::V_MIN3_I32;
        break;
      case ISD::SMAX:
        Opcode = LGGPU::V_MAX3_I32;
        break;
      case ISD::UMIN:
        Opcode = LGGPU::V_MIN3_U32;
        break;
      case ISD::UMAX:
        Opcode = LGGPU::V_MAX3_U32;
        break;
      case ISD::FMINNUM:
        Opcode = LGGPU::V_MIN3_F32;
        break;
      case ISD::FMAXNUM:
        Opcode = LGGPU::V_MAX3_F32;
        break;
      default:
        llvm_unreachable("three-source min/max opcode checked above");
      }
      SDLoc DL(N);
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                       Inner.getOperand(0),
                       Inner.getOperand(1),
                       Third,
                       CurDAG->getTargetConstant(0, DL, MVT::i32),
                       CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, VT, Ops));
      return true;
    }
  }
  return false;
}

// The rev_imm shift rows: IK32 is the *value* and the register is the count.
// KCD exposed the direction -- encoding `shl x,5` as v_sllrev_imm produced `5
// << (x & 31)`, not `x << 5` -- so only `shl/lshr/ashr/rotr constant_value,
// variable_count` is matched here; ordinary constant-count shifts keep the
// proven register-source path.
//
// Extracted from selectBinaryALU, where it sat after the f32 immediate rows;
// body unchanged.
bool LGGPUDAGToDAGISel::selectReverseImmediateShiftALU(SDNode *N) {
  if (N->getValueType(0) != MVT::i32)
    return false;
  const unsigned Op = N->getOpcode();
  if (Op != ISD::SHL && Op != ISD::SRL && Op != ISD::SRA && Op != ISD::ROTR)
    return false;
  {
    // In these rev_imm rows IK32 is the *value*, while the register is the
    // shift count.  KCD exposed the direction: encoding `shl x,5` as
    // v_sllrev_imm produced `5 << (x & 31)`, not `x << 5`.  Match only
    // `shl/lshr/ashr/rotr constant_value, variable_count` here; ordinary
    // constant-count shifts keep the proven register-source path below.
    auto *Value = dyn_cast<ConstantSDNode>(N->getOperand(0));
    if (Value) {
      unsigned Opcode;
      switch (N->getOpcode()) {
      case ISD::SHL:
        Opcode = LGGPU::V_SLLREV_IMM_B32;
        break;
      case ISD::SRL:
        Opcode = LGGPU::V_SRLREV_IMM_B32;
        break;
      case ISD::SRA:
        Opcode = LGGPU::V_SRAREV_IMM_B32;
        break;
      case ISD::ROTR:
        Opcode = LGGPU::V_ROTRREV_IMM_B32;
        break;
      default:
        llvm_unreachable("immediate-value shift checked above");
      }
      SDLoc DL(N);
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                       N->getOperand(1),
                       CurDAG->getTargetConstant(
                           uint32_t(Value->getZExtValue()), DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops));
      return true;
    }
  }
  return false;
}

// median(a,b,c) = max(min(a,b), min(max(a,b),c)), which is one MED3 row.  The
// whole expression has to match, including the same unordered (a,b) pair in
// both inner calls: a shorter test could discard an unrelated IR input.  Either
// child of a commutative min/max may come first.  For f32 every inner call must
// waive NaN and signed-zero corner cases too, because our hardware inputs are
// finite and nonzero and those semantics stay unclaimed.
//
// The f32 flag guard just above stays in the caller: it *rejects* the node
// rather than selecting it, so it cannot become part of this helper without
// changing what selectBinaryALU answers for an FMINNUM it does not match.
//
// Extracted from selectBinaryALU, where it sat between the fractional-part row
// and the min/max rows; body unchanged.
bool LGGPUDAGToDAGISel::selectMedianOfThreeALU(SDNode *N) {
  const EVT VT = N->getValueType(0);
  if (N->getOpcode() != ISD::SMAX && N->getOpcode() != ISD::UMAX &&
      N->getOpcode() != ISD::FMAXNUM)
    return false;
  {
    // median(a,b,c) = max(min(a,b), min(max(a,b),c)).  Match the complete
    // expression, including the same unordered (a,b) pair in both inner
    // calls.  A shorter test could accidentally discard an unrelated IR
    // input.  Either child of a commutative min/max may appear first.
    const unsigned MinOp = N->getOpcode() == ISD::SMAX   ? ISD::SMIN
                           : N->getOpcode() == ISD::UMAX ? ISD::UMIN
                                                         : ISD::FMINNUM;
    const unsigned MedOp = N->getOpcode() == ISD::SMAX   ? LGGPU::V_MED3_I32
                           : N->getOpcode() == ISD::UMAX ? LGGPU::V_MED3_U32
                                                         : LGGPU::V_MED3_F32;
    for (unsigned LoIndex = 0; LoIndex != 2; ++LoIndex) {
      SDValue Lo = N->getOperand(LoIndex);
      SDValue Cap = N->getOperand(1 - LoIndex);
      if (Lo.getOpcode() != MinOp || Cap.getOpcode() != MinOp ||
          !Lo.getNode()->hasOneUse() || !Cap.getNode()->hasOneUse())
        continue;
      for (unsigned HiIndex = 0; HiIndex != 2; ++HiIndex) {
        SDValue Hi = Cap.getOperand(HiIndex);
        SDValue Third = Cap.getOperand(1 - HiIndex);
        if (Hi.getOpcode() != N->getOpcode() || !Hi.getNode()->hasOneUse())
          continue;
        SDValue A = Lo.getOperand(0), B = Lo.getOperand(1);
        bool SamePair = (Hi.getOperand(0) == A && Hi.getOperand(1) == B) ||
                        (Hi.getOperand(0) == B && Hi.getOperand(1) == A);
        if (!SamePair)
          continue;
        // The outer f32 guard was checked above.  Every inner call must
        // waive NaN and signed-zero corner cases too; our hardware inputs
        // are finite and nonzero, so those semantics remain unclaimed.
        if (VT == MVT::f32) {
          auto HasFiniteFlags = [](SDValue Value) {
            const SDNodeFlags Flags = Value.getNode()->getFlags();
            return Flags.hasNoNaNs() && Flags.hasNoSignedZeros();
          };
          if (!HasFiniteFlags(Lo) || !HasFiniteFlags(Cap) ||
              !HasFiniteFlags(Hi))
            continue;
        }
        SDLoc DL(N);
        SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                         A,
                         B,
                         Third,
                         CurDAG->getTargetConstant(0, DL, MVT::i32),
                         CurDAG->getTargetConstant(0, DL, MVT::i32)};
        ReplaceNode(N, CurDAG->getMachineNode(MedOp, DL, VT, Ops));
        return true;
      }
    }
  }
  return false;
}

// `x ^ 0xffffffff` is bitwise NOT, and when the complemented value is itself
// one binary operation the whole thing is that operation's complemented row:
// NAND, NOR, XNOR.  The scalar forms need both original inputs to be explicit
// uniform reads; the vector XNOR row takes the two sources directly.  A partial
// mask is none of these and must keep its ordinary XOR.
//
// Extracted from selectBinaryALU, where it sat after the subtraction family;
// body unchanged.
bool LGGPUDAGToDAGISel::selectComplementFormsALU(SDNode *N) {
  if (N->getOpcode() != ISD::XOR || N->getValueType(0) != MVT::i32)
    return false;
  {
    // A complete i32 mask is bitwise NOT.  Keep this ordinary IR shape
    // distinct from XOR with a general second input.
    auto isAllOnes = [](SDValue V) {
      auto *C = dyn_cast<ConstantSDNode>(V);
      return C && uint32_t(C->getZExtValue()) == 0xffffffffu;
    };
    auto isBitNot = [&](SDValue V, SDValue &Inner) {
      if (V.getOpcode() != ISD::XOR || !V.getNode()->hasOneUse())
        return false;
      if (isAllOnes(V.getOperand(1))) {
        Inner = V.getOperand(0);
        return true;
      }
      if (isAllOnes(V.getOperand(0))) {
        Inner = V.getOperand(1);
        return true;
      }
      return false;
    };
    // (~a) ^ b or a ^ (~b) is identical to ~(a ^ b) -> S_XNOR_B32 / V_XNOR_B32.
    for (int Side = 0; Side < 2; ++Side) {
      SDValue A;
      if (!isBitNot(N->getOperand(Side), A))
        continue;
      SDValue B = N->getOperand(1 - Side);
      if (isAllOnes(B))
        continue;
      SDLoc DL(N);
      if (isFirstLaneValue(A) && isFirstLaneValue(B)) {
        SDValue ScalarOps[] = {A, B};
        ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_XNOR_B32, DL, MVT::i32,
                                              ScalarOps));
        return true;
      }
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), A, B,
                       CurDAG->getTargetConstant(0, DL, MVT::i32),
                       CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N,
                  CurDAG->getMachineNode(LGGPU::V_XNOR_B32, DL, MVT::i32, Ops));
      return true;
    }
    auto *Mask = dyn_cast<ConstantSDNode>(N->getOperand(1));
    if (Mask && Mask->getZExtValue() == 0xffffffffu) {
      SDLoc DL(N);
      SDValue Src = N->getOperand(0);
      if (isFirstLaneValue(Src)) {
        // A complete complement of an explicitly uniform value can stay
        // in SGPRs. The result returns through the normal VGPR ABI copy.
        SDValue ScalarOps[] = {Src};
        ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_NOT_B32, DL, MVT::i32,
                                              ScalarOps));
        return true;
      }
      if ((Src.getOpcode() == ISD::AND || Src.getOpcode() == ISD::OR) &&
          isFirstLaneValue(Src.getOperand(0)) &&
          isFirstLaneValue(Src.getOperand(1))) {
        // NAND/NOR complement the complete binary result. A partial mask
        // is not this operation; both original inputs must be uniform.
        unsigned Opcode =
            Src.getOpcode() == ISD::AND ? LGGPU::S_NAND_B32 : LGGPU::S_NOR_B32;
        SDValue ScalarOps[] = {Src.getOperand(0), Src.getOperand(1)};
        ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, MVT::i32, ScalarOps));
        return true;
      }
      if (Src.getOpcode() == ISD::XOR) {
        if (isFirstLaneValue(Src.getOperand(0)) &&
            isFirstLaneValue(Src.getOperand(1))) {
          // The complete outer complement belongs to XNOR. Both original
          // inputs must be explicit uniform reads, just as for scalar XOR.
          SDValue ScalarOps[] = {Src.getOperand(0), Src.getOperand(1)};
          ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_XNOR_B32, DL, MVT::i32,
                                                ScalarOps));
          return true;
        }
        // `~(a xor b)` is one XNOR word.  Match the complete complement so
        // the plain two-source XOR and unrelated NOT remain unchanged.
        SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                         Src.getOperand(0), Src.getOperand(1),
                         CurDAG->getTargetConstant(0, DL, MVT::i32),
                         CurDAG->getTargetConstant(0, DL, MVT::i32)};
        ReplaceNode(
            N, CurDAG->getMachineNode(LGGPU::V_XNOR_B32, DL, MVT::i32, Ops));
        return true;
      }
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), Src,
                       CurDAG->getTargetConstant(0, DL, MVT::i32),
                       CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N,
                  CurDAG->getMachineNode(LGGPU::V_NOT_B32, DL, MVT::i32, Ops));
      return true;
    }
  }
  return false;
}

// `x - floor(x)` is the fractional part, one FRACT row.  nnan+nsz waives the
// cases where the short ISA row has no established NaN or zero-sign behaviour.
//
// Extracted from selectBinaryALU, where it sat after the complement rows; body
// unchanged.
bool LGGPUDAGToDAGISel::selectFractALU(SDNode *N) {
  if (N->getOpcode() != ISD::FSUB || N->getValueType(0) != MVT::f32 ||
      !N->getFlags().hasNoNaNs() || !N->getFlags().hasNoSignedZeros() ||
      N->getOperand(1).getOpcode() != ISD::FFLOOR ||
      N->getOperand(0) != N->getOperand(1).getOperand(0))
    return false;
  // x-floor(x) is the fractional part.  nnan+nsz waives cases where
  // the short ISA row has no established NaN or zero-sign behavior.
  SDLoc DL(N);
  SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(0),
                   CurDAG->getTargetConstant(0, DL, MVT::i32),
                   CurDAG->getTargetConstant(0, DL, MVT::i32)};
  ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_FRACT_F32, DL, MVT::f32, Ops));
  return true;
}

// The three i32 subtraction rows that are not the ordinary binary subtract: the
// unary `0 - x` negate, `literal - register` (the only form whose literal stays
// on the left), and the nuw two-register reverse row, which takes b first and a
// second.  Order matters: a zero left operand is the negate, not the reverse
// immediate, and a right-hand literal belongs to the ordinary subtract path.
//
// Extracted from selectBinaryALU, where they sat after the MAD row; bodies
// unchanged.
bool LGGPUDAGToDAGISel::selectSubFamilyALU(SDNode *N) {
  if (N->getOpcode() != ISD::SUB || N->getValueType(0) != MVT::i32)
    return false;
  {
    // `0 - x` is the unary two's-complement negate row.  Check the zero
    // explicitly; the ordinary subtraction path still handles every other
    // left operand, including a variable register that happens to be zero.
    auto *Zero = dyn_cast<ConstantSDNode>(N->getOperand(0));
    if (Zero && Zero->isZero()) {
      SDLoc DL(N);
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                       N->getOperand(1),
                       CurDAG->getTargetConstant(0, DL, MVT::i32),
                       CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N,
                  CurDAG->getMachineNode(LGGPU::V_INEG_I32, DL, MVT::i32, Ops));
      return true;
    }
    if (auto *Literal = dyn_cast<ConstantSDNode>(N->getOperand(0))) {
      // The reverse-immediate row computes IK32 - register.  Keep zero on
      // the unary negate path above, and leave register - constant to its
      // existing add-immediate lowering.  This ordering matters because
      // only the first form has the literal on the left in LLVM IR.
      SDLoc DL(N);
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                       N->getOperand(1),
                       CurDAG->getTargetConstant(
                           uint32_t(Literal->getZExtValue()), DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_SUBREV_IMM_U32, DL,
                                            MVT::i32, Ops));
      return true;
    }
    if (N->getFlags().hasNoUnsignedWrap() &&
        !isa<ConstantSDNode>(N->getOperand(1))) {
      // For a two-register `a - b`, the reverse row takes b first and a
      // second.  Require two registers as well as nuw; a right-hand
      // literal belongs to the existing immediate path below.
      SDLoc DL(N);
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                       N->getOperand(1),
                       N->getOperand(0),
                       CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
                       CurDAG->getTargetConstant(0, DL, MVT::i32),
                       CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(
          N, CurDAG->getMachineNode(LGGPU::V_SUBREV_U32, DL, MVT::i32, Ops));
      return true;
    }
  }
  return false;
}

// The three f32 rows whose immediate is a bit pattern in IK32 rather than a
// small integer: copysign (IK32 supplies magnitude, the register supplies sign
// -- KCD showed the swapped form returns the wrong sign), ldexp (IK32 is the
// exponent's two's-complement integer bits, not a float), and `literal -
// register` (IK32 holds the literal unchanged, including negatives, which the
// rev_imm row handles without a sign flip).
//
// Extracted from selectBinaryALU, where they sat between the min/max rows and
// the integer shift rows; bodies unchanged.
bool LGGPUDAGToDAGISel::selectFloatImmediateSrcALU(SDNode *N) {
  const EVT VT = N->getValueType(0);
  if (VT != MVT::f32)
    return false;
  if (N->getOpcode() == ISD::FCOPYSIGN) {
    // KCD showed that IK32 supplies magnitude and the register supplies
    // sign: encoding copysign(3.0, -1.0) with -1.0 in IK32 returned +1.0.
    // Match only a constant *first* source and preserve its f32 bits.
    auto *Magnitude = dyn_cast<ConstantFPSDNode>(N->getOperand(0));
    if (Magnitude) {
      APInt Bits = Magnitude->getValueAPF().bitcastToAPInt();
      if (Bits.getBitWidth() == 32) {
        SDLoc DL(N);
        SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                         N->getOperand(1),
                         CurDAG->getTargetConstant(
                             uint32_t(Bits.getZExtValue()), DL, MVT::i32)};
        ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_COPYSIGN_IMM_F32, DL,
                                              MVT::f32, Ops));
        return true;
      }
    }
    return false;
  }
  if (N->getOpcode() == ISD::FLDEXP) {
    // ldexp's second operand is an i32 exponent.  Encode that signed
    // integer's two's-complement bits in IK32; do not reinterpret it as
    // a floating-point number or swap it with the significand.
    auto *Exponent = dyn_cast<ConstantSDNode>(N->getOperand(1));
    if (Exponent && Exponent->getValueType(0) == MVT::i32) {
      SDLoc DL(N);
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                       N->getOperand(0),
                       CurDAG->getTargetConstant(
                           uint32_t(Exponent->getZExtValue()), DL, MVT::i32)};
      ReplaceNode(
          N, CurDAG->getMachineNode(LGGPU::V_LDEXP_IMM_F32, DL, MVT::f32, Ops));
      return true;
    }
    return false;
  }
  if (N->getOpcode() == ISD::FSUB) {
    // `literal - register` is the only subtraction whose literal survives on
    // the left: the other direction becomes `fadd register, -literal` below
    // and stays on the add row, exactly as the vendor compiler emits it.  The
    // reverse-immediate row puts IK32 on the left, so the constant's bit
    // pattern goes into IK32 unchanged -- including a negative literal, which
    // `v_subrev_imm_f32` handles without a sign flip.  Vendor `llc` picks the
    // same row and literal for this shape (0x3fc00000 for 1.5, 0xbfc00000 for
    // -1.5, 0x00000000 for 0.0); the KCD readback pins the direction.
    auto *Literal = dyn_cast<ConstantFPSDNode>(N->getOperand(0));
    if (Literal) {
      APInt Bits = Literal->getValueAPF().bitcastToAPInt();
      if (Bits.getBitWidth() == 32) {
        SDLoc DL(N);
        SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                         N->getOperand(1),
                         CurDAG->getTargetConstant(
                             uint32_t(Bits.getZExtValue()), DL, MVT::i32)};
        ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_SUBREV_IMM_F32, DL,
                                              MVT::f32, Ops));
        return true;
      }
    }
  }
  return false;
}

// Packed four-byte dot product: `add(mul(sext/zext pairs))` over the four i8
// lanes of each word, which is one DP4A row.  KCD proves GA11 is an encoded
// third source, and unlike MAC, DP4A does not read its destination, so no tied
// SSA operand is needed.
//
// Extracted from selectBinaryALU, where it sat before the MAD row; body
// unchanged.
bool LGGPUDAGToDAGISel::selectDot4ALU(SDNode *N) {
  if (N->getOpcode() != ISD::ADD || N->getValueType(0) != MVT::i32)
    return false;
  {
    SDValue A, B, Acc;
    bool ASigned = false, BSigned = false;
    if (packedDot4(SDValue(N, 0), A, B, Acc, ASigned, BSigned)) {
      SDLoc DL(N);
      if (!Acc)
        // This node is created during selection, so use the physical zero
        // source directly; an unselected DAG constant is not a register.
        Acc = CurDAG->getRegister(LGGPU::ZERO, MVT::i32);
      unsigned Row =
          ASigned
              ? (BSigned ? LGGPU::V_DP4A_I8_I8_I32 : LGGPU::V_DP4A_I8_U8_I32)
              : (BSigned ? LGGPU::V_DP4A_U8_I8_I32 : LGGPU::V_DP4A_U8_U8_I32);
      // KCD proves GA11 is an encoded third source. Unlike MAC, DP4A
      // does not read its destination and needs no tied SSA operand.
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                       A,
                       B,
                       Acc,
                       CurDAG->getTargetConstant(0, DL, MVT::i32),
                       CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(Row, DL, MVT::i32, Ops));
      return true;
    }
  }
  return false;
}

// A multiply consumed only by this add is one three-source integer MAD.  The
// 24-bit form absorbs both explicit narrowings; otherwise the low 32 bits of a
// signed and an unsigned product are identical, so the unsigned row is used
// only when *both* IR operations promise no unsigned wrap.
//
// Extracted from selectBinaryALU, where it sat after the DP4A row; body
// unchanged.
bool LGGPUDAGToDAGISel::selectMadALU(SDNode *N) {
  if (N->getOpcode() != ISD::ADD || N->getValueType(0) != MVT::i32)
    return false;
  {
    // A multiply consumed only by this add is one three-source integer MAD.
    // Keep the third source explicit so the normal constant materialiser
    // handles it; the MAD row itself has three general register sources.
    // The low 32 bits of signed and unsigned products are identical.  Use
    // the unsigned row only when *both* IR operations promise no unsigned
    // wrap; otherwise the ordinary wrapping expression uses the i32 row.
    SDValue A = N->getOperand(0), B = N->getOperand(1);
    SDValue Mul = A.getOpcode() == ISD::MUL ? A : B;
    SDValue Addend = A.getOpcode() == ISD::MUL ? B : A;
    if (Mul.getOpcode() == ISD::MUL && Mul.getNode()->hasOneUse()) {
      // Absorb both explicit 24-bit narrowings and the add together.  Keep
      // wrapping i32 semantics; the hardware adds the full third source.
      for (bool Signed : {false, true}) {
        SDValue A24 = source24(Mul.getOperand(0), Signed);
        SDValue B24 = source24(Mul.getOperand(1), Signed);
        if (!A24 || !B24)
          continue;
        SDLoc DL(N);
        SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                         A24,
                         B24,
                         Addend,
                         CurDAG->getTargetConstant(0, DL, MVT::i32),
                         CurDAG->getTargetConstant(0, DL, MVT::i32)};
        ReplaceNode(N, CurDAG->getMachineNode(Signed ? LGGPU::V_MAD24_I32
                                                     : LGGPU::V_MAD24_U32,
                                              DL, MVT::i32, Ops));
        return true;
      }
      unsigned Opcode = N->getFlags().hasNoUnsignedWrap() &&
                                Mul.getNode()->getFlags().hasNoUnsignedWrap()
                            ? LGGPU::V_MAD_U32
                            : LGGPU::V_MAD_I32;
      SDLoc DL(N);
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                       Mul.getOperand(0),
                       Mul.getOperand(1),
                       Addend,
                       CurDAG->getTargetConstant(0, DL, MVT::i32),
                       CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops));
      return true;
    }
  }
  return false;
}

// Replace one byte of a word while keeping the other three: `shl <v>, 8 | (keep
// & 0xffff00ff)`.  PACK8 takes value, byte index, original word, and saturates,
// so the value has to be clamped first; three spellings reach here (unsigned,
// signed -- which needs its low byte masked so a negative does not overwrite
// the later bytes -- and the float clamp that lowers to FMINNUM/FMAXNUM or the
// strict FMINIMUM/FMAXIMUM form).
//
// Extracted from selectBinaryALU, where it sat between the BFE rows and the
// bit-select row; the body is unchanged.
bool LGGPUDAGToDAGISel::selectByteReplaceALU(SDNode *N) {
  if (N->getOpcode() != ISD::OR || N->getValueType(0) != MVT::i32)
    return false;
  {
    // Replace one byte while preserving the other three. PACK8 takes
    // value, byte index, original word; it saturates the full value.
    for (unsigned I = 0; I != 2; ++I) {
      SDValue Byte = N->getOperand(I), Keep = N->getOperand(1 - I);
      if (Byte.getOpcode() != ISD::SHL || !Byte.getNode()->hasOneUse() ||
          Keep.getOpcode() != ISD::AND || !Keep.getNode()->hasOneUse())
        continue;
      auto *Shift = dyn_cast<ConstantSDNode>(Byte.getOperand(1));
      auto *Mask = dyn_cast<ConstantSDNode>(Keep.getOperand(1));
      if (!Shift || !Mask || Shift->getZExtValue() != 8 ||
          Mask->getZExtValue() != 0xffff00ffu)
        continue;
      // Float PACK8 truncates after clamping to [0,255]. Recognize that
      // exact conversion before the integer saturation forms below. Both
      // bounds must waive NaNs: the hardware's NaN result is not part of
      // this selection contract. Signed zero converts to integer zero.
      SDValue FloatSource;
      SDValue Converted = Byte.getOperand(0);
      if (Converted.getOpcode() == ISD::FP_TO_UINT &&
          Converted.getNode()->hasOneUse()) {
        auto FloatBound = [](SDValue V, unsigned Opcode,
                             double Bound) -> SDValue {
          // FMINIMUM/FMAXIMUM as well as FMINNUM/FMAXNUM: the float clamp that
          // precedes a saturating float->u8 conversion reaches the selector as
          // the strict form (the custom lowering rewrites minnum under
          // nnan+nsz), so accepting only FMINNUM left V_PACK_U8_F32 unreachable
          // -- the last dead selection found by the corpus audit.
          const bool Min = Opcode == ISD::FMINNUM;
          const bool Max = Opcode == ISD::FMAXNUM;
          const bool OpcodeOk = Min   ? (V.getOpcode() == ISD::FMINNUM ||
                                         V.getOpcode() == ISD::FMINIMUM)
                                : Max ? (V.getOpcode() == ISD::FMAXNUM ||
                                         V.getOpcode() == ISD::FMAXIMUM)
                                      : V.getOpcode() == Opcode;
          if (!OpcodeOk || !V.getNode()->hasOneUse() ||
              !V.getNode()->getFlags().hasNoNaNs())
            return SDValue();
          for (unsigned J = 0; J != 2; ++J)
            if (auto *C = dyn_cast<ConstantFPSDNode>(V.getOperand(J)))
              if (C->getValueAPF().isExactlyValue(Bound))
                return V.getOperand(1 - J);
          return SDValue();
        };
        SDValue Clamp = Converted.getOperand(0);
        if (Clamp.getValueType() == MVT::f32) {
          if (SDValue Inner = FloatBound(Clamp, ISD::FMINNUM, 255.0))
            FloatSource = FloatBound(Inner, ISD::FMAXNUM, 0.0);
          if (!FloatSource)
            if (SDValue Inner = FloatBound(Clamp, ISD::FMAXNUM, 0.0))
              FloatSource = FloatBound(Inner, ISD::FMINNUM, 255.0);
        }
      }
      for (unsigned Form = 0; Form != 3; ++Form) {
        bool Signed = Form == 1;
        bool Float = Form == 2;
        SDValue Value = Byte.getOperand(0);
        if (Signed) {
          // Negative signed bytes must not overwrite the later bytes.
          if (Value.getOpcode() != ISD::AND || !Value.getNode()->hasOneUse())
            continue;
          auto *LowMask = dyn_cast<ConstantSDNode>(Value.getOperand(1));
          if (!LowMask || LowMask->getZExtValue() != 0xffu)
            continue;
          Value = Value.getOperand(0);
        }
        SDValue Source =
            Float ? FloatSource : saturatedInteger(Value, Signed, 8);
        if (!Source)
          continue;
        SDLoc DL(N);
        // This index is created during selection, so emit its VGPR move
        // here rather than relying on another DAG selection visit.
        SDValue IndexOps[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                              CurDAG->getTargetConstant(1, DL, MVT::i32)};
        SDValue Index(CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, MVT::i32,
                                             IndexOps),
                      0);
        SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                         Source,
                         Index,
                         Keep.getOperand(0),
                         CurDAG->getTargetConstant(0, DL, MVT::i32),
                         CurDAG->getTargetConstant(0, DL, MVT::i32)};
        ReplaceNode(N, CurDAG->getMachineNode(Float    ? LGGPU::V_PACK_U8_F32
                                              : Signed ? LGGPU::V_PACK_I8_I32
                                                       : LGGPU::V_PACK_U8_U32,
                                              DL, MVT::i32, Ops));
        return true;
      }
    }
  }
  return false;
}

// The two BFE narrowing shapes: `(x >> offset) & mask` with a contiguous
// low-bit mask (unsigned extraction) and `ashr(shl(ashr(x, offset), K), K)`
// (sign extension of a 32-K field, which survives as a shift chain instead of
// SIGN_EXTEND_INREG).  BFE's sources are value, offset, width -- not a bit
// mask.
//
// Extracted from selectBinaryALU, where they sat between the mask-construction
// row and the byte-replace row; the bodies are unchanged.
bool LGGPUDAGToDAGISel::selectBFENarrowALU(SDNode *N) {
  const EVT VT = N->getValueType(0);
  if (VT != MVT::i32)
    return false;
  if (N->getOpcode() == ISD::AND) {
    // Logical shift followed by a contiguous low-bit mask is unsigned
    // extraction.  BFE sources are value, offset, width (not a bit mask).
    SDValue Shift = N->getOperand(0);
    auto *Mask = dyn_cast<ConstantSDNode>(N->getOperand(1));
    if (!Mask) {
      Shift = N->getOperand(1);
      Mask = dyn_cast<ConstantSDNode>(N->getOperand(0));
    }
    if (Mask && Shift.getOpcode() == ISD::SRL && Shift.getNode()->hasOneUse()) {
      uint32_t Bits = uint32_t(Mask->getZExtValue());
      // Width is encoded modulo 32, so a full-width mask must retain its
      // ordinary shift.  Zero is folded earlier; non-contiguous masks are
      // not extraction and must keep their AND.
      if (Bits && Bits != 0xffffffffu && (Bits & (Bits + 1)) == 0) {
        unsigned Width = 0;
        for (uint32_t Remaining = Bits; Remaining; Remaining >>= 1)
          ++Width;
        selectBFE(N, LGGPU::V_BFE_U32, Shift.getOperand(0), Shift.getOperand(1),
                  Width);
        return true;
      }
    }
    return false;
  }
  if (N->getOpcode() == ISD::SRL) {
    auto *RightCount = dyn_cast<ConstantSDNode>(N->getOperand(1));
    if (!RightCount)
      return false;
    uint64_t R = RightCount->getZExtValue();
    SDValue Inner = N->getOperand(0);
    // (x << L) >> R with 0 < L < R < 32 extracts (32 - R) bits at offset (R - L).
    if (Inner.getOpcode() == ISD::SHL && Inner.getNode()->hasOneUse()) {
      auto *LeftCount = dyn_cast<ConstantSDNode>(Inner.getOperand(1));
      if (LeftCount) {
        uint64_t L = LeftCount->getZExtValue();
        if (L > 0 && L < R && R < 32) {
          SDLoc DL(N);
          SDValue Val = Inner.getOperand(0);
          SDValue OffImm = CurDAG->getTargetConstant(R - L, DL, MVT::i32);
          SDValue OffReg =
              isFirstLaneValue(Val)
                  ? SDValue(CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL,
                                                   MVT::i32, OffImm),
                            0)
                  : SDValue(CurDAG->getMachineNode(
                                LGGPU::V_MOV_IMM_B32, DL, MVT::i32,
                                CurDAG->getRegister(LGGPU::P0, MVT::i32),
                                OffImm),
                            0);
          selectBFE(N, LGGPU::V_BFE_U32, Val, OffReg, unsigned(32 - R));
          return true;
        }
      }
    }
    // (x & (mask << R)) >> R with contiguous low-bit mask extracts width bits
    // starting at offset R (when R + width < 32; at R + width == 32 the high
    // bits are already cleared by the right shift itself).
    if (Inner.getOpcode() == ISD::AND && Inner.getNode()->hasOneUse() &&
        R > 0 && R < 32) {
      SDValue Val = Inner.getOperand(0);
      auto *Mask = dyn_cast<ConstantSDNode>(Inner.getOperand(1));
      if (!Mask) {
        Val = Inner.getOperand(1);
        Mask = dyn_cast<ConstantSDNode>(Inner.getOperand(0));
      }
      if (Mask) {
        uint32_t M = uint32_t(Mask->getZExtValue());
        uint32_t LowMask = (uint32_t(1) << R) - 1u;
        uint32_t Shifted = M >> R;
        if (M && (M & LowMask) == 0 && Shifted != 0 &&
            (Shifted & (Shifted + 1u)) == 0) {
          unsigned Width = 0;
          for (uint32_t Rem = Shifted; Rem; Rem >>= 1)
            ++Width;
          if (Width > 0 && Width < 32 && R + Width < 32) {
            SDLoc DL(N);
            SDValue OffImm = CurDAG->getTargetConstant(R, DL, MVT::i32);
            SDValue OffReg =
                isFirstLaneValue(Val)
                    ? SDValue(CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL,
                                                     MVT::i32, OffImm),
                              0)
                    : SDValue(CurDAG->getMachineNode(
                                  LGGPU::V_MOV_IMM_B32, DL, MVT::i32,
                                  CurDAG->getRegister(LGGPU::P0, MVT::i32),
                                  OffImm),
                              0);
            selectBFE(N, LGGPU::V_BFE_U32, Val, OffReg, Width);
            return true;
          }
        }
      }
    }
    return false;
  }
  if (N->getOpcode() == ISD::SRA) {
    // Some widths remain a shift chain instead of SIGN_EXTEND_INREG:
    // ashr(shl(ashr(value,offset),K),K) extends a field of width 32-K.
    SDValue Left = N->getOperand(0);
    auto *RightCount = dyn_cast<ConstantSDNode>(N->getOperand(1));
    if (Left.getOpcode() == ISD::SHL && Left.getNode()->hasOneUse() &&
        RightCount && RightCount->getZExtValue() > 0 &&
        RightCount->getZExtValue() < 32) {
      auto *LeftCount = dyn_cast<ConstantSDNode>(Left.getOperand(1));
      SDValue Shift = Left.getOperand(0);
      unsigned ExtWidth = 32 - RightCount->getZExtValue();
      bool MatchSRL = false;
      if (Shift.getOpcode() == ISD::SRL) {
        if (auto *Off = dyn_cast<ConstantSDNode>(Shift.getOperand(1)))
          MatchSRL = Off->getZExtValue() <= 32u - ExtWidth;
      }
      if (LeftCount &&
          LeftCount->getZExtValue() == RightCount->getZExtValue() &&
          Shift.getNode()->hasOneUse() &&
          (Shift.getOpcode() == ISD::SRA || MatchSRL)) {
        selectBFE(N, LGGPU::V_BFE_I32, Shift.getOperand(0), Shift.getOperand(1),
                  ExtWidth);
        return true;
      }
      // Plain `ashr(shl(x, K), K)` (sign-extend low (32-K) bits, e.g. i4/i6):
      // emit `s_mov_imm Width; v_bfe_i32 x, zero, Width` (2 insns, 0 extra
      // VGPRs vs 3 insns for s_mov_imm + v_sll + v_sra).
      if (LeftCount &&
          LeftCount->getZExtValue() == RightCount->getZExtValue() &&
          ExtWidth > 0 && ExtWidth < 32) {
        SDLoc DL(N);
        SDValue WidthReg(
            CurDAG->getMachineNode(
                LGGPU::S_MOV_IMM_B32, DL, MVT::i32,
                CurDAG->getTargetConstant(ExtWidth, DL, MVT::i32)),
            0);
        SDValue ZeroReg = CurDAG->getRegister(LGGPU::ZERO, MVT::i32);
        if (isFirstLaneValue(Shift)) {
          SDValue Ops[] = {Shift, ZeroReg, WidthReg};
          ReplaceNode(
              N, CurDAG->getMachineNode(LGGPU::S_BFE_I32, DL, MVT::i32, Ops));
        } else {
          SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                           Shift,
                           ZeroReg,
                           WidthReg,
                           CurDAG->getTargetConstant(0, DL, MVT::i32),
                           CurDAG->getTargetConstant(0, DL, MVT::i32)};
          ReplaceNode(
              N, CurDAG->getMachineNode(LGGPU::V_BFE_I32, DL, MVT::i32, Ops));
        }
        return true;
      }
      // Signed (x << L) >>a R with 0 < L < R < 32 extracts (32 - R) signed
      // bits starting at offset (R - L).
      if (LeftCount && LeftCount->getZExtValue() > 0 &&
          LeftCount->getZExtValue() < RightCount->getZExtValue()) {
        uint64_t L = LeftCount->getZExtValue();
        uint64_t R = RightCount->getZExtValue();
        SDLoc DL(N);
        SDValue Val = Left.getOperand(0);
        SDValue OffImm = CurDAG->getTargetConstant(R - L, DL, MVT::i32);
        SDValue OffReg =
            isFirstLaneValue(Val)
                ? SDValue(CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL,
                                                 MVT::i32, OffImm),
                          0)
                : SDValue(CurDAG->getMachineNode(
                              LGGPU::V_MOV_IMM_B32, DL, MVT::i32,
                              CurDAG->getRegister(LGGPU::P0, MVT::i32), OffImm),
                          0);
        selectBFE(N, LGGPU::V_BFE_I32, Val, OffReg, ExtWidth);
        return true;
      }
    }
  }
  return false;
}

// `((1 << width) - 1) << offset`: a contiguous mask, which is one BFM whose
// sources are width then offset.  Both IR shifts are poison at counts >= 32, so
// the row's modulo-32 counts agree on every defined input; the scalar row is
// taken when both counts are explicit first-lane values.
//
// Extracted from selectBinaryALU, where it sat between the narrow/shift rows
// and the AND rows; the body is unchanged.
bool LGGPUDAGToDAGISel::selectMaskConstructALU(SDNode *N) {
  if (N->getOpcode() != ISD::SHL || N->getValueType(0) != MVT::i32)
    return false;
  {
    // ((1 << width) - 1) << offset constructs a contiguous mask.  DAG
    // combines may represent the subtraction as addition of all ones.
    // BFM's first source is width, second offset; both IR shifts are
    // poison at counts >=32, so the row's modulo-32 counts agree on every
    // defined input.  Require the complete expression and literal one.
    SDValue Low = N->getOperand(0);
    if ((Low.getOpcode() == ISD::ADD || Low.getOpcode() == ISD::SUB) &&
        Low.getNode()->hasOneUse()) {
      SDValue OneShift = Low.getOperand(0);
      auto *Literal = dyn_cast<ConstantSDNode>(Low.getOperand(1));
      if (!Literal && Low.getOpcode() == ISD::ADD) {
        Literal = dyn_cast<ConstantSDNode>(Low.getOperand(0));
        OneShift = Low.getOperand(1);
      }
      bool MinusOne =
          Literal && (Low.getOpcode() == ISD::SUB ? Literal->getZExtValue() == 1
                                                  : Literal->isAllOnes());
      if (MinusOne && OneShift.getOpcode() == ISD::SHL &&
          OneShift.getNode()->hasOneUse()) {
        auto *One = dyn_cast<ConstantSDNode>(OneShift.getOperand(0));
        if (One && One->getZExtValue() == 1) {
          SDLoc DL(N);
          SDValue Width = OneShift.getOperand(1);
          SDValue Offset = N->getOperand(1);
          if (isFirstLaneValue(Width) && isFirstLaneValue(Offset)) {
            // The scalar row has the same width,offset order. Both counts
            // must be explicit uniform values; the full mask shape above
            // prevents folding a different subtraction into this operation.
            SDValue Ops[] = {Width, Offset};
            ReplaceNode(
                N, CurDAG->getMachineNode(LGGPU::S_BFM_B32, DL, MVT::i32, Ops));
            return true;
          }
          SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                           OneShift.getOperand(1), N->getOperand(1),
                           CurDAG->getTargetConstant(0, DL, MVT::i32),
                           CurDAG->getTargetConstant(0, DL, MVT::i32)};
          ReplaceNode(
              N, CurDAG->getMachineNode(LGGPU::V_BFM_B32, DL, MVT::i32, Ops));
          return true;
        }
      }
    }
  }
  return false;
}

// The low and high MUL24 rows.  Both require each operand to narrow explicitly
// to the same 24-bit domain; the low row tries the unsigned domain first and
// then the signed one, the high row takes the signedness from the operation.
// They sat inline between the pack row and the mask-construction row.
bool LGGPUDAGToDAGISel::selectMul24Rows(SDNode *N) {
  EVT VT = N->getValueType(0);
  if (VT != MVT::i32)
    return false;
  if (N->getOpcode() == ISD::MUL) {
    for (bool Signed : {false, true}) {
      SDValue A = source24(N->getOperand(0), Signed);
      SDValue B = source24(N->getOperand(1), Signed);
      if (!A || !B)
        continue;
      SDLoc DL(N);
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), A, B,
                       CurDAG->getTargetConstant(0, DL, MVT::i32),
                       CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(Signed ? LGGPU::V_MUL24_I32
                                                   : LGGPU::V_MUL24_U32,
                                            DL, MVT::i32, Ops));
      return true;
    }
    return false;
  }
  if (N->getOpcode() == ISD::MULHU || N->getOpcode() == ISD::MULHS) {
    // The high word is bits 63:32 of the widened product, not bits 47:24.
    // Each operand must explicitly narrow to the same signed/unsigned
    // 24-bit domain before its original high byte can be discarded.
    bool Signed = N->getOpcode() == ISD::MULHS;
    SDValue A = source24(N->getOperand(0), Signed);
    SDValue B = source24(N->getOperand(1), Signed);
    if (A && B) {
      SDLoc DL(N);
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), A, B,
                       CurDAG->getTargetConstant(0, DL, MVT::i32),
                       CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(Signed ? LGGPU::V_MUL24_HI_I32
                                                   : LGGPU::V_MUL24_HI_U32,
                                            DL, MVT::i32, Ops));
      return true;
    }
  }
  return false;
}

bool LGGPUDAGToDAGISel::selectBinaryALU(SDNode *N) {
  if (selectNarrowBinaryALU(N))
    return true;
  // Only the 32-bit scalar/float forms are modelled here.  Anything else
  // (f64 and other unsupported widths) has no lowering, so fall through to
  // SelectCode and fail with the ordinary "Cannot select" diagnostic rather
  // than build a machine node whose result type does not match the node it
  // replaces (which trips ReplaceAllUsesWith instead of naming the operation).
  EVT VT = N->getValueType(0);
  if (selectBitsetALU(N))
    return true;
  if (selectReverseSubALU(N))
    return true;
  if (selectComplementedALU(N))
    return true;
  if (selectCommutativeImmediateALU(N))
    return true;
  if (selectImmediateLogicALU(N))
    return true;
  if (selectShiftImmediateALU(N))
    return true;
  if (selectScalarALU(N))
    return true;
  if (VT == MVT::f64)
    return selectF64BinaryALU(N);
  if (VT != MVT::i32 && VT != MVT::f32)
    return false;
  // This format is signed low-nibble / 16, not a general i32 conversion.
  // The nibble range [-8,7] and power-of-two scale are exact in f32.
  if (VT == MVT::f32 && N->getOpcode() == ISD::FMUL) {
    SDValue Value = N->getOperand(0);
    auto *Scale = dyn_cast<ConstantFPSDNode>(N->getOperand(1));
    if (!Scale) {
      Scale = dyn_cast<ConstantFPSDNode>(Value);
      Value = N->getOperand(1);
    }
    if (Scale && Scale->getValueAPF().isExactlyValue(0.0625) &&
        Value.getOpcode() == ISD::SINT_TO_FP) {
      SDValue Nibble = Value.getOperand(0);
      SDValue Source;
      if (Nibble.getValueType() == MVT::i32) {
        if (Nibble.getOpcode() == ISD::SIGN_EXTEND_INREG &&
            cast<VTSDNode>(Nibble.getOperand(1))->getVT().getSizeInBits() == 4)
          Source = Nibble.getOperand(0);
        // Four-bit sign extension may keep its literal shift chain.
        if (Nibble.getOpcode() == ISD::SRA) {
          auto *Right = dyn_cast<ConstantSDNode>(Nibble.getOperand(1));
          SDValue Left = Nibble.getOperand(0);
          if (Right && Right->getZExtValue() == 28 &&
              Left.getOpcode() == ISD::SHL)
            if (auto *Count = dyn_cast<ConstantSDNode>(Left.getOperand(1)))
              if (Count->getZExtValue() == 28)
                Source = Left.getOperand(0);
        }
      }
      if (Source) {
        SDLoc DL(N);
        SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), Source,
                         CurDAG->getTargetConstant(0, DL, MVT::i32),
                         CurDAG->getTargetConstant(0, DL, MVT::i32)};
        ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_FCVT_F32OFF_I4, DL,
                                              MVT::f32, Ops));
        return true;
      }
    }
  }
  if (VT == MVT::i32 &&
      (N->getOpcode() == ISD::MUL || N->getOpcode() == ISD::MULHU ||
       N->getOpcode() == ISD::MULHS)) {
    // A literal has no narrowing node after constant folding. Require it
    // to fit the selected 24-bit domain exactly; otherwise MUL24 would
    // silently change its value. The other source still needs source24.
    SDValue Src = N->getOperand(0), Lit = N->getOperand(1);
    auto *Constant = dyn_cast<ConstantSDNode>(Lit);
    if (!Constant) {
      Constant = dyn_cast<ConstantSDNode>(Src);
      Src = Lit;
    }
    bool High = N->getOpcode() != ISD::MUL;
    for (bool Signed : {false, true}) {
      if (High && Signed != (N->getOpcode() == ISD::MULHS))
        continue;
      if (!Constant || (Signed ? !Constant->getAPIntValue().isSignedIntN(24)
                               : !Constant->getAPIntValue().isIntN(24)))
        continue;
      SDValue A = source24(Src, Signed);
      if (!A)
        continue;
      unsigned Opcode =
          High
              ? (Signed ? LGGPU::V_MUL24_HI_IMM_I32 : LGGPU::V_MUL24_HI_IMM_U32)
              : (Signed ? LGGPU::V_MUL24_IMM_I32 : LGGPU::V_MUL24_IMM_U32);
      SDLoc DL(N);
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), A,
                       CurDAG->getTargetConstant(
                           uint32_t(Constant->getZExtValue()), DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops));
      return true;
    }
  }
  if (selectPackedHalfOr(N))
    return true;
  if (selectMul24Rows(N))
    return true;
  if (selectMaskConstructALU(N))
    return true;
  if (selectBFENarrowALU(N))
    return true;
  if (selectByteReplaceALU(N))
    return true;
  if (selectBitSelectALU(N))
    return true;
  if (selectDot4ALU(N))
    return true;
  if (selectMadALU(N))
    return true;
  if (selectSubFamilyALU(N))
    return true;
  if (selectComplementFormsALU(N))
    return true;
  if (selectFractALU(N))
    return true;
  if (N->getOpcode() == ISD::FMINNUM || N->getOpcode() == ISD::FMAXNUM) {
    // KCD currently witnesses distinct finite inputs.  Plain LLVM minnum
    // also specifies NaN and signed-zero behavior.  The vendor compiler
    // expands that case to a longer sequence, so require the IR to waive
    // both differences explicitly before using this one-word mapping.
    SDNodeFlags Flags = N->getFlags();
    if (!Flags.hasNoNaNs() || !Flags.hasNoSignedZeros())
      return false;
  }
  if (selectMedianOfThreeALU(N))
    return true;
  if (selectThreeSourceMinMaxALU(N))
    return true;
  if (selectFloatImmediateSrcALU(N))
    return true;
  if (selectReverseImmediateShiftALU(N))
    return true;
  if (selectMinMaxImmediateALU(N))
    return true;
  if (selectHighMulImmediateALU(N))
    return true;
  if (selectIntegerImmediateALU(N))
    return true;
  if (selectF32ImmediateALU(N))
    return true;
  return selectGenericBinaryRow(N);
}

// Moved out of Select(): the body was inline in the dispatch, seven cases away
// from the arithmetic rows it builds.  It is an ALU selection like its
// neighbours, so it belongs here.
bool LGGPUDAGToDAGISel::selectRotateLeft(SDNode *N) {
  if (N->getValueType(0) != MVT::i32)
    return false;
  // Left rotation is right rotation by the negated count, modulo 32.
  // Build selected nodes directly; derived DAG constants may be missed
  // by the selection walk. This also handles the canonical clear-bit mask.
  SDLoc DL(N);
  SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
  SDValue Zero = CurDAG->getTargetConstant(0, DL, MVT::i32);
  SDValue NegOps[] = {Pred, N->getOperand(1), Zero, Zero};
  SDValue Count(CurDAG->getMachineNode(LGGPU::V_INEG_I32, DL, MVT::i32, NegOps),
                0);
  SDValue Value = N->getOperand(0);
  if (auto *Literal = dyn_cast<ConstantSDNode>(Value)) {
    SDValue Ops[] = {Pred, Count,
                     CurDAG->getTargetConstant(
                         uint32_t(Literal->getZExtValue()), DL, MVT::i32)};
    ReplaceNode(
        N, CurDAG->getMachineNode(LGGPU::V_ROTRREV_IMM_B32, DL, MVT::i32, Ops));
  } else {
    SDValue Ops[] = {Pred, Value, Count, Zero, Zero};
    ReplaceNode(N,
                CurDAG->getMachineNode(LGGPU::V_ROTR_B32, DL, MVT::i32, Ops));
  }
  return true;
}

// Moved out of Select(): the absolute-difference rows.  The body is unchanged
// apart from the two return forms -- `break` on the type test became `return
// false`, and every return after a successful selection became `return true`.
bool LGGPUDAGToDAGISel::selectAbsoluteDifference(SDNode *N) {
  if (N->getValueType(0) != MVT::i32)
    return false;
  // LLVM combines max(a,b)-min(a,b) into this standard node, retaining
  // signedness and the full magnitude. Keeping it legal avoids expanding
  // it through freeze copies that hide explicit first-lane inputs.
  bool Signed = N->getOpcode() == ISD::ABDS;
  SDValue A = N->getOperand(0), B = N->getOperand(1);
  SDLoc DL(N);
  if (Signed) {
    // Native signed ABSDIFF computes abs(wrapping subtraction), not LLVM's
    // full signed magnitude: INT_MIN vs INT_MAX gives 1, not 0xffffffff.
    // Preserve ABDS semantics with signed bounds and a wrapping subtraction.
    if (isFirstLaneValue(A) && isFirstLaneValue(B)) {
      SDValue Ops[] = {A, B};
      SDValue Hi(CurDAG->getMachineNode(LGGPU::S_MAX_I32, DL, MVT::i32, Ops),
                 0);
      SDValue Lo(CurDAG->getMachineNode(LGGPU::S_MIN_I32, DL, MVT::i32, Ops),
                 0);
      SDValue SubOps[] = {Hi, Lo};
      ReplaceNode(
          N, CurDAG->getMachineNode(LGGPU::S_SUB_U32, DL, MVT::i32, SubOps));
      return true;
    }
    auto *Literal = dyn_cast<ConstantSDNode>(B);
    SDValue Src = A;
    if (!Literal) {
      Literal = dyn_cast<ConstantSDNode>(A);
      Src = B;
    }
    auto Bound = [&](bool Max) {
      if (Literal) {
        SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), Src,
                         CurDAG->getTargetConstant(
                             uint32_t(Literal->getZExtValue()), DL, MVT::i32)};
        return SDValue(CurDAG->getMachineNode(Max ? LGGPU::V_MAX_IMM_I32
                                                  : LGGPU::V_MIN_IMM_I32,
                                              DL, MVT::i32, Ops),
                       0);
      }
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), A, B,
                       CurDAG->getTargetConstant(0, DL, MVT::i32),
                       CurDAG->getTargetConstant(0, DL, MVT::i32)};
      return SDValue(
          CurDAG->getMachineNode(Max ? LGGPU::V_MAX_I32 : LGGPU::V_MIN_I32, DL,
                                 MVT::i32, Ops),
          0);
    };
    SDValue Hi = Bound(true), Lo = Bound(false);
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                     Hi,
                     Lo,
                     CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_SUB_I32, DL, MVT::i32, Ops));
    return true;
  }
  if (isFirstLaneValue(A) && isFirstLaneValue(B)) {
    SDValue Ops[] = {A, B};
    ReplaceNode(
        N, CurDAG->getMachineNode(LGGPU::S_ABSDIFF_U32, DL, MVT::i32, Ops));
    return true;
  }
  // Preserve the established vector immediate and register forms. Absolute
  // difference is symmetric; the literal may occur in either position.
  auto *Literal = dyn_cast<ConstantSDNode>(B);
  SDValue Src = A;
  if (!Literal) {
    Literal = dyn_cast<ConstantSDNode>(A);
    Src = B;
  }
  if (Literal) {
    if (isFirstLaneValue(Src)) {
      // This branch is ABDU: its unsigned magnitude fits in the low word.
      SDValue Ops[] = {
          Src, CurDAG->getTargetConstant(uint32_t(Literal->getZExtValue()), DL,
                                         MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_ABSDIFF_IMM_U32, DL,
                                            MVT::i32, Ops));
      return true;
    }
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), Src,
                     CurDAG->getTargetConstant(
                         uint32_t(Literal->getZExtValue()), DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(Signed ? LGGPU::V_ABSDIFF_IMM_I32
                                                 : LGGPU::V_ABSDIFF_IMM_U32,
                                          DL, MVT::i32, Ops));
    return true;
  }
  SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                   A,
                   B,
                   CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
                   CurDAG->getTargetConstant(0, DL, MVT::i32),
                   CurDAG->getTargetConstant(0, DL, MVT::i32)};
  ReplaceNode(N, CurDAG->getMachineNode(Signed ? LGGPU::V_ABSDIFF_I32
                                               : LGGPU::V_ABSDIFF_U32,
                                        DL, MVT::i32, Ops));
  return true;
}

FunctionPass *llvm::createLGGPUISelDag(LGGPUTargetMachine &TM) {
  return new LGGPUDAGToDAGISelLegacy(TM);
}
