//===-- LGGPUISelDAGToDAG.cpp - DAG to DAG Instruction Selection ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Instruction selection translates legal SelectionDAG nodes into LGGPU machine
// instructions. Start with Select(), then binOpToOpcode(), to follow add i32.
// The generated SelectCode fallback handles only patterns declared in .td;
// the explicit paths here also encode scalar/vector domains, tuple widths,
// operand order and the supported intrinsic contracts. Not every recognized
// idiom is an optional optimization: some are the only legal implementation.
//
// For a new operation, first state its IR semantics and register domain. Keep
// chains on memory operations and glue on dependent carry/mask operations.
// Do not infer a scalar value merely from a uniform-looking VGPR operand;
// only an explicit first-lane read establishes that domain in this backend.
// See docs/LEARNING.md for the compilation pipeline and reading order.
//
//===----------------------------------------------------------------------===//

#include "LGGPU.h"
#include "LGGPUTargetMachine.h"
#include "LGGPUSelectionDAGInfo.h"  // for LGGPUISD::RET_GLUE
#include "LGGPUSubtarget.h"
#include "llvm/CodeGen/SelectionDAGISel.h"
#include "llvm/CodeGen/FunctionLoweringInfo.h"
#include "llvm/IR/Instructions.h"
#include "llvm/Support/Compiler.h"
#include "llvm/CodeGen/TargetOpcodes.h"  // TargetOpcode::REG_SEQUENCE
#include "llvm/IR/IntrinsicsLGGPU.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/Support/CommandLine.h"
#include <utility> // std::swap for reverse-subtraction machine sources

#define GET_INSTRINFO_ENUM
#include "LGGPUGenInstrInfo.inc"

#define GET_REGINFO_ENUM
#include "LGGPUGenRegisterInfo.inc"

using namespace llvm;

#define DEBUG_TYPE "lggpu-isel"
#define PASS_NAME "LGGPU DAG->DAG Pattern Instruction Selection"

namespace {

/// Which completion classes a control-transfer CHECK waits for
/// (INST_LO[3:0]): bit0=k, bit1=vm, bit2=vs, bit3=sm.  Every branch in this
/// backend drains all four classes before the wave transfers control, because
/// the scheduler here does not model per-class outstanding operations.  That
/// is one drain per group-loop iteration on top of the load fence, so the
/// classes it actually needs are worth measuring: 15 stays the default, and
/// the compile command passes -lggpu-completion-mask from the environment so a
/// sweep needs a rebuild of nothing (journal section 86).
static llvm::cl::opt<unsigned> CompletionMask(
    "lggpu-completion-mask",
    llvm::cl::desc("Completion classes a control-transfer CHECK waits for"),
    llvm::cl::Hidden, llvm::cl::init(15));

static unsigned completionMask() {
  const unsigned Mask = CompletionMask & 0xf;
  return Mask ? Mask : 15;
}

// Carry-free 64-bit addressing (see selectI64AddSub).  Only meaningful when the
// host guarantees that a buffer plus its largest index stays inside one 4 GiB
// window, so the low-word addition can never wrap into the high word; then the
// carry row is unnecessary and the high half is passed through untouched.
// Default off: enabling it without that guarantee silently mis-addresses.
static llvm::cl::opt<bool> LGGPUAssumeNoHighCarry(
    "lggpu-assume-no-high-carry",
    llvm::cl::desc("Elide the i64 address carry row when the right high word "
                   "is zero (requires a no-4GiB-crossing guarantee)"),
    llvm::cl::Hidden, llvm::cl::init(false));

// Three-address FMA instead of the destructive MAC in IEEE denormal mode.
//
// The default prefers V_MAC_F32 because KCD confirms it preserves subnormal
// inputs and results, while V_FMA_F32 does not.  That preference costs a copy
// per accumulator per iteration: the MAC's addend is tied to its output, so
// every accumulate becomes "COPY phi -> tmp; MAC tmp, a, b, tmp", and the phi
// stays live across the loop.  A 64-accumulator GEMM therefore holds twice the
// accumulator registers it needs (measured: 271 simultaneous live values,
// journal section 71), which is what pushes it past the 256-register file and
// keeps eight waves from ever being resident together.
//
// Opt-in, and only for kernels whose inputs are known not to be subnormal: the
// GEMM path uses it, and a kernel that needs denormal behaviour keeps the MAC.
static llvm::cl::opt<bool> LGGPUNondestructiveFma(
    "lggpu-nondestructive-fma",
    llvm::cl::desc("Use the three-address FMA in IEEE denormal mode (loses "
                   "subnormal preservation, halves accumulator copies)"),
    llvm::cl::Hidden, llvm::cl::init(false));

static bool isBufferDescriptorID(unsigned ID) {
  return ID == Intrinsic::lggpu_buffer_descriptor ||         ID == Intrinsic::lggpu_buffer_descriptor16 ||
         ID == Intrinsic::lggpu_buffer_descriptor64 ||
         ID == Intrinsic::lggpu_buffer_descriptor_row ||
         ID == Intrinsic::lggpu_buffer_descriptor_f32;
}

// Which physical 32-word accumulator window an intrinsic accumulates into.
//
// The ISA takes the accumulator base from GA11, so this is the only place a
// window is chosen; everything downstream (fill, accumulate, readback) just uses
// the base returned here. The four bases are the 32-aligned ones that
// loonggpu-re/authority/lg200/encoding.md measured as accumulating correctly;
// V64 is the historical fixed window and stays the default.
static unsigned mmaWindowBase(Intrinsic::ID ID) {
  switch (ID) {
  case Intrinsic::lggpu_mma_323216_i8_i8_acc_win2:
  case Intrinsic::lggpu_mma_323216_i8_u8_acc_win2:
  case Intrinsic::lggpu_mma_323216_u8_i8_acc_win2:
  case Intrinsic::lggpu_mma_323216_u8_u8_acc_win2:
  case Intrinsic::lggpu_mma_323216_acc_win2_zero:
  case Intrinsic::lggpu_mma_323216_acc_win2_fill:
    return LGGPU::V96;
  case Intrinsic::lggpu_mma_323216_i8_i8_acc_win3:
  case Intrinsic::lggpu_mma_323216_u8_u8_acc_win3:
  case Intrinsic::lggpu_mma_323216_acc_win3_zero:
  case Intrinsic::lggpu_mma_323216_acc_win3_fill:
    return LGGPU::V128;
  case Intrinsic::lggpu_mma_323216_i8_i8_acc_win4:
  case Intrinsic::lggpu_mma_323216_u8_u8_acc_win4:
  case Intrinsic::lggpu_mma_323216_acc_win4_zero:
  case Intrinsic::lggpu_mma_323216_acc_win4_fill:
    return LGGPU::V160;
  default:
    return LGGPU::V64;
  }
}

// This explicit lane-read result is uniform and lives in the scalar domain.
// Recognize both DAG forms because selection may already have visited a child.
static bool isFirstLaneValue(SDValue Value) {
  if (Value.isMachineOpcode())
    return Value.getMachineOpcode() == LGGPU::V_FIRSTV2S_B32;
  if (Value.getOpcode() != ISD::INTRINSIC_WO_CHAIN)
    return false;
  auto *ID = dyn_cast<ConstantSDNode>(Value.getOperand(0));
  return ID && ID->getZExtValue() == Intrinsic::lggpu_read_first_lane;
}

class LGGPUDAGToDAGISel : public SelectionDAGISel {
public:
  LGGPUDAGToDAGISel() = delete;

  explicit LGGPUDAGToDAGISel(LGGPUTargetMachine &TM)
      : SelectionDAGISel(TM) {}

private:
  // Include the auto-generated selector.
#include "LGGPUGenDAGISel.inc"

  void Select(SDNode *N) override;

  // Materialize an explicit first-lane comparison through SCC and select.
  // TrueValue names the requested integer representation (1 or 0xffff).
  bool selectScalarCompare(SDNode *N, SDValue LHS, SDValue RHS,
                           ISD::CondCode CC, uint32_t TrueValue);
  bool selectScalarBitCompare(SDNode *N, SDValue Word, SDValue Index, bool Clear);

  // A boolean DAG expression denotes one bit per lane, not one numeric bit.
  SDValue booleanMask(SDValue Value, const SDLoc &DL);

  /// 64-bit add/subtract: the vendor's two-instruction carry chain.
  void selectI64AddSub(SDNode *N);

  /// Product modulo 2^64, assembled from four i32 products.
  void selectI64Mul(SDNode *N);

  /// Read both words under the same active-lane gate into a real scalar pair.
  SDValue readFirstLaneI64(SDValue Address, const SDLoc &DL);

  /// 64-bit bitwise operations: two independent 32-bit lane operations.
  void selectI64Bitwise(SDNode *N);

  /// 64-bit shifts: a pair-valued operation with a 32-bit shift count.
  void selectI64Shift(SDNode *N);

  /// 64-bit integer to f32: split the magnitude into two 32-bit words and
  /// rebuild it from the only conversion rows this hardware has.
  void selectI64ToF32(SDNode *N);

  bool selectAtomic(SDNode *N);
  bool selectLoadStore(SDNode *N);
  bool selectBranch(SDNode *N);
  bool selectSelectCC(SDNode *N);
  void selectBFE(SDNode *N, unsigned Opcode, SDValue Value,
                 SDValue Offset, unsigned Width);
  bool selectScalarFlatLoad(SDNode *N, ConstantSDNode *ID);
  bool selectMMA8816Zero(SDNode *N);
  bool selectIntrinsicWithChain(SDNode *N);
  bool selectIntrinsicWithoutChain(SDNode *N);
  // ABI 6: s6:s7 + Offset as a 64-bit VGPR pair, for the flat row's address
  // operand. Shared by the geometry record and the kernarg intrinsic so both
  // read the one dispatch-provided base the same way.
  SDValue dynamicFlatAddress(uint64_t Offset, const SDLoc &DL);
  bool selectScalarCarryAdd(SDNode *N);
  bool selectExtendTrunc(SDNode *N);
  bool selectNarrowBinaryALU(SDNode *N);
  bool selectBitsetALU(SDNode *N);
  bool selectComplementedALU(SDNode *N);
  bool selectReverseSubALU(SDNode *N);
  bool selectShiftImmediateALU(SDNode *N);
  bool selectCommutativeImmediateALU(SDNode *N);
  bool selectPackedHalfOr(SDNode *N);
  bool selectMul24Rows(SDNode *N);
  bool selectBitSelectALU(SDNode *N);
  bool selectMaskConstructALU(SDNode *N);
  bool selectBFENarrowALU(SDNode *N);
  bool selectByteReplaceALU(SDNode *N);
  bool selectDot4ALU(SDNode *N);
  bool selectMadALU(SDNode *N);
  bool selectFloatImmediateSrcALU(SDNode *N);
  bool selectSubFamilyALU(SDNode *N);
  bool selectComplementFormsALU(SDNode *N);
  bool selectFractALU(SDNode *N);
  bool selectMedianOfThreeALU(SDNode *N);
  bool selectThreeSourceMinMaxALU(SDNode *N);
  bool selectReverseImmediateShiftALU(SDNode *N);
  bool selectMinMaxImmediateALU(SDNode *N);
  bool selectHighMulImmediateALU(SDNode *N);
  bool selectIntegerImmediateALU(SDNode *N);
  bool selectScalarALU(SDNode *N);
  bool selectImmediateLogicALU(SDNode *N);
  bool selectF32ImmediateALU(SDNode *N);
  bool selectGenericBinaryRow(SDNode *N);
  bool selectBinaryALU(SDNode *N);
  bool selectUnaryAndConvert(SDNode *N);
};

class LGGPUDAGToDAGISelLegacy : public SelectionDAGISelLegacy {
public:
  static char ID;
  explicit LGGPUDAGToDAGISelLegacy(LGGPUTargetMachine &TM)
      : SelectionDAGISelLegacy(ID, std::make_unique<LGGPUDAGToDAGISel>(TM)) {}
};

} // end anonymous namespace

char LGGPUDAGToDAGISelLegacy::ID = 0;

// Legacy floating rows have non-IEEE zero/Inf behavior. Current KCD probes
// show input subnormal preservation, so never infer FTZ from the row name.
// Waive exceptional values/zero signs and require IEEE input/output mode.
static bool permitsLegacyF32(SelectionDAG *DAG, const SDNode *N) {
  const SDNodeFlags F = N->getFlags();
  return DAG->getDenormalMode(MVT::f32) == DenormalMode::getIEEE() &&
         F.hasNoNaNs() && F.hasNoInfs() && F.hasNoSignedZeros();
}

// Recover one byte from a packed word. The width, shift and sign are part of
// the expression: merely observing an 8-bit mask elsewhere is insufficient.
static bool packedByte(SDValue V, SDValue &Word, unsigned &Index, bool &Signed) {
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
static bool packedDot4(SDValue V, SDValue &A, SDValue &B, SDValue &Acc,
                       bool &ASigned, bool &BSigned) {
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
      A = X; B = Y; ASigned = XS; BSigned = YS;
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
static unsigned binOpToOpcode(unsigned ISDOpcode) {
  switch (ISDOpcode) {
  case ISD::ADD:  return LGGPU::V_ADD_I32;
  case ISD::SUB:  return LGGPU::V_SUB_I32;
  case ISD::MUL:  return LGGPU::V_MUL_I32;
  case ISD::AND:  return LGGPU::V_AND_B32;
  case ISD::OR:   return LGGPU::V_OR_B32;
  case ISD::XOR:  return LGGPU::V_XOR_B32;
  case ISD::SHL:  return LGGPU::V_SLL_B32;
  case ISD::SRL:  return LGGPU::V_SRL_B32;
  case ISD::SRA:  return LGGPU::V_SRA_B32;
  case ISD::ROTR: return LGGPU::V_ROTR_B32;
  case ISD::MULHU: return LGGPU::V_MUL_HI_U32;
  case ISD::MULHS: return LGGPU::V_MUL_HI_I32;
  case ISD::SMIN: return LGGPU::V_MIN_I32;
  case ISD::SMAX: return LGGPU::V_MAX_I32;
  case ISD::UMIN: return LGGPU::V_MIN_U32;
  case ISD::UMAX: return LGGPU::V_MAX_U32;
  case ISD::FADD: return LGGPU::V_ADD_F32;
  case ISD::FSUB: return LGGPU::V_SUB_F32;
  case ISD::FMUL: return LGGPU::V_MUL_F32;
  case ISD::FMINNUM: return LGGPU::V_MIN_F32;
  case ISD::FMAXNUM: return LGGPU::V_MAX_F32;
  // The rows propagate a NaN and order -0 below +0, so they implement IEEE
  // minimum/maximum exactly; that is what FMINIMUM/FMAXIMUM mean.
  case ISD::FMINIMUM: return LGGPU::V_MIN_F32;
  case ISD::FMAXIMUM: return LGGPU::V_MAX_F32;
  case ISD::FCOPYSIGN: return LGGPU::V_COPYSIGN_F32;
  case ISD::FLDEXP: return LGGPU::V_LDEXP_F32;
  default: return 0;
  }
}

// These rows have one source and the same PJ2/GJ11/VD8/modifier fields.
// Keeping the mapping here makes the selector below only describe that shared
// operand shape; it cannot accidentally reuse a binary ALU's second source.
static unsigned unaryOpToOpcode(unsigned ISDOpcode) {
  switch (ISDOpcode) {
  case ISD::BITREVERSE:       return LGGPU::V_BFREV_B32;
  case ISD::CTLZ_ZERO_UNDEF:  return LGGPU::V_CLZ_U32;
  case ISD::CTTZ_ZERO_UNDEF:  return LGGPU::V_CTZ_U32;
  case ISD::CTPOP:            return LGGPU::V_BCNT1_U32;
  case ISD::ABS:              return LGGPU::V_ABS_I32;
  case ISD::FABS:             return LGGPU::V_ABS_F32;
  case ISD::FEXP2:            return LGGPU::V_EXP2_F32;
  case ISD::FLOG2:            return LGGPU::V_LOG2_F32;
  case ISD::FCEIL:            return LGGPU::V_CEIL_F32;
  case ISD::FFLOOR:           return LGGPU::V_FLOOR_F32;
  case ISD::FTRUNC:           return LGGPU::V_TRUNC_F32;
  case ISD::FROUNDEVEN:       return LGGPU::V_RNDNE_F32;
  case ISD::FSQRT:            return LGGPU::V_SQRT_F32;
  default: return 0;
  }
}

// Map an integer comparison condition to the v_cmp row that computes the same
// per-lane mask.  The family is uniform (PJ2, RD8, GJ11, GK11, M.mod2,
// M.clmp1), so one table covers signed and unsigned forms.
static unsigned cmpOpcodeForCC(ISD::CondCode CC) {
  switch (CC) {
  case ISD::SETEQ:  return LGGPU::V_CMP_EQ_I32;
  case ISD::SETNE:  return LGGPU::V_CMP_LG_I32;
  case ISD::SETLT:  return LGGPU::V_CMP_LT_I32;
  case ISD::SETLE:  return LGGPU::V_CMP_LE_I32;
  case ISD::SETGT:  return LGGPU::V_CMP_GT_I32;
  case ISD::SETGE:  return LGGPU::V_CMP_GE_I32;
  case ISD::SETULT: return LGGPU::V_CMP_LT_U32;
  case ISD::SETULE: return LGGPU::V_CMP_LE_U32;
  case ISD::SETUGT: return LGGPU::V_CMP_GT_U32;
  case ISD::SETUGE: return LGGPU::V_CMP_GE_U32;
  default:          return 0;
  }
}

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
  case ISD::SETEQ:  return LGGPU::V_CMP_IMM_EQ_I32;
  case ISD::SETNE:  return LGGPU::V_CMP_IMM_LG_I32;
  case ISD::SETLT:  return LGGPU::V_CMP_IMM_LT_I32;
  case ISD::SETGT:  return LGGPU::V_CMP_IMM_GT_I32;
  case ISD::SETULT: return LGGPU::V_CMP_IMM_LT_U32;
  case ISD::SETUGT: return LGGPU::V_CMP_IMM_GT_U32;
  case ISD::SETLE:
    if (Imm == 0x7fffffffu) return 0;
    Imm += 1;
    return LGGPU::V_CMP_IMM_LT_I32;
  case ISD::SETGE:
    if (Imm == 0x80000000u) return 0;
    Imm -= 1;
    return LGGPU::V_CMP_IMM_GT_I32;
  case ISD::SETULE:
    if (Imm == 0xffffffffu) return 0;
    Imm += 1;
    return LGGPU::V_CMP_IMM_LT_U32;
  case ISD::SETUGE:
    if (Imm == 0u) return 0;
    Imm -= 1;
    return LGGPU::V_CMP_IMM_GT_U32;
  default:          return 0;
  }
}

// The 16-bit integer compare rows.  There is no four-outcome lattice here: the
// signed rows sign-extend each operand from its low 16 bits and the unsigned
// rows mask to them (the public oracle's `oracle_cmp_*_i16/u16` state that), and
// the rest of the 32-bit register is ignored.  So the row follows the
// predicate's signedness directly, exactly like the i32 family.
static unsigned cmpOpcodeForI16CC(ISD::CondCode CC) {
  switch (CC) {
  case ISD::SETEQ:  return LGGPU::V_CMP_EQ_I16;
  case ISD::SETNE:  return LGGPU::V_CMP_LG_I16;
  case ISD::SETLT:  return LGGPU::V_CMP_LT_I16;
  case ISD::SETLE:  return LGGPU::V_CMP_LE_I16;
  case ISD::SETGT:  return LGGPU::V_CMP_GT_I16;
  case ISD::SETGE:  return LGGPU::V_CMP_GE_I16;
  case ISD::SETULT: return LGGPU::V_CMP_LT_U16;
  case ISD::SETULE: return LGGPU::V_CMP_LE_U16;
  case ISD::SETUGT: return LGGPU::V_CMP_GT_U16;
  case ISD::SETUGE: return LGGPU::V_CMP_GE_U16;
  default:          return 0;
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
  case ISD::SETEQ:  return LGGPU::V_CMP_IMM_EQ_I16;
  case ISD::SETNE:  return LGGPU::V_CMP_IMM_LG_I16;
  case ISD::SETLT:  return LGGPU::V_CMP_IMM_LT_I16;
  case ISD::SETLE:  return LGGPU::V_CMP_IMM_LE_I16;
  case ISD::SETGT:  return LGGPU::V_CMP_IMM_GT_I16;
  case ISD::SETGE:  return LGGPU::V_CMP_IMM_GE_I16;
  case ISD::SETULT: return LGGPU::V_CMP_IMM_LT_U16;
  case ISD::SETULE: return LGGPU::V_CMP_IMM_LE_U16;
  case ISD::SETUGT: return LGGPU::V_CMP_IMM_GT_U16;
  case ISD::SETUGE: return LGGPU::V_CMP_IMM_GE_U16;
  default:          return 0;
  }
}

// The 64-bit rows.  Like the 32-bit family they take the predicate literally;
// the operands are even-based vector *pairs* (the field names the base and the
// hardware reads the neighbouring register as the high half), which is the same
// contract as the flat address pair.
static unsigned cmpOpcodeForI64CC(ISD::CondCode CC) {
  switch (CC) {
  case ISD::SETEQ:  return LGGPU::V_CMP_EQ_I64;
  case ISD::SETNE:  return LGGPU::V_CMP_LG_I64;
  case ISD::SETLT:  return LGGPU::V_CMP_LT_I64;
  case ISD::SETLE:  return LGGPU::V_CMP_LE_I64;
  case ISD::SETGT:  return LGGPU::V_CMP_GT_I64;
  case ISD::SETGE:  return LGGPU::V_CMP_GE_I64;
  case ISD::SETULT: return LGGPU::V_CMP_LT_U64;
  case ISD::SETULE: return LGGPU::V_CMP_LE_U64;
  case ISD::SETUGT: return LGGPU::V_CMP_GT_U64;
  case ISD::SETUGE: return LGGPU::V_CMP_GE_U64;
  default:          return 0;
  }
}

// The vendor branches with `czb` (95.7% of 98,922 conditional branches:
// 94,619 czb vs 4,303 cb), i.e. it branches when the mask is ZERO.  So the
// compare has to produce the *complement* of the condition the branch takes.
static ISD::CondCode invertCC(ISD::CondCode CC) {
  switch (CC) {
  case ISD::SETEQ:  return ISD::SETNE;
  case ISD::SETNE:  return ISD::SETEQ;
  case ISD::SETLT:  return ISD::SETGE;
  case ISD::SETGE:  return ISD::SETLT;
  case ISD::SETLE:  return ISD::SETGT;
  case ISD::SETGT:  return ISD::SETLE;
  case ISD::SETULT: return ISD::SETUGE;
  case ISD::SETUGE: return ISD::SETULT;
  case ISD::SETULE: return ISD::SETUGT;
  case ISD::SETUGT: return ISD::SETULE;
  default:          return ISD::SETCC_INVALID;
  }
}

// Floating-point comparisons reuse the same mask idiom, and the ISA carries one
// row per predicate, at both widths.
//
// The family is defined over four outcomes -- the operand pair is Less, Equal,
// Greater or Unordered -- and each row is one combination of them.  The public
// clean-room oracle (`unofficial-loongarch-intrinsics-guide`,
// `code/lg200/ops/oracle.cpp`, `cmp_pred_u32`) states them that way: the pair
// is ordered by sign-magnitude bits with NaN unordered and +0 == -0, `lt` is
// true only for an ordered strictly smaller pair, and `nge` ("not greater or
// equal", i.e. `!(a >= b)`) is true for that same pair *and* whenever either
// operand is NaN, because the comparison it negates is false for a NaN.
//
// LLVM's ISD::CondCode carries the same four-way core in its low four bits
// (L, G, E, U); the N bit (16) only marks the NaN case as undefined, which is
// what an `nnan` comparison produces (`visitFCmp` rewrites the predicate
// through `getFCmpCodeWithoutNaN`).  So the row is a function of
// `unsigned(CC) & 15`, and both spellings of a predicate -- `olt` from a strict
// `fcmp olt`, `lt` from `fcmp nnan olt` -- select the same row.
//
// The f64 negative rows were originally described by an incomplete probe.
// Correctly paired 64-bit KCD operands established the same four outcomes;
// the public reference was corrected accordingly. See the R143 retraction
// and loonggpu-re/journal/lg200/llvm-f64-compare-20261009.md. The half immediate
// column uses the same relations, with its own NaN/finite KCD witnesses.
//
// `f` and `tru` have rows but no IR reaches them: an always-true/false float
// comparison is folded into a constant before instruction selection
// (`SelectionDAG::FoldSetCC`), which is what leaves those two rows without a
// witness.
//
// The NaN readings this table depends on are measured on the target, row by
// row, through the branch idiom in `tools/kcd_program.py` (see
// loonggpu-re/journal/lg200/).
struct FcmpRows {
  unsigned F32;
  unsigned F32Imm;
  unsigned F64;
  unsigned F16;
  unsigned F16Imm;
};

static FcmpRows fcmpRowsForCC(ISD::CondCode CC) {
  switch (unsigned(CC) & 15) {
  // Always false / always true; no reachable IR (see above).
  case ISD::SETFALSE:
    return {LGGPU::V_CMP_F_F32, LGGPU::V_CMP_IMM_F_F32, LGGPU::V_CMP_F_F64, LGGPU::V_CMP_F_F16, LGGPU::V_CMP_IMM_F_F16};
  // Ordered comparisons: false when either operand is NaN.
  case ISD::SETOEQ:
    return {LGGPU::V_CMP_EQ_F32, LGGPU::V_CMP_IMM_EQ_F32, LGGPU::V_CMP_EQ_F64, LGGPU::V_CMP_EQ_F16, LGGPU::V_CMP_IMM_EQ_F16};
  case ISD::SETOGT:
    return {LGGPU::V_CMP_GT_F32, LGGPU::V_CMP_IMM_GT_F32, LGGPU::V_CMP_GT_F64, LGGPU::V_CMP_GT_F16, LGGPU::V_CMP_IMM_GT_F16};
  case ISD::SETOGE:
    return {LGGPU::V_CMP_GE_F32, LGGPU::V_CMP_IMM_GE_F32, LGGPU::V_CMP_GE_F64, LGGPU::V_CMP_GE_F16, LGGPU::V_CMP_IMM_GE_F16};
  case ISD::SETOLT:
    return {LGGPU::V_CMP_LT_F32, LGGPU::V_CMP_IMM_LT_F32, LGGPU::V_CMP_LT_F64, LGGPU::V_CMP_LT_F16, LGGPU::V_CMP_IMM_LT_F16};
  case ISD::SETOLE:
    return {LGGPU::V_CMP_LE_F32, LGGPU::V_CMP_IMM_LE_F32, LGGPU::V_CMP_LE_F64, LGGPU::V_CMP_LE_F16, LGGPU::V_CMP_IMM_LE_F16};
  // `one` is the ordered inequality, the row the catalogue calls `lg`
  // ("less or greater").
  case ISD::SETONE:
    return {LGGPU::V_CMP_LG_F32, LGGPU::V_CMP_IMM_LG_F32, LGGPU::V_CMP_LG_F64, LGGPU::V_CMP_LG_F16, LGGPU::V_CMP_IMM_LG_F16};
  case ISD::SETO:
    return {LGGPU::V_CMP_O_F32, LGGPU::V_CMP_IMM_O_F32, LGGPU::V_CMP_O_F64, LGGPU::V_CMP_O_F16, LGGPU::V_CMP_IMM_O_F16};
  // Unordered comparisons: true when either operand is NaN.
  case ISD::SETUO:
    return {LGGPU::V_CMP_U_F32, LGGPU::V_CMP_IMM_U_F32, LGGPU::V_CMP_U_F64, LGGPU::V_CMP_U_F16, LGGPU::V_CMP_IMM_U_F16};
  case ISD::SETUEQ:
    return {LGGPU::V_CMP_NLG_F32, LGGPU::V_CMP_IMM_NLG_F32,
            LGGPU::V_CMP_NLG_F64, LGGPU::V_CMP_NLG_F16, LGGPU::V_CMP_IMM_NLG_F16};
  case ISD::SETUGT:
    return {LGGPU::V_CMP_NLE_F32, LGGPU::V_CMP_IMM_NLE_F32,
            LGGPU::V_CMP_NLE_F64, LGGPU::V_CMP_NLE_F16, LGGPU::V_CMP_IMM_NLE_F16};
  case ISD::SETUGE:
    return {LGGPU::V_CMP_NLT_F32, LGGPU::V_CMP_IMM_NLT_F32,
            LGGPU::V_CMP_NLT_F64, LGGPU::V_CMP_NLT_F16, LGGPU::V_CMP_IMM_NLT_F16};
  case ISD::SETULT:
    return {LGGPU::V_CMP_NGE_F32, LGGPU::V_CMP_IMM_NGE_F32,
            LGGPU::V_CMP_NGE_F64, LGGPU::V_CMP_NGE_F16, LGGPU::V_CMP_IMM_NGE_F16};
  case ISD::SETULE:
    return {LGGPU::V_CMP_NGT_F32, LGGPU::V_CMP_IMM_NGT_F32,
            LGGPU::V_CMP_NGT_F64, LGGPU::V_CMP_NGT_F16, LGGPU::V_CMP_IMM_NGT_F16};
  // `une` is the unordered inequality, the row the catalogue calls `neq`.
  case ISD::SETUNE:
    return {LGGPU::V_CMP_NEQ_F32, LGGPU::V_CMP_IMM_NEQ_F32,
            LGGPU::V_CMP_NEQ_F64, LGGPU::V_CMP_NEQ_F16, LGGPU::V_CMP_IMM_NEQ_F16};
  case ISD::SETTRUE:
    return {LGGPU::V_CMP_TRU_F32, LGGPU::V_CMP_IMM_TRU_F32,
            LGGPU::V_CMP_TRU_F64, LGGPU::V_CMP_TRU_F16, LGGPU::V_CMP_IMM_TRU_F16};
  default:
    return {0, 0, 0, 0, 0};
  }
}

// The f32 compare row for a condition, in register and in literal-second-source
// form, and the f64 row (which has no literal form: the catalogue carries no
// `v_cmp_imm_*_f64`).  The predicate-to-row mapping is shared by all widths:
// this backend's compare mask *is* the branch condition, so the row carries the
// condition's own predicate.  (The vendor's compiler answers the same
// comparisons with the negated rows because its mask is the complement; see
// loonggpu-re/journal/lg200/llvm-f32-branch-imm-20261008.md.)
static unsigned fcmpOpcodeForCC(ISD::CondCode CC) {
  return fcmpRowsForCC(CC).F32;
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

static unsigned fcmpImmOpcodeForCC(ISD::CondCode CC) {
  return fcmpRowsForCC(CC).F32Imm;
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
/// costs about 170 cycles, which is a third of a group-loop iteration
/// (journal/lg200/lacm-vs-native-20261101.md section 81).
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

// Read low/high words under the same P0 gate, preserving the scalar pair class.
SDValue LGGPUDAGToDAGISel::readFirstLaneI64(SDValue Address, const SDLoc &DL) {
  SDValue Halves[2];
  unsigned Subs[] = {sub0, sub1};
  for (unsigned I = 0; I != 2; ++I) {
    SDValue Word = CurDAG->getTargetExtractSubreg(
        Subs[I], DL, MVT::i32, Address);
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), Word,
                    CurDAG->getTargetConstant(0, DL, MVT::i32),
                    CurDAG->getTargetConstant(0, DL, MVT::i32)};
    Halves[I] = SDValue(CurDAG->getMachineNode(
        LGGPU::V_FIRSTV2S_B32, DL, MVT::i32, Ops), 0);
  }
  // SGPR64 forces consecutive even/odd words; two unrelated SGPRs cannot
  // stand in for a native scalar pair operand.
  SDValue PairOps[] = {
      CurDAG->getTargetConstant(LGGPU::SGPR64RegClassID, DL, MVT::i32),
      Halves[0], CurDAG->getTargetConstant(sub0, DL, MVT::i32),
      Halves[1], CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
  return SDValue(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE,
                                      DL, MVT::i64, PairOps), 0);
}

// 64-bit add/subtract as the vendor's carry chain: the low half is the plain
// form, which *writes* the carry field, and the high half is the carry form,
// which *reads the same field back*.  Two independent measurements fix that
// direction (loonggpu-re/authority/lg200/backend.md, retraction R93):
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
// value) -- InstrEmitter::EmitRegSequence reads it with getConstantOperandVal(0).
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

  // Low half: two results -- 0 is the sum, 1 is the carry it leaves behind.
  SDValue LoOps[] = {Pred, LLo, RLo, Mod2, Clmp1};
  SDVTList LoVTs = CurDAG->getVTList(MVT::i32, MVT::i32);
  SDNode *Lo = CurDAG->getMachineNode(
      IsAdd ? LGGPU::V_ADD_U32 : LGGPU::V_SUB_U32, DL, LoVTs, LoOps);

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
  const bool CarryFree = IsAdd && LGGPUAssumeNoHighCarry;

  if (CarryFree) {
    SDValue SeqOps[] = {
        CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
        SDValue(Lo, 0), CurDAG->getTargetConstant(sub0, DL, MVT::i32), LHi,
        CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
    SDNode *Pair =
        CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL, MVT::i64, SeqOps);
    ReplaceNode(N, Pair);
    return;
  }

  SDValue Carry(Lo, 1);

  // nuw subtraction keeps the ordinary low-word borrow producer, whose
  // output is modelled and verified. For the high word, the reverse row
  // computes source2 - source1 - borrow: swap only those two words. This is
  // the same native reverse spelling used by the i32 nuw subtraction path;
  // it does not assume V_SUBREV produces an allocatable borrow result.
  const bool ReverseHigh = !IsAdd && N->getFlags().hasNoUnsignedWrap();
  SDValue HiOps[] = {Pred, ReverseHigh ? RHi : LHi,
                    ReverseHigh ? LHi : RHi, Carry, Mod2, Clmp1};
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
      CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
      Low, CurDAG->getTargetConstant(sub0, DL, MVT::i32),
      High, CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
  ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                      MVT::i64, Ops));
}

void LGGPUDAGToDAGISel::selectI64Bitwise(SDNode *N) {
  SDLoc DL(N);
  unsigned Opcode = binOpToOpcode(N->getOpcode());
  assert(Opcode && "i64 bitwise operation needs a 32-bit opcode");
  SDValue LHS = N->getOperand(0);
  SDValue RHS = N->getOperand(1);
  SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
  SDValue Mod2 = CurDAG->getTargetConstant(0, DL, MVT::i32);
  SDValue Clmp1 = CurDAG->getTargetConstant(0, DL, MVT::i32);

  auto Half = [&](unsigned Sub) -> SDValue {
    SDValue A = CurDAG->getTargetExtractSubreg(Sub, DL, MVT::i32, LHS);
    SDValue B = CurDAG->getTargetExtractSubreg(Sub, DL, MVT::i32, RHS);
    SDValue Ops[] = {Pred, A, B, Mod2, Clmp1};
    return SDValue(CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops), 0);
  };
  SDValue Lo = Half(sub0);
  SDValue Hi = Half(sub1);
  SDValue SeqOps[] = {
      CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
      Lo, CurDAG->getTargetConstant(sub0, DL, MVT::i32),
      Hi, CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
  SDNode *Pair =
      CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL, MVT::i64, SeqOps);
  ReplaceNode(N, Pair);
}

void LGGPUDAGToDAGISel::selectI64Shift(SDNode *N) {
  unsigned Opcode;
  switch (N->getOpcode()) {
  case ISD::SHL: Opcode = LGGPU::V_SLL_B64; break;
  case ISD::SRL: Opcode = LGGPU::V_SRL_B64; break;
  case ISD::SRA: Opcode = LGGPU::V_SRA_B64; break;
  default: llvm_unreachable("not an i64 shift");
  }
  SDLoc DL(N);
  // LLVM only defines an i64 shift for counts below 64.  The low 32 bits
  // therefore carry every defined count, matching the instruction's GK11
  // scalar input.  The shift value itself stays a VGPR64 pair.
  SDValue Count;
  if (auto *C = dyn_cast<ConstantSDNode>(N->getOperand(1))) {
    // A constant count needs only its low half.  Materialising the full i64
    // pair first creates a dead high-half move that register allocation may
    // fold onto the same physical register as the live low-half move.
    SDValue Imm = CurDAG->getTargetConstant(
        uint32_t(C->getZExtValue()), DL, MVT::i32);
    SDValue MovOps[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), Imm};
    Count = SDValue(CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL,
                                          MVT::i32, MovOps), 0);
  } else {
    Count = N->getOperand(1);
    if (Count.getValueType() == MVT::i64)
      Count = CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32, Count);
  }
  SDValue Ops[] = {
      CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(0), Count,
      CurDAG->getTargetConstant(0, DL, MVT::i32),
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
    report_fatal_error("signed 64-bit to f32 conversion needs the sign-magnitude "
                       "lowering, which the legalizer did not apply here", false);
  SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
  SDValue Mod2 = CurDAG->getTargetConstant(0, DL, MVT::i32);
  SDValue Clmp1 = CurDAG->getTargetConstant(0, DL, MVT::i32);
  SDValue LowWord =
      CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32, N->getOperand(0));
  SDValue HighWord =
      CurDAG->getTargetExtractSubreg(sub1, DL, MVT::i32, N->getOperand(0));
  SDValue LowPart = SDValue(
      CurDAG->getMachineNode(LGGPU::V_FCVT_F32_U32, DL, MVT::f32,
                             {Pred, LowWord, Mod2, Clmp1}), 0);
  SDValue HighPart = SDValue(
      CurDAG->getMachineNode(LGGPU::V_FCVT_F32_U32, DL, MVT::f32,
                             {Pred, HighWord, Mod2, Clmp1}), 0);
  // 2^32 is exact in f32 (0x4f800000); the move row takes the literal as i32.
  SDValue Scale = SDValue(
      CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, MVT::i32,
                             {Pred, CurDAG->getTargetConstant(0x4f800000u, DL,
                                                              MVT::i32)}), 0);
  SDValue Scaled = SDValue(
      CurDAG->getMachineNode(LGGPU::V_MUL_F32, DL, MVT::f32,
                             {Pred, HighPart, Scale, Mod2, Clmp1}), 0);
  SDValue Sum = SDValue(
      CurDAG->getMachineNode(LGGPU::V_ADD_F32, DL, MVT::f32,
                             {Pred, Scaled, LowPart, Mod2, Clmp1}), 0);
  ReplaceNode(N, Sum.getNode());
}

// Rebuild an f64 pair with a new high half.  The sign-bit operations below
// touch only the high half (sign + exponent) and carry the low half through, so
// the pair is reassembled rather than rebuilt from scratch.
static SDValue buildF64Pair(SelectionDAG *DAG, const SDLoc &DL, SDValue Lo,
                            SDValue Hi) {
  SDValue SeqOps[] = {
      DAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
      Lo, DAG->getTargetConstant(sub0, DL, MVT::i32),
      Hi, DAG->getTargetConstant(sub1, DL, MVT::i32)};
  return SDValue(
      DAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL, MVT::f64, SeqOps), 0);
}

// Match complete 8- or 16-bit saturation and retain the original i32 source.
// Signed packing needs both bounds; a mask alone only truncates.
static SDValue saturatedInteger(SDValue Value, bool Signed, unsigned Bits) {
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
static SDValue packedRTZSource(SDValue Value, bool High) {
  if (Value.getValueType() != MVT::i32 ||
      (Value.getOpcode() != ISD::ZERO_EXTEND &&
       !(High && Value.getOpcode() == ISD::ANY_EXTEND)))
    return SDValue();
  SDValue Bits = Value.getOperand(0);
  if (Bits.getValueType() != MVT::i16 || Bits.getOpcode() != ISD::BITCAST)
    return SDValue();
  SDValue Half = Bits.getOperand(0);
  if (Half.getValueType() != MVT::f16 || Half.getOpcode() != ISD::FPTRUNC_ROUND ||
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
static SDValue normalized16Source(SDValue Value, bool Signed = false) {
  if (Value.getValueType() != MVT::i32 || Value.getOpcode() != (Signed ? ISD::FP_TO_SINT : ISD::FP_TO_UINT))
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
    // Accept FMINIMUM/FMAXIMUM as well as FMINNUM/FMAXNUM.  A float clamp written
    // with nnan+ninf (the shape a saturating unorm/snorm conversion produces) never
    // reaches the selector as FMINNUM: the custom lowering either expands it into a
    // NaN-fixup select chain or, with nsz, rewrites it into FMINIMUM.  Matching only
    // FMINNUM therefore made the non-immediate V_PACK_UNORM16_F32 / _SNORM16_F32
    // patterns unreachable (journal section 300).  With nnan there is no NaN to
    // suppress, so minimum/maximum and minnum/maxnum agree on the surviving value.
    const bool Min = Opcode == ISD::FMINNUM;
    const bool Max = Opcode == ISD::FMAXNUM;
    if (Min ? (V.getOpcode() != ISD::FMINNUM && V.getOpcode() != ISD::FMINIMUM)
            : Max ? (V.getOpcode() != ISD::FMAXNUM &&
                     V.getOpcode() != ISD::FMAXIMUM)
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
static SDValue source24(SDValue Value, bool Signed) {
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
    if (Right && Right->getZExtValue() == 8 &&
        Left.getOpcode() == ISD::SHL && Left.getNode()->hasOneUse()) {
      auto *Count = dyn_cast<ConstantSDNode>(Left.getOperand(1));
      if (Count && Count->getZExtValue() == 8)
        return Left.getOperand(0);
    }
  }
  return SDValue();
}

bool LGGPUDAGToDAGISel::selectScalarCompare(
    SDNode *N, SDValue LHS, SDValue RHS, ISD::CondCode CC, uint32_t TrueValue) {
  // A constant word's bit test can retain AND(word,1<<index), unlike the
  // variable-word truncation form. Recognize exactly one shifted bit.
  auto *ZeroTest = dyn_cast<ConstantSDNode>(RHS);
  if (TrueValue == 1 && (CC == ISD::SETEQ || CC == ISD::SETNE) &&
      ZeroTest && ZeroTest->isZero() && LHS.getOpcode() == ISD::AND) {
    for (unsigned I = 0; I != 2; ++I) {
      SDValue Shift = LHS.getOperand(I), Word = LHS.getOperand(1-I);
      if (Shift.getOpcode() != ISD::SHL)
        continue;
      auto *One = dyn_cast<ConstantSDNode>(Shift.getOperand(0));
      if (One && One->getZExtValue() == 1 &&
          selectScalarBitCompare(N, Word, Shift.getOperand(1), CC == ISD::SETEQ))
        return true;
    }
    // The (and (srl W, I), 1) shape cannot be recognized here: by the time this
    // matcher runs the shift is already a selected S_SRL_B32 machine node
    // (`-debug-only=isel` shows `V_AND_IMM_B32 (S_SRL_B32 w, i), 1`), so neither the
    // ISD::SHL form above nor an ISD::SRL form can match.  Wiring the native
    // s_bitcmp0/1 rows for the read.first.lane shape therefore needs a combine before
    // selection, not another branch in the selector; without it
    // test/Phase2/i32_scalar_bitcmp0.ll keeps taking the ten-instruction vector path
    // (journal section 293).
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
  case ISD::SETEQ: Opcode = Boolean ? LGGPU::SCALAR_CMP_EQ_U32
                                  : LGGPU::SCALAR_CMP_EQ_I32; break;
  case ISD::SETNE: Opcode = Boolean ? LGGPU::SCALAR_CMP_NE_U32
                                  : LGGPU::SCALAR_CMP_NE_I32; break;
  case ISD::SETLT:  Opcode = LGGPU::SCALAR_CMP_LT_I32; break;
  case ISD::SETLE:  Opcode = LGGPU::SCALAR_CMP_LE_I32; break;
  case ISD::SETGT:  Opcode = LGGPU::SCALAR_CMP_GT_I32; break;
  case ISD::SETGE:  Opcode = LGGPU::SCALAR_CMP_GE_I32; break;
  case ISD::SETULT: Opcode = LGGPU::SCALAR_CMP_LT_U32; break;
  case ISD::SETULE: Opcode = LGGPU::SCALAR_CMP_LE_U32; break;
  case ISD::SETUGT: Opcode = LGGPU::SCALAR_CMP_GT_U32; break;
  case ISD::SETUGE: Opcode = LGGPU::SCALAR_CMP_GE_U32; break;
  default: return false;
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
    case ISD::SETEQ: Opcode = Boolean ? LGGPU::S_CMP_IMM_EQ_U32
                                    : LGGPU::S_CMP_IMM_EQ_I32; break;
    case ISD::SETNE: Opcode = Boolean ? LGGPU::S_CMP_IMM_NE_U32
                                    : LGGPU::S_CMP_IMM_NE_I32; break;
    case ISD::SETLT:
      // A 1/0 result can consume the strict predicate directly. Keep its
      // threshold, while the existing mask path retains its inclusive row.
      if (Boolean) { Opcode = LGGPU::S_CMP_IMM_LT_I32; break; }
      if (Threshold == 0x80000000u) return false;
      --Threshold;
      Opcode = LGGPU::S_CMP_IMM_LE_I32;
      break;
    case ISD::SETGT:
      if (Boolean) { Opcode = LGGPU::S_CMP_IMM_GT_I32; break; }
      if (Threshold == 0x7fffffffu) return false;
      ++Threshold;
      Opcode = LGGPU::S_CMP_IMM_GE_I32;
      break;
    case ISD::SETULT:
      if (Boolean) { Opcode = LGGPU::S_CMP_IMM_LT_U32; break; }
      if (Threshold == 0) return false;
      --Threshold;
      Opcode = LGGPU::S_CMP_IMM_LE_U32;
      break;
    case ISD::SETUGT:
      if (Boolean) { Opcode = LGGPU::S_CMP_IMM_GT_U32; break; }
      if (Threshold == 0xffffffffu) return false;
      ++Threshold;
      Opcode = LGGPU::S_CMP_IMM_GE_U32;
      break;
    case ISD::SETLE:  Opcode = LGGPU::S_CMP_IMM_LE_I32; break;
    case ISD::SETGE:  Opcode = LGGPU::S_CMP_IMM_GE_I32; break;
    case ISD::SETULE: Opcode = LGGPU::S_CMP_IMM_LE_U32; break;
    case ISD::SETUGE: Opcode = LGGPU::S_CMP_IMM_GE_U32; break;
    default: return false;
    }
    RHS = CurDAG->getTargetConstant(Threshold, DL, MVT::i32);
  }
  SDValue One(CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL, MVT::i32,
      CurDAG->getTargetConstant(TrueValue, DL, MVT::i32)), 0);
  SDValue Ops[] = {LHS, RHS};
  SDValue Condition(CurDAG->getMachineNode(Opcode, DL, MVT::Glue, Ops), 0);
  // Scalar moves also change SCC. Glue forces the constant before compare
  // and keeps compare/select adjacent, so no intervening SCC write is legal.
  SDValue SelectOps[] = {One, CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
                         CurDAG->getRegister(LGGPU::SCC, MVT::i32), Condition};
  ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_SELECT_B32, DL, MVT::i32, SelectOps));
  return true;
}

bool LGGPUDAGToDAGISel::selectScalarBitCompare(
    SDNode *N, SDValue Word, SDValue Index, bool Clear) {
  auto *Literal = dyn_cast<ConstantSDNode>(Word);
  if (N->getValueType(0) != MVT::i32 || Word.getValueType() != MVT::i32 ||
      Index.getValueType() != MVT::i32 || (!Literal && !isFirstLaneValue(Word)) ||
      !isFirstLaneValue(Index))
    return false;
  SDLoc DL(N);
  SDValue One(CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL, MVT::i32,
      CurDAG->getTargetConstant(1, DL, MVT::i32)), 0);
  unsigned Opcode = Clear ? LGGPU::SCALAR_BITCMP0_B32 : LGGPU::SCALAR_BITCMP1_B32;
  SDValue Ops[] = {Word, Index};
  if (Literal) {
    // Reverse immediate forms take index first and the constant word second.
    // Their RD8 is still scalar-only, with SCC as a separate side effect.
    Opcode = Clear ? LGGPU::SCALAR_BITCMPREV0_IMM_B32
                   : LGGPU::SCALAR_BITCMPREV1_IMM_B32;
    Ops[0] = Index;
    Ops[1] = CurDAG->getTargetConstant(uint32_t(Literal->getZExtValue()), DL, MVT::i32);
  }
  // RD8 must name a normal scalar register. Its value is unused; SCC is
  // the condition we materialize. Keep that wire destination as a real def.
  SDValue Condition(CurDAG->getMachineNode(Opcode, DL,
      CurDAG->getVTList(MVT::i32, MVT::Glue), Ops), 1);
  // As with ordinary compares, stage true before the SCC-defining operation.
  // Glue forbids another SCC writer between bit test and result selection.
  SDValue SelectOps[] = {One, CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
                         CurDAG->getRegister(LGGPU::SCC, MVT::i32), Condition};
  ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_SELECT_B32, DL, MVT::i32, SelectOps));
  return true;
}

SDValue LGGPUDAGToDAGISel::booleanMask(SDValue V, const SDLoc &DL) {
  SDValue Gate = CurDAG->getRegister(LGGPU::P0, MVT::i32);
  SDValue Zero = CurDAG->getTargetConstant(0, DL, MVT::i32);
  if (auto *K = dyn_cast<ConstantSDNode>(V))
    return SDValue(CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL, MVT::i32,
        CurDAG->getTargetConstant(K->isZero() ? 0 : 0xffffffffu, DL, MVT::i32)), 0);
  if (V.getOpcode() == ISD::FREEZE)
    return booleanMask(V.getOperand(0), DL);
  if (V.getOpcode() == ISD::TRUNCATE &&
      V.getOperand(0).getValueType() == MVT::i16) {
    // trunc i16 to i1 asks whether the half word is non-zero. An i16 select
    // reaches here because the type legalizer promotes i1 select results to
    // i16 (the narrowest legal integer above i1), and the branch that consumes
    // the promoted value still needs a predicate.
    SDValue Src = V.getOperand(0);
    SDValue Zero16 = CurDAG->getTargetConstant(0, DL, MVT::i32);
    return SDValue(CurDAG->getMachineNode(LGGPU::V_CMP_LG_I16, DL, MVT::i32,
        {Gate, Src, Zero16, Zero, Zero}), 0);
  }
  if (V.getOpcode() == ISD::TRUNCATE &&
      V.getOperand(0).getValueType() == MVT::i64) {
    // trunc i64 to i1 asks whether the low word's bit 0 is set. The i64 add that produces the index here has no i1 form,
    // and without this case the select that consumes it cannot be given a lane mask (D32: an ordinary `(i & 1) ? a : b`
    // in OpenCL crashes with "Cannot select: select_cc ..., Constant:i1<0>").
    SDValue Low = CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32, V.getOperand(0));
    SDValue Bit(CurDAG->getMachineNode(LGGPU::V_AND_IMM_B32, DL, MVT::i32,
        {Gate, Low, CurDAG->getTargetConstant(1, DL, MVT::i32)}), 0);
    return SDValue(CurDAG->getMachineNode(LGGPU::V_CMP_IMM_LG_U32, DL,
        MVT::i32, {Gate, Bit, Zero}), 0);
  }
  if (V.getOpcode() == ISD::TRUNCATE &&
      V.getOperand(0).getValueType() == MVT::i32) {
    // trunc i32 to i1 tests each lane's low bit. It is not a scalar mask
    // already: interpreting the numeric word as one would mix up lanes.
    SDValue Bit(CurDAG->getMachineNode(LGGPU::V_AND_IMM_B32, DL, MVT::i32,
        {Gate, V.getOperand(0), CurDAG->getTargetConstant(1, DL, MVT::i32)}), 0);
    return SDValue(CurDAG->getMachineNode(LGGPU::V_CMP_IMM_LG_U32, DL,
        MVT::i32, {Gate, Bit, Zero}), 0);
  }
  if (V.getValueType() == MVT::i1 &&
      (V.isMachineOpcode() || V.getOpcode() == ISD::CopyFromReg))
    return SDValue(CurDAG->getMachineNode(TargetOpcode::COPY_TO_REGCLASS,
        DL, MVT::i32, V,
        CurDAG->getTargetConstant(LGGPU::SGPRRegClassID, DL, MVT::i32)), 0);
  if (V.getOpcode() == ISD::AND || V.getOpcode() == ISD::OR ||
      V.getOpcode() == ISD::XOR) {
    SDValue A = booleanMask(V.getOperand(0), DL);
    SDValue B = booleanMask(V.getOperand(1), DL);
    if (!A || !B) return SDValue();
    unsigned Op = V.getOpcode() == ISD::AND ? LGGPU::S_AND_B32 :
                  V.getOpcode() == ISD::OR ? LGGPU::S_OR_B32 : LGGPU::S_XOR_B32;
    return SDValue(CurDAG->getMachineNode(Op, DL, MVT::i32, {A, B}), 0);
  }
  if (V.getOpcode() != ISD::SELECT_CC && V.getOpcode() != ISD::SETCC)
    return SDValue();
  if (V.getOpcode() == ISD::SELECT_CC) {
    auto *T = dyn_cast<ConstantSDNode>(V.getOperand(2));
    auto *F = dyn_cast<ConstantSDNode>(V.getOperand(3));
    if (!T || !T->isAllOnes() || !F || !F->isZero()) return SDValue();
  }
  SDValue A = V.getOperand(0), B = V.getOperand(1);
  unsigned Index = V.getOpcode() == ISD::SETCC ? 2 : 4;
  auto CC = cast<CondCodeSDNode>(V.getOperand(Index))->get();
  unsigned Op = A.getValueType() == MVT::i32 ? cmpOpcodeForCC(CC) :
                A.getValueType() == MVT::i64 ? cmpOpcodeForI64CC(CC) :
                A.getValueType() == MVT::f32 ? fcmpOpcodeForCC(CC) : 0;
  if (!Op || B.getValueType() != A.getValueType()) return SDValue();
  return SDValue(CurDAG->getMachineNode(Op, DL, MVT::i32,
                                      {Gate, A, B, Zero, Zero}), 0);
}

void LGGPUDAGToDAGISel::Select(SDNode *N) {
  if (N->getOpcode() == ISD::BSWAP && N->getValueType(0) == MVT::i32) {
    // Byte reversal through the byte-permute row: its pool is the first source's
    // bytes 0..3 followed by the second's, so passing the value twice makes every
    // input byte reachable, and the control byte for output byte i is 3-i, i.e.
    // 0x00010203 from low to high.  There is no dedicated bswap row and the default
    // legalization has no libcall for it either, so it is selected here (journal
    // section 172).
    SDLoc DL(N);
    SDValue V = N->getOperand(0);
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), V, V,
                     CurDAG->getTargetConstant(0x00010203, DL, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32)};
    ReplaceNode(N,
                CurDAG->getMachineNode(LGGPU::V_BYTEPERM_B32, DL, MVT::i32, Ops));
    return;
  }
  if (N->getOpcode() == ISD::FREEZE &&
      (N->getValueType(0) == MVT::i32 || N->getValueType(0) == MVT::i64)) {
    // A register definition supplies one stable choice for all uses. The
    // physical ALU already produces concrete bits for a poison input.
    ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::COPY_TO_REGCLASS,
        SDLoc(N), N->getValueType(0), N->getOperand(0),
        CurDAG->getTargetConstant(N->getValueType(0) == MVT::i64
                                     ? LGGPU::VGPR64RegClassID
                                     : LGGPU::VGPRRegClassID,
                                 SDLoc(N), MVT::i32)));
    return;
  }
  // If we have a custom node, we already have selected!
  if (N->isMachineOpcode())
    return;

  if (N->getNumValues() == 1 && N->getValueType(0) == MVT::i1 &&
      N->getOpcode() != ISD::CopyFromReg) {
    if (SDValue Mask = booleanMask(SDValue(N, 0), SDLoc(N))) {
      // i1 values crossing blocks live in PRED, whose physical contents are
      // a full lane mask. Preserve all bits through this class copy.
      ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::COPY_TO_REGCLASS,
          SDLoc(N), MVT::i1, Mask,
          CurDAG->getTargetConstant(LGGPU::PREDRegClassID, SDLoc(N), MVT::i32)));
      return;
    }
  }

  if (N->getOpcode() == ISD::BlockAddress) {
    auto *BA = cast<BlockAddressSDNode>(N);
    SDValue Target = CurDAG->getTargetBlockAddress(
        BA->getBlockAddress(), MVT::i64, BA->getOffset());
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::BLOCK_ADDRESS,
                                         SDLoc(N), MVT::i64, Target));
    return;
  }
  if (N->getOpcode() == ISD::BRIND) {
    const BasicBlock *BB = FuncInfo->MBB->getBasicBlock();
    const auto *IB = BB ? dyn_cast<IndirectBrInst>(BB->getTerminator()) : nullptr;
    const BlockAddress *BA = IB ? getLGGPUIndirectBlockAddress(IB->getAddress()) : nullptr;
    if (!BA || BA->getFunction() != &CurDAG->getMachineFunction().getFunction())
      report_fatal_error("LGGPU indirectbr lost its uniform local blockaddress", false);
    // KCD no-link JIRL with immediate zero resumes AFTER the register's word.
    // Give it the predecessor cursor; logical blockaddress values themselves
    // stay unbiased. Only a proven static label can take this short path, so
    // no varying pointer or unrelated lane state is silently discarded.
    SDValue Target = CurDAG->getTargetBlockAddress(BA, MVT::i64, -8);
    SDValue Address(CurDAG->getMachineNode(LGGPU::BLOCK_ADDRESS,
                                          SDLoc(N), MVT::i64, Target), 0);
    SDValue Ops[] = {Address, N->getOperand(0)};
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::JIRL_NOLINK, SDLoc(N),
                                         MVT::Other, Ops));
    return;
  }

  // 64-bit add/subtract: two half-word ALU ops sharing one carry field.  Must be
  // caught before the generic binary-op case below, which would otherwise try to
  // select it as a 32-bit v_add_i32.
  if ((N->getOpcode() == ISD::ADD || N->getOpcode() == ISD::SUB) &&
      N->getValueType(0) == MVT::i64) {
    selectI64AddSub(N);
    return;
  }
  if (N->getOpcode() == ISD::MUL && N->getValueType(0) == MVT::i64) {
    selectI64Mul(N);
    return;
  }
  if ((N->getOpcode() == ISD::AND || N->getOpcode() == ISD::OR ||
       N->getOpcode() == ISD::XOR) &&
      N->getValueType(0) == MVT::i64) {
    selectI64Bitwise(N);
    return;
  }
  if ((N->getOpcode() == ISD::SHL || N->getOpcode() == ISD::SRL ||
       N->getOpcode() == ISD::SRA) &&
      N->getValueType(0) == MVT::i64) {
    selectI64Shift(N);
    return;
  }

  if ((N->getOpcode() == ISD::INTRINSIC_W_CHAIN ||
       N->getOpcode() == ISD::INTRINSIC_VOID) &&
      selectIntrinsicWithChain(N))
    return;

  if (N->getOpcode() == ISD::INTRINSIC_WO_CHAIN &&
      selectIntrinsicWithoutChain(N))
    return;

  if (N->getOpcode() == ISD::ADD && N->getValueType(0) == MVT::i32 &&
      selectScalarCarryAdd(N))
    return;

  // Handle custom nodes and operations that need C++ selection.
  switch (N->getOpcode()) {
  // RET_GLUE has an explicit case below: CHECK and EXIT retain return values.

  case ISD::ANY_EXTEND:
  case ISD::ZERO_EXTEND:
  case ISD::TRUNCATE:
  case ISD::SIGN_EXTEND:
  case ISD::SIGN_EXTEND_INREG:
    if (selectExtendTrunc(N))
      return;
    break;

  case ISD::EXTRACT_VECTOR_ELT:
    // Wide scalar loads define the entire consecutive register group. A
    // constant extraction chooses one real word, without narrowing the load.
    if (N->getOperand(0).getValueType() == MVT::v8i32 ||
        N->getOperand(0).getValueType() == MVT::v16i32)
      if (auto *Index = dyn_cast<ConstantSDNode>(N->getOperand(1))) {
        unsigned I = unsigned(Index->getZExtValue());
        unsigned Width = N->getOperand(0).getValueType() == MVT::v8i32 ? 8 : 16;
        const unsigned Parts[] = {sub0, sub1, sub2, sub3, sub4, sub5, sub6, sub7,
                                  sub8, sub9, sub10, sub11, sub12, sub13, sub14, sub15};
        if (I < Width) {
          SDValue Word = CurDAG->getTargetExtractSubreg(
              Parts[I], SDLoc(N), MVT::i32, N->getOperand(0));
          ReplaceNode(N, Word.getNode());
          return;
        }
      }
    // VGPR96 has three direct word subregisters, unlike the nested pair
    // representation of VGPR128. Never widen this result to a fourth word.
    if (N->getOperand(0).getValueType() == MVT::v3i32)
      if (auto *Index = dyn_cast<ConstantSDNode>(N->getOperand(1))) {
        unsigned I = unsigned(Index->getZExtValue());
        if (I < 3) {
          unsigned Parts[] = {sub0, sub1, sub2};
          SDValue Word = CurDAG->getTargetExtractSubreg(
              Parts[I], SDLoc(N), MVT::i32, N->getOperand(0));
          ReplaceNode(N, Word.getNode());
          return;
        }
      }
    if (N->getOperand(0).getValueType() == MVT::v4i32 ||
        N->getOperand(0).getValueType() == MVT::v4f32)
      if (auto *Index = dyn_cast<ConstantSDNode>(N->getOperand(1))) {
        unsigned I = unsigned(Index->getZExtValue());
        if (I < 4) {
          SDLoc DL(N);
          SDValue Pair = CurDAG->getTargetExtractSubreg(
              I < 2 ? sublo64 : subhi64, DL, MVT::i64, N->getOperand(0));
          SDValue Word = CurDAG->getTargetExtractSubreg(
              I & 1 ? sub1 : sub0, DL, N->getValueType(0), Pair);
          ReplaceNode(N, Word.getNode());
          return;
        }
      }
    break;


  case ISD::ROTL: {
    if (N->getValueType(0) != MVT::i32)
      break;
    // Left rotation is right rotation by the negated count, modulo 32.
    // Build selected nodes directly; derived DAG constants may be missed
    // by the selection walk. This also handles the canonical clear-bit mask.
    SDLoc DL(N);
    SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
    SDValue Zero = CurDAG->getTargetConstant(0, DL, MVT::i32);
    SDValue NegOps[] = {Pred, N->getOperand(1), Zero, Zero};
    SDValue Count(CurDAG->getMachineNode(LGGPU::V_INEG_I32, DL,
                                        MVT::i32, NegOps), 0);
    SDValue Value = N->getOperand(0);
    if (auto *Literal = dyn_cast<ConstantSDNode>(Value)) {
      SDValue Ops[] = {Pred, Count, CurDAG->getTargetConstant(
          uint32_t(Literal->getZExtValue()), DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_ROTRREV_IMM_B32,
                                            DL, MVT::i32, Ops));
    } else {
      SDValue Ops[] = {Pred, Value, Count, Zero, Zero};
      ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_ROTR_B32,
                                            DL, MVT::i32, Ops));
    }
    return;
  }

  case ISD::ABDS: case ISD::ABDU: {
    if (N->getValueType(0) != MVT::i32)
      break;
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
        SDValue Hi(CurDAG->getMachineNode(LGGPU::S_MAX_I32, DL, MVT::i32, Ops), 0);
        SDValue Lo(CurDAG->getMachineNode(LGGPU::S_MIN_I32, DL, MVT::i32, Ops), 0);
        SDValue SubOps[] = {Hi, Lo};
        ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_SUB_U32, DL, MVT::i32, SubOps));
        return;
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
              CurDAG->getTargetConstant(uint32_t(Literal->getZExtValue()), DL, MVT::i32)};
          return SDValue(CurDAG->getMachineNode(
              Max ? LGGPU::V_MAX_IMM_I32 : LGGPU::V_MIN_IMM_I32, DL, MVT::i32, Ops), 0);
        }
        SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), A, B,
            CurDAG->getTargetConstant(0, DL, MVT::i32),
            CurDAG->getTargetConstant(0, DL, MVT::i32)};
        return SDValue(CurDAG->getMachineNode(
            Max ? LGGPU::V_MAX_I32 : LGGPU::V_MIN_I32, DL, MVT::i32, Ops), 0);
      };
      SDValue Hi = Bound(true), Lo = Bound(false);
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), Hi, Lo,
          CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
          CurDAG->getTargetConstant(0, DL, MVT::i32),
          CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_SUB_I32, DL, MVT::i32, Ops));
      return;
    }
    if (isFirstLaneValue(A) && isFirstLaneValue(B)) {
      SDValue Ops[] = {A, B};
      ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_ABSDIFF_U32, DL, MVT::i32, Ops));
      return;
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
        SDValue Ops[] = {Src, CurDAG->getTargetConstant(
            uint32_t(Literal->getZExtValue()), DL, MVT::i32)};
        ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_ABSDIFF_IMM_U32,
                                              DL, MVT::i32, Ops));
        return;
      }
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), Src,
          CurDAG->getTargetConstant(uint32_t(Literal->getZExtValue()), DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(
                         Signed ? LGGPU::V_ABSDIFF_IMM_I32 : LGGPU::V_ABSDIFF_IMM_U32,
                         DL, MVT::i32, Ops));
      return;
    }
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), A, B,
        CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
        CurDAG->getTargetConstant(0, DL, MVT::i32),
        CurDAG->getTargetConstant(0, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(
                       Signed ? LGGPU::V_ABSDIFF_I32 : LGGPU::V_ABSDIFF_U32,
                       DL, MVT::i32, Ops));
    return;
  }

  case ISD::ADD: case ISD::SUB: case ISD::MUL:
  case ISD::AND: case ISD::OR: case ISD::XOR:
  case ISD::SHL: case ISD::SRL: case ISD::SRA: case ISD::ROTR:
  case ISD::MULHU: case ISD::MULHS:
  case ISD::SMIN: case ISD::SMAX: case ISD::UMIN: case ISD::UMAX:
  case ISD::FADD: case ISD::FSUB: case ISD::FMUL:
  case ISD::FMINNUM: case ISD::FMAXNUM: case ISD::FCOPYSIGN:
  // IEEE minimum/maximum land on the same rows: those rows propagate a NaN and
  // order -0 below +0, which is exactly minimum/maximum, not minnum/maxnum.
  case ISD::FMINIMUM: case ISD::FMAXIMUM:
  case ISD::FLDEXP:
    if (selectBinaryALU(N))
      return;
    break;

  case ISD::FMA:
  case ISD::FDIV:
  case ISD::SINT_TO_FP: case ISD::UINT_TO_FP:
  case ISD::FP_TO_SINT: case ISD::FP_TO_UINT:
  case ISD::BITREVERSE: case ISD::ABS: case ISD::CTLZ_ZERO_UNDEF:
  case ISD::CTTZ_ZERO_UNDEF: case ISD::CTPOP:
  case ISD::FABS: case ISD::FEXP2:
  case ISD::FLOG2: case ISD::FCEIL:
  case ISD::FFLOOR: case ISD::FTRUNC: case ISD::FROUNDEVEN:
  case ISD::FSQRT:
  case ISD::FSHR:
  case ISD::FFREXP:
  case ISD::BITCAST:
  case ISD::FNEG:
  case ISD::FPTRUNC_ROUND:
  case ISD::FP_EXTEND:
  case ISD::FP_ROUND:
    if (selectUnaryAndConvert(N))
      return;
    break;

  case ISD::BUILD_VECTOR: {
    // Construct a real four-register window, including repeated elements.
    // A splat cannot alias one physical word: MMA reads consecutive words.
    //
    // v4f32 takes the same route: the words go in bitcast so the REG_SEQUENCE stays in the integer domain, and the quad is bitcast back on the way out
    // (BITCAST v4i32 <-> v4f32 is Legal).  Without this case a `store <4 x float>` whose value is four computed scalars falls through, and the store is split
    // into four word stores during type legalisation -- which is why a kernel that computes its output could never reach STORE_V_FLAT_B128 while a pure copy
    // could.
    const bool AsFloat = N->getValueType(0) == MVT::v4f32;
    if (N->getValueType(0) != MVT::v4i32 && !AsFloat)
      break;
    SDLoc DL(N);
    // No bitcast on the way in: an f32 and an i32 are both one 32-bit word, and a leftover `bitcast f32 -> i32` is not a node this backend selects (it aborts in
    // InstrEmitter with "This target-independent node should have been selected!").
    auto Word = [&](unsigned I) -> SDValue { return N->getOperand(I); };
    SDValue Pairs[2];
    for (unsigned I = 0; I != 2; ++I) {
      SDValue Ops[] = {
          CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
          Word(2*I), CurDAG->getTargetConstant(sub0, DL, MVT::i32),
          Word(2*I+1), CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
      Pairs[I] = SDValue(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE,
                                              DL, MVT::i64, Ops), 0);
    }
    SDValue Ops[] = {
        CurDAG->getTargetConstant(LGGPU::VGPR128RegClassID, DL, MVT::i32),
        Pairs[0], CurDAG->getTargetConstant(sublo64, DL, MVT::i32),
        Pairs[1], CurDAG->getTargetConstant(subhi64, DL, MVT::i32)};
    // The quad is built directly in the destination type: a `bitcast <4 x i32> -> <4 x f32>` left in the DAG is not a node this backend selects.
    EVT QuadTy = AsFloat ? EVT(MVT::v4f32) : EVT(MVT::v4i32);
    SDValue Quad(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL, QuadTy, Ops), 0);
    ReplaceNode(N, Quad.getNode());
    return;
  }

  case ISD::ATOMIC_CMP_SWAP:
  case ISD::ATOMIC_LOAD_ADD:
  case ISD::ATOMIC_LOAD_SUB:
  case ISD::ATOMIC_LOAD_UINC_WRAP:
  case ISD::ATOMIC_LOAD_UDEC_WRAP:
  case ISD::ATOMIC_LOAD_XOR:
  case ISD::ATOMIC_LOAD_AND:
  case ISD::ATOMIC_LOAD_OR:
  case ISD::ATOMIC_LOAD_MIN:
  case ISD::ATOMIC_LOAD_MAX:
  case ISD::ATOMIC_LOAD_UMIN:
  case ISD::ATOMIC_LOAD_UMAX:
  case ISD::ATOMIC_SWAP:
    if (selectAtomic(N))
      return;
    break;

  case ISD::LOAD:
  case ISD::ADDRSPACECAST:
  case ISD::STORE:
    if (selectLoadStore(N))
      return;
    break;

  case LGGPUISD::RET_GLUE: {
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
    return;
  }

  case ISD::BRCOND:
  case ISD::BR_CC:
  case ISD::BR:
    if (selectBranch(N))
      return;
    break;

  case ISD::SELECT_CC:
    if (selectSelectCC(N))
      return;
    break;

  case ISD::ConstantFP: {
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
      SDValue LoImm =
          CurDAG->getTargetConstant(uint32_t(Bits64), DL, MVT::i32);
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
      return;
    }
    uint32_t Bits = Val.bitcastToAPInt().getZExtValue();
    SDValue Imm = CurDAG->getTargetConstant(Bits, DL, MVT::i32);
    SDValue Ops[] = {Pred, Imm};
    SDNode *Res = CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, MVT::f32, Ops);
    ReplaceNode(N, Res);
    return;
  }

  case ISD::Constant: {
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
      SDNode *Pair =
          CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL, MVT::i64, SeqOps);
      ReplaceNode(N, Pair);
      return;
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
    return;
  }

  default:
    break;
  }

  // Try TableGen patterns via auto-generated SelectCode.
  SelectCode(N);
}

bool LGGPUDAGToDAGISel::selectAtomic(SDNode *N) {
  switch (N->getOpcode()) {
  case ISD::ATOMIC_CMP_SWAP: {
    auto *Atomic = cast<AtomicSDNode>(N);
    SDLoc DL(N);
    EVT ValueType = N->getValueType(0);
    bool Wide = ValueType == MVT::i64;
    // Preserve compare then replacement as one allocated data tuple. For
    // b64 each input is already a pair; the tuple therefore contains four words.
    SDValue SeqOps[] = {
        CurDAG->getTargetConstant(Wide ? LGGPU::VGPR128RegClassID
                                      : LGGPU::VGPR64RegClassID, DL, MVT::i32),
        N->getOperand(2), CurDAG->getTargetConstant(Wide ? sublo64 : sub0, DL, MVT::i32),
        N->getOperand(3), CurDAG->getTargetConstant(Wide ? subhi64 : sub1, DL, MVT::i32)};
    SDValue Pair(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                      Wide ? MVT::v4i32 : MVT::i64, SeqOps), 0);
    SDValue Ops[] = {
        CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(1),
        CurDAG->getRegister(LGGPU::S20, MVT::i32), Pair,
        CurDAG->getTargetConstant(1, DL, MVT::i32),
        CurDAG->getTargetConstant(0, DL, MVT::i32), N->getOperand(0)};
    auto *Result = CurDAG->getMachineNode(
        Wide ? LGGPU::ATOMIC_V_FLAT_CMPSWAP_B64 : LGGPU::ATOMIC_V_FLAT_CMPSWAP_B32,
        DL, CurDAG->getVTList(Wide ? EVT(MVT::v4i32) : EVT(MVT::i64),
                              MVT::Other),
        Ops);
    CurDAG->setNodeMemRefs(Result, {Atomic->getMemOperand()});
    // The tied destination carries the whole compare/replacement tuple (the
    // hardware returns the old cell through the data operand), so only its low
    // word (b32) or low pair (b64) is the IR value.  Returning the tuple
    // directly is what needed a 64-bit def tied to a 128-bit operand before.
    SDValue Old = CurDAG->getTargetExtractSubreg(
        Wide ? sublo64 : sub0, DL, ValueType, SDValue(Result, 0));
    CurDAG->ReplaceAllUsesOfValueWith(SDValue(N, 0), Old);
    CurDAG->ReplaceAllUsesOfValueWith(SDValue(N, 1), SDValue(Result, 1));
    CurDAG->RemoveDeadNode(N);
    return true;
  }
  case ISD::ATOMIC_LOAD_ADD:
  case ISD::ATOMIC_LOAD_SUB:
  case ISD::ATOMIC_LOAD_UINC_WRAP:
  case ISD::ATOMIC_LOAD_UDEC_WRAP:
  case ISD::ATOMIC_LOAD_XOR:
  case ISD::ATOMIC_LOAD_AND:
  case ISD::ATOMIC_LOAD_OR:
  case ISD::ATOMIC_LOAD_MIN:
  case ISD::ATOMIC_LOAD_MAX:
  case ISD::ATOMIC_LOAD_UMIN:
  case ISD::ATOMIC_LOAD_UMAX:
  case ISD::ATOMIC_SWAP: {
    auto *Atomic = cast<AtomicSDNode>(N);
    EVT ValueType = N->getValueType(0);
    if (ValueType != MVT::i32 &&
        !(ValueType == MVT::i64 && (N->getOpcode() == ISD::ATOMIC_LOAD_ADD ||
                                   N->getOpcode() == ISD::ATOMIC_LOAD_SUB ||
                                   N->getOpcode() == ISD::ATOMIC_LOAD_XOR ||
                                   N->getOpcode() == ISD::ATOMIC_LOAD_AND ||
                                   N->getOpcode() == ISD::ATOMIC_LOAD_OR ||
                                   N->getOpcode() == ISD::ATOMIC_SWAP ||
                                   N->getOpcode() == ISD::ATOMIC_LOAD_MIN ||
                                   N->getOpcode() == ISD::ATOMIC_LOAD_MAX ||
                                   N->getOpcode() == ISD::ATOMIC_LOAD_UMIN ||
                                   N->getOpcode() == ISD::ATOMIC_LOAD_UMAX ||
                                   N->getOpcode() == ISD::ATOMIC_LOAD_UINC_WRAP ||
                                   N->getOpcode() == ISD::ATOMIC_LOAD_UDEC_WRAP)))
      return false;
    // IR admission bounds the legacy path to singlethread monotonic; native
    // OpenCL additionally admits global/local i32 system-monotonic RMW. This
    // instruction is not an acquire/release fence. All rows return the old
    // cell and update the same address.
    // Keep the pointer pair separate from the value/old result. The i64
    // path carries a complete data pair; i32 rows carry one word.
    SDLoc DL(N);
    SDValue Ops[] = {
        CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(1),
        CurDAG->getRegister(LGGPU::S20, MVT::i32), N->getOperand(2),
        CurDAG->getTargetConstant(1, DL, MVT::i32),
        CurDAG->getTargetConstant(0, DL, MVT::i32), N->getOperand(0)};
    unsigned Opcode;
    switch (N->getOpcode()) {
    case ISD::ATOMIC_LOAD_ADD:
      Opcode = ValueType == MVT::i64 ? LGGPU::ATOMIC_V_FLAT_ADD_I64
                                    : LGGPU::ATOMIC_V_FLAT_ADD_I32;
      break;
    case ISD::ATOMIC_LOAD_SUB:
      Opcode = ValueType == MVT::i64 ? LGGPU::ATOMIC_V_FLAT_SUB_I64
                                    : LGGPU::ATOMIC_V_FLAT_SUB_I32;
      break;
    case ISD::ATOMIC_LOAD_UINC_WRAP:
      // The data operand is an unsigned wrap bound, not an amount.
      Opcode = ValueType == MVT::i64 ? LGGPU::ATOMIC_V_FLAT_INC_U64
                                    : LGGPU::ATOMIC_V_FLAT_INC_U32;
      break;
    case ISD::ATOMIC_LOAD_UDEC_WRAP:
      // The data operand is an unsigned wrap bound, not an amount.
      Opcode = ValueType == MVT::i64 ? LGGPU::ATOMIC_V_FLAT_DEC_U64
                                    : LGGPU::ATOMIC_V_FLAT_DEC_U32;
      break;
    case ISD::ATOMIC_LOAD_XOR:
      Opcode = ValueType == MVT::i64 ? LGGPU::ATOMIC_V_FLAT_XOR_B64
                                    : LGGPU::ATOMIC_V_FLAT_XOR_B32;
      break;
    case ISD::ATOMIC_LOAD_AND:
      Opcode = ValueType == MVT::i64 ? LGGPU::ATOMIC_V_FLAT_AND_B64
                                    : LGGPU::ATOMIC_V_FLAT_AND_B32;
      break;
    case ISD::ATOMIC_LOAD_OR:
      Opcode = ValueType == MVT::i64 ? LGGPU::ATOMIC_V_FLAT_OR_B64
                                    : LGGPU::ATOMIC_V_FLAT_OR_B32;
      break;
    case ISD::ATOMIC_SWAP:
      Opcode = ValueType == MVT::i64 ? LGGPU::ATOMIC_V_FLAT_SWAP_B64
                                    : LGGPU::ATOMIC_V_FLAT_SWAP_B32;
      break;
    case ISD::ATOMIC_LOAD_MIN:
      Opcode = ValueType == MVT::i64 ? LGGPU::ATOMIC_V_FLAT_MIN_I64
                                    : LGGPU::ATOMIC_V_FLAT_MIN_I32;
      break;
    case ISD::ATOMIC_LOAD_MAX:
      Opcode = ValueType == MVT::i64 ? LGGPU::ATOMIC_V_FLAT_MAX_I64
                                    : LGGPU::ATOMIC_V_FLAT_MAX_I32;
      break;
    case ISD::ATOMIC_LOAD_UMIN:
      Opcode = ValueType == MVT::i64 ? LGGPU::ATOMIC_V_FLAT_MIN_U64
                                    : LGGPU::ATOMIC_V_FLAT_MIN_U32;
      break;
    case ISD::ATOMIC_LOAD_UMAX:
      Opcode = ValueType == MVT::i64 ? LGGPU::ATOMIC_V_FLAT_MAX_U64
                                    : LGGPU::ATOMIC_V_FLAT_MAX_U32;
      break;
    default: llvm_unreachable("unexpected modelled atomic operation");
    }
    auto *Result = CurDAG->getMachineNode(
        Opcode, DL,
        CurDAG->getVTList(ValueType, MVT::Other), Ops);
    CurDAG->setNodeMemRefs(Result, {Atomic->getMemOperand()});
    ReplaceNode(N, Result);
    return true;
  }
  default:
    return false;
  }
}

bool LGGPUDAGToDAGISel::selectLoadStore(SDNode *N) {
  switch (N->getOpcode()) {
  case ISD::LOAD: {
    auto *Ld = cast<LoadSDNode>(N);
    SDLoc DL(N);
    EVT VT = N->getValueType(0);
    // The *memory* type is what carries the access width -- not the node's
    // value type.  An i8/i16 load is promoted to i32 by the type legalizer, so a
    // value-type check would accept `load i8` and then read four bytes (and
    // `load i64`/`load double` used to reach the register allocator as an i64
    // value in a b32 load and abort in copyPhysReg).  The extension type picks
    // between the ZeroExt (`_u8`/`_u16`) and SignExt (`_i8`/`_i16`) rows: the
    // ISA states one extends with zeros and the other with the sign bit, and
    // the ISA repo's oracle records the hardware measurement (0xff -> 0xff /
    // 0xffffffff).
    unsigned Opcode = 0;
    switch (Ld->getMemoryVT().getSimpleVT().SimpleTy) {
    case MVT::i8:
      Opcode = Ld->getExtensionType() == ISD::SEXTLOAD ? LGGPU::LOAD_V_FLAT_I8
                                                       : LGGPU::LOAD_V_FLAT_U8;
      break;
    case MVT::i16:
    case MVT::f16:
      // f16 shares the half-word row: the bits land in the low half of the
      // register and the extension is unobservable for an f16 interpretation.
      Opcode = Ld->getExtensionType() == ISD::SEXTLOAD ? LGGPU::LOAD_V_FLAT_I16
                                                       : LGGPU::LOAD_V_FLAT_U16;
      break;
    case MVT::i32:
    case MVT::f32:
      Opcode = LGGPU::LOAD_V_FLAT_B32;
      break;
    case MVT::i64:
    case MVT::f64:
      // The b64 row defines a real VGPR pair. Preserve the memory width;
      // selecting b32 here would leave the result's high half undefined.
      Opcode = LGGPU::LOAD_V_FLAT_B64;
      break;
    case MVT::v3i32:
      Opcode = LGGPU::LOAD_V_FLAT_B96;
      break;
    case MVT::v4i32:
    case MVT::v4f32:
      // One full 16-byte payload; never widen the allocation implicitly.
      // v4f32 is the same row with a float view of the four lanes.
      Opcode = LGGPU::LOAD_V_FLAT_B128;
      break;
    default:
      break;
    }
    if (!Opcode)
      return false;
    SDValue Chain = N->getOperand(0);
    SDValue Addr = N->getOperand(1);
    // load_v_flat_*: vd = load [vj8x2], rk8x2, bl1, bl2.  The width rows carry
    // the same operands as the word row, so only the opcode changes.
    // Operand values follow the measured vendor corpus shape
    // (`work/lg200obj/text/obj_*.bin`, vector flat family):
    //   RK8x2 (scalar address pair) == s20-s21 in 100% of occurrences
    //   bl1 (memory behavior control) == 1 in 100% of occurrences
    //   VJ8x2 (flat address) is always an even-aligned pair base
    SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
    SDValue Scalar = CurDAG->getRegister(LGGPU::S20, MVT::i32);
    SDValue Bl1 = CurDAG->getTargetConstant(1, DL, MVT::i32);
    SDValue Bl2 = CurDAG->getTargetConstant(0, DL, MVT::i32);
    // Chain goes LAST: InstrEmitter::countOperands strips a trailing
    // MVT::Other operand, so it never reaches the MachineInstr, while the
    // SDNode still carries the DAG ordering edge.  Dropping it (or leaving
    // it out) severs the chain and kills every memory op before this one.
    SDValue Ops[] = {Pred, Addr, Scalar, Bl1, Bl2, Chain};
    // DAGCombine can fold zext/sext(load i32) into one extending i64 load.
    // The memory instruction still defines just one physical word. Build the
    // high half explicitly; labelling a b32 result i64 creates an invalid
    // scalar-to-tuple COPY after register allocation.
    bool ExtendPair = VT == MVT::i64 && Ld->getMemoryVT().getSizeInBits() <= 32;
    SDVTList VTs = CurDAG->getVTList(ExtendPair ? EVT(MVT::i32) : VT, MVT::Other);
    MachineSDNode *Res = CurDAG->getMachineNode(Opcode, DL, VTs, Ops);
    CurDAG->setNodeMemRefs(Res, {Ld->getMemOperand()});
    if (ExtendPair) {
      SDValue Low(Res, 0);
      SDValue High;
      if (Ld->getExtensionType() == ISD::SEXTLOAD) {
        SDValue Count(CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, MVT::i32,
            {Pred, CurDAG->getTargetConstant(31, DL, MVT::i32)}), 0);
        High = SDValue(CurDAG->getMachineNode(LGGPU::V_SRA_B32, DL, MVT::i32,
            {Pred, Low, Count, CurDAG->getTargetConstant(0, DL, MVT::i32),
             CurDAG->getTargetConstant(0, DL, MVT::i32)}), 0);
      } else {
        High = SDValue(CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, MVT::i32,
            {Pred, CurDAG->getTargetConstant(0, DL, MVT::i32)}), 0);
      }
      SDValue PairOps[] = {
          CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
          Low, CurDAG->getTargetConstant(sub0, DL, MVT::i32),
          High, CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
      SDValue Pair(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL, MVT::i64, PairOps), 0);
      CurDAG->ReplaceAllUsesOfValueWith(SDValue(N, 0), Pair);
      CurDAG->ReplaceAllUsesOfValueWith(SDValue(N, 1), SDValue(Res, 1));
      CurDAG->RemoveDeadNode(N);
    } else {
      ReplaceNode(N, Res);
    }
    return true;
  }
  case ISD::ADDRSPACECAST: {
    // Every address space this target uses is a 64-bit flat address; the
    // generic cast is the identity on a pointer value. libclc's vload/vstore
    // and the conversion tests otherwise reach the selector as this node.
    ReplaceNode(N, N->getOperand(0).getNode());
    return true;
  }
  case ISD::STORE: {
    auto *St = cast<StoreSDNode>(N);
    SDLoc DL(N);
    // Same rule as the load above: the memory type is the access width.  With
    // the b32 row chosen for any width, `store i64` silently wrote only the
    // pair's low half and a truncating `store i8` wrote four bytes; the byte
    // and half rows write exactly the low byte / low half of the value.
    unsigned Opcode = 0;
    switch (St->getMemoryVT().getSimpleVT().SimpleTy) {
    case MVT::i8:
      Opcode = LGGPU::STORE_V_FLAT_B8;
      break;
    case MVT::i16:
    case MVT::f16:
      Opcode = LGGPU::STORE_V_FLAT_B16;
      break;
    case MVT::i32:
    case MVT::f32:
      Opcode = LGGPU::STORE_V_FLAT_B32;
      break;
    case MVT::i64:
    case MVT::f64:
      Opcode = LGGPU::STORE_V_FLAT_B64;
      break;
    case MVT::v3i32:
      Opcode = LGGPU::STORE_V_FLAT_B96;
      break;
    case MVT::v4i32:
    case MVT::v4f32:
    // A pair of 64-bit lanes is the same 16-byte row: the wide-store merge in LGGPUWideLoad builds it when a kernel writes two longs per float4, and without this
    // case the row falls through the switch and the pair is stored as two b64 rows (measured: store-only 3.2 GB/s at b32, 4.5 GB/s at b64, so the full width is
    // worth chasing).
    case MVT::v2i64:
    case MVT::v2f64:
      Opcode = LGGPU::STORE_V_FLAT_B128;
      break;
    default:
      break;
    }
    if (!Opcode)
      return false;
    SDValue Chain = N->getOperand(0);
    SDValue Value = N->getOperand(1);
    SDValue Addr = N->getOperand(2);
    // DAG combining can fold trunc i64->i32 followed by store into a
    // truncating STORE whose value is still a VGPR64 pair. A B8/B16/B32
    // store consumes one physical word, so extract sub0 explicitly. Asking
    // operand-class repair to copy the entire pair into a scalar produces an
    // illegal V_MOV_B32 from a tuple after register allocation.
    if (Value.getValueType() == MVT::i64 &&
        (St->getMemoryVT() == MVT::i8 || St->getMemoryVT() == MVT::i16 ||
         St->getMemoryVT() == MVT::i32))
      Value = CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32, Value);
    // store_v_flat_*: store vj8, [vk8x2], ra8x2, bl1, bl2.  Width rows share
    // the word row's operand shape; only the opcode changes.
    // Same corpus-backed operand values as the load above.
    SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
    SDValue Scalar = CurDAG->getRegister(LGGPU::S20, MVT::i32);
    SDValue Bl1 = CurDAG->getTargetConstant(1, DL, MVT::i32);
    SDValue Bl2 = CurDAG->getTargetConstant(0, DL, MVT::i32);
    // Chain last, same convention as the load above.
    SDValue Ops[] = {Pred, Value, Addr, Scalar, Bl1, Bl2, Chain};
    MachineSDNode *Res = CurDAG->getMachineNode(Opcode, DL,
                                                MVT::Other, Ops);
    CurDAG->setNodeMemRefs(Res, {St->getMemOperand()});
    if (St->getAddressSpace() == 3 ||
        CurDAG->getMachineFunction().getFunction().hasFnAttribute(
            "lggpu-opencl-kernarg-base")) {
      // Software local storage uses flat stores. Complete them before a
      // following local load can observe this group's writes; this is memory
      // ordering, not a work-group barrier or SIMT reconvergence operation.
      // Native OpenCL also stores through the per-work-item private pool
      // (address space 0 after the alloca rewrite), where the same flat-store
      // completion rule must hold before an aliasing load.
      SDValue CheckOps[] = {CurDAG->getTargetConstant(15, DL, MVT::i32),
                            SDValue(Res, 0)};
      SDNode *Check = CurDAG->getMachineNode(LGGPU::CHECK, DL, MVT::Other, CheckOps);
      ReplaceNode(N, Check);
    } else {
      ReplaceNode(N, Res);
    }
    return true;
  }
  default:
    return false;
  }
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
      // 2026-11-07: a per-lane 8x8 tile (64 accumulators) splits the k loop this
      // way and failed with `Cannot select: ch = brcond t327, t319` where t319
      // was `CopyFromReg t0, Register:i1 %27`, while the same kernel with a 4x8
      // tile (32 accumulators) kept the compare in the block and compiled.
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
        SDValue ChkOps[] = {CurDAG->getTargetConstant(completionMask(), DL, MVT::i32), Chain};
        BranchChain = SDValue(CurDAG->getMachineNode(LGGPU::CHECK, DL, MVT::Other, ChkOps), 0);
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
    if (LHS.getValueType() == MVT::i32 && isFirstLaneValue(LHS) &&
        Zero && Zero->isZero() && (CC == ISD::SETEQ || CC == ISD::SETNE)) {
      SDLoc DL(N);
      SDValue BranchChain = Chain;
      if (!chainEndsInCompletionCheck(Chain)) {
         SDValue CheckOps[] = {CurDAG->getTargetConstant(completionMask(), DL, MVT::i32), Chain};
         BranchChain = SDValue(
             CurDAG->getMachineNode(LGGPU::CHECK, DL, MVT::Other, CheckOps), 0);
      }
      SDValue Ops[] = {LHS, Dest, BranchChain};
      ReplaceNode(N, CurDAG->getMachineNode(
          CC == ISD::SETNE ? LGGPU::CB : LGGPU::CZB, DL, MVT::Other, Ops));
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
    unsigned CmpOpc = IsFP ? fcmpOpcodeForCC(InvCC)
                           : (IsI64 ? cmpOpcodeForI64CC(InvCC)
                                    : cmpOpcodeForCC(InvCC));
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
      // pass an extracted `sub0` here: the two halves of an i64 REG_SEQUENCE can
      // be folded into unrelated registers, so "the low half's register" is not
      // the pair the hardware would read.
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
    } else if (LHS.getValueType() == MVT::f64 && RHS.getValueType() == MVT::f64) {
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
    } else if (LHS.getValueType() == MVT::f16 && RHS.getValueType() == MVT::f16) {
      // The half rows read a single 32-bit register each and take the value
      // from its low 16 bits. A half literal likewise carries its IEEE bits
      // in IK32's low half; its immediate row shares the predicate mapping.
      ISD::CondCode InvCC = invertFPCondCode(CC);
      RHS = selfNaNCheckRHS(CurDAG, LHS, RHS, InvCC, DL);
      auto *Literal = dyn_cast<ConstantFPSDNode>(RHS);
      unsigned CmpOpc = Literal ? fcmpRowsForCC(InvCC).F16Imm
                                : fcmpF16OpcodeForCC(InvCC);
      if (!CmpOpc)
        return false;
      if (Literal) {
        APInt Bits = Literal->getValueAPF().bitcastToAPInt();
        SDValue Imm = CurDAG->getTargetConstant(Bits.getZExtValue(), DL, MVT::i32);
        SDValue Ops[] = {Pred, LHS, Imm};
        Mask = SDValue(CurDAG->getMachineNode(CmpOpc, DL, CmpVTs, Ops), 0);
      } else {
        SDValue Ops[] = {Pred, LHS, RHS, Mod2, Clmp1};
        Mask = SDValue(CurDAG->getMachineNode(CmpOpc, DL, CmpVTs, Ops), 0);
      }
    } else if (LHS.getValueType() == MVT::i16 && RHS.getValueType() == MVT::i16) {
      // 16-bit integer compares: the value sits in the low half of a 32-bit
      // register, and every relation has a literal-second-source row, so a
      // constant right-hand side takes the immediate row instead of being
      // materialised into a register first.
      ISD::CondCode InvCC = invertCC(CC);
      auto *Imm = dyn_cast<ConstantSDNode>(RHS);
      uint32_t ImmBits = Imm ? uint32_t(Imm->getZExtValue()) : 0;
      unsigned CmpOpc = Imm ? cmpImmOpcodeForI16CC(InvCC, ImmBits) : 0;
      if (CmpOpc) {
        SDValue ImmOp = CurDAG->getTargetConstant(
            ImmBits, DL, MVT::i32);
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
               LHS.getValueType() == MVT::i1 &&
               RHS.getValueType() == MVT::i1 &&
               (LHS.getOpcode() == ISD::TRUNCATE ||
                RHS.getOpcode() == ISD::TRUNCATE)) {
      // `br i1 (trunc iN W to i1)`: the condition is bit 0 of W.  BR_CC is
      // legal for i1, so DAGCombine keeps that branch as a compare against 0
      // (or against -1, which is i1 true) instead of folding it back into a
      // BRCOND -- and the i1 form has no compare row of its own.  That is
      // D32's remaining half: an ordinary `if (i & 1)` reached selection as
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
        Mask = SDValue(CurDAG->getMachineNode(LGGPU::V_XOR_IMM_B32, DL,
                                              MVT::i32, XorOps),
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
      if (!MaskConst || (!IsHalf && !IsDouble && ClassValue.getValueType() != MVT::f32))
        return false;
      uint32_t MaskBits = uint32_t(MaskConst->getZExtValue());
      // mask = NOT(DAG condition): the class test's own mask, or its complement.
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
      SDValue MaskReg = SDValue(
          CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL,
                                 CurDAG->getVTList(MVT::i32), MovOps),
          0);
      // v_cmpclass: PJ2 = lane gate, GJ11 = the native-width value, GK11 = the class
      // mask, RD8 = the per-lane result mask.
      SDValue CmpOps[] = {Pred, ClassValue, MaskReg, Mod2, Clmp1};
      Mask = SDValue(
          CurDAG->getMachineNode(IsHalf ? LGGPU::V_CMPCLASS_F16
                                       : IsDouble ? LGGPU::V_CMPCLASS_F64
                                                  : LGGPU::V_CMPCLASS_F32,
                                DL, CmpVTs, CmpOps), 0);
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
  // shapes reach here".  The source-level fix is to not build a quad select: the
  // only producer was a guarded region, and the ticket form the record kernel
  // uses has no guard (experiments.md D26).  Until the register classes can
  // build a quad, the honest outcome is the old "Cannot select" diagnostic; a
  // resurrection should start from experiment D27, not from a copy of the dead
  // text.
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
  if (TrueMask && TrueMask->getZExtValue() == 0xffffu &&
      FalseMask && FalseMask->isZero()) {
    if (selectScalarCompare(N, LHS, RHS, CC, 0xffff))
      return true;
  }
  // Integer comparisons use the signed/unsigned rows of the predicate; f32
  // uses the floating-point rows, and here the DAG condition is *not*
  // negated (a select has no fall-through to swap), so the row is the
  // condition's own.  No inversion here: the mask *is* the select condition.
  unsigned CmpOpc = IsFP ? fcmpOpcodeForCC(CC)
                        : IsI16 ? cmpOpcodeForI16CC(CC)
                        : IsI64 ? cmpOpcodeForI64CC(CC) : cmpOpcodeForCC(CC);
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
    if (!K || (CC != ISD::SETEQ && CC != ISD::SETNE)) return false;
    Mask = booleanMask(LHS, DL);
    if (!Mask) {
      if (::getenv("LGGPU_SELECT_TRACE")) {
        errs() << "lggpu-select: no mask for LHS opcode " << LHS->getOperationName(CurDAG)
               << " vt " << LHS.getValueType();
        if (LHS->getNumOperands() > 0)
          errs() << " operand0 vt " << LHS.getOperand(0).getValueType()
                 << " op " << LHS.getOperand(0)->getOperationName(CurDAG);
        errs() << "\n";
      }
      return false;
    }
    if ((CC == ISD::SETEQ) == K->isZero()) {
      SDValue All(CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL, MVT::i32,
          CurDAG->getTargetConstant(0xffffffffu, DL, MVT::i32)), 0);
      Mask = SDValue(CurDAG->getMachineNode(LGGPU::S_XOR_B32, DL,
                                          MVT::i32, {Mask, All}), 0);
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
    case ISD::SETLE:  ImmOpc = LGGPU::V_CMP_IMM_LE_I32; break;
    case ISD::SETGE:  ImmOpc = LGGPU::V_CMP_IMM_GE_I32; break;
    case ISD::SETULE: ImmOpc = LGGPU::V_CMP_IMM_LE_U32; break;
    case ISD::SETUGE: ImmOpc = LGGPU::V_CMP_IMM_GE_U32; break;
    default: break;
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
    SDValue Sel = SDValue(CurDAG->getMachineNode(
        LGGPU::V_SELECT_B32, DL, MVT::i32, {Gate, T, F, Mask, Mod2, Clmp1}), 0);
    ReplaceNode(N, CurDAG->getMachineNode(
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
      return SDValue(CurDAG->getMachineNode(
          LGGPU::V_SELECT_B32, DL, MVT::i32,
          {Gate, T, F, Mask, Mod2, Clmp1}), 0);
    };
    SDValue Lo = SelectWord(sub0), Hi = SelectWord(sub1);
    SDValue Pair[] = {
        CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
        Lo, CurDAG->getTargetConstant(sub0, DL, MVT::i32),
        Hi, CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                        MVT::i64, Pair));
    return true;
  }
  SDValue SelOps[] = {Gate, TrueV, FalseV, Mask, Mod2, Clmp1};
  ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_SELECT_B32, DL, VT, SelOps));
  return true;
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
    SDValue WidthReg(CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL,
                                           MVT::i32, WidthOps), 0);
    SDValue Ops[] = {Value, Offset, WidthReg};
    unsigned ScalarOpcode = Opcode == LGGPU::V_BFE_U32 ? LGGPU::S_BFE_U32
                                                      : LGGPU::S_BFE_I32;
    ReplaceNode(N, CurDAG->getMachineNode(ScalarOpcode, DL, MVT::i32, Ops));
    return;
  }
  // The width is derived during selection.  Emit its register move here;
  // a newly created Constant may be missed by the DAG selection walk.
  SDValue WidthOps[] = {
      CurDAG->getRegister(LGGPU::P0, MVT::i32),
      CurDAG->getTargetConstant(Width, DL, MVT::i32)};
  SDValue WidthReg(CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32,
                                         DL, MVT::i32, WidthOps), 0);
  SDValue Ops[] = {
      CurDAG->getRegister(LGGPU::P0, MVT::i32), Value, Offset, WidthReg,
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
      SDValue Low(CurDAG->getMachineNode(TargetOpcode::COPY_TO_REGCLASS, DL,
          MVT::i32, Source,
          CurDAG->getTargetConstant(LGGPU::VGPRRegClassID, DL, MVT::i32)), 0);
      SDValue Zero(CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, MVT::i32,
          {CurDAG->getRegister(LGGPU::P0, MVT::i32),
           CurDAG->getTargetConstant(0, DL, MVT::i32)}), 0);
      SDValue PairOps[] = {
          CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
          Low, CurDAG->getTargetConstant(sub0, DL, MVT::i32),
          Zero, CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
      // Zero is also a legal choice for ANY_EXTEND's unspecified high half.
      ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                           MVT::i64, PairOps));
      return true;
    }
    if (N->getOpcode() == ISD::ZERO_EXTEND && Source.getValueType() == MVT::i1 &&
        (Source.getOpcode() == ISD::SELECT_CC || Source.getOpcode() == ISD::SETCC)) {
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
        ISD::CondCode CC = cast<CondCodeSDNode>(Source.getOperand(CondIndex))->get();
        if (selectScalarCompare(N, LHS, RHS, CC, 1))
          return true;
        EVT InputVT = LHS.getValueType();
        if (N->getValueType(0) == MVT::i32 && RHS.getValueType() == InputVT &&
            (InputVT == MVT::i16 || InputVT == MVT::i32 || InputVT == MVT::i64) &&
            (CC == ISD::SETEQ || CC == ISD::SETNE)) {
          SDLoc DL(N);
          const bool Half = InputVT == MVT::i16, Wide = InputVT == MVT::i64;
          const bool Equal = CC == ISD::SETEQ;
          SDValue Gate = CurDAG->getRegister(LGGPU::P0, MVT::i32);
          SDValue Zero = CurDAG->getTargetConstant(0, DL, MVT::i32);
          // Signed/unsigned equality predicates are bit-identical. Use the
          // unsigned rows for 0/1 booleans; existing 0xffff masks keep theirs.
          SDValue One(CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL, MVT::i32,
              CurDAG->getTargetConstant(1, DL, MVT::i32)), 0);
          unsigned Opcode;
          SDValue Mask;
          // No 64-bit immediate row: a literal remains a normal i64 value
          // and is materialized into a complete even-based VGPR pair.
          auto *Literal = dyn_cast<ConstantSDNode>(RHS);
          if (Literal && !Wide) {
            Opcode = Half ? (Equal ? LGGPU::V_CMP_IMM_EQ_U16 : LGGPU::V_CMP_IMM_LG_U16)
                          : (Equal ? LGGPU::V_CMP_IMM_EQ_U32 : LGGPU::V_CMP_IMM_LG_U32);
            SDValue Ops[] = {Gate, LHS,
                CurDAG->getTargetConstant(Literal->getZExtValue(), DL, MVT::i32)};
            Mask = SDValue(CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops), 0);
          } else {
            Opcode = Wide ? (Equal ? LGGPU::V_CMP_EQ_U64 : LGGPU::V_CMP_LG_U64)
                          : Half ? (Equal ? LGGPU::V_CMP_EQ_U16 : LGGPU::V_CMP_LG_U16)
                                 : (Equal ? LGGPU::V_CMP_EQ_U32 : LGGPU::V_CMP_LG_U32);
            SDValue Ops[] = {Gate, LHS, RHS, Zero, Zero};
            Mask = SDValue(CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops), 0);
          }
          // The scalar mask represents lanes. V_SELECT consumes it per lane;
          // ANDing its low bit would incorrectly broadcast lane zero's answer.
          SDValue Ops[] = {Gate, One, CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
                           Mask, Zero, Zero};
          ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_SELECT_B32, DL, MVT::i32, Ops));
          return true;
        }
      }
    }
    if (N->getOpcode() == ISD::ZERO_EXTEND && Source.getValueType() == MVT::i1) {
      // A 0/1 boolean is one i32 select against the compare mask.  An i64
      // result is that same word with a zero high half: the value comes from a
      // pointer or 64-bit compare, whose mask is already a lane mask.
      if (N->getValueType(0) == MVT::i32 || N->getValueType(0) == MVT::i64) {
        SDLoc DL(N);
        if (SDValue Mask = booleanMask(Source, DL)) {
          SDValue Gate = CurDAG->getRegister(LGGPU::P0, MVT::i32);
          SDValue Zero = CurDAG->getTargetConstant(0, DL, MVT::i32);
          SDValue One(CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL,
              MVT::i32, CurDAG->getTargetConstant(1, DL, MVT::i32)), 0);
          SDValue Word(CurDAG->getMachineNode(LGGPU::V_SELECT_B32, DL,
              MVT::i32, {Gate, One, CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
                         Mask, Zero, Zero}), 0);
          if (N->getValueType(0) == MVT::i32) {
            ReplaceNode(N, Word.getNode());
            return true;
          }
          SDValue High(CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL,
              MVT::i32, {Gate, Zero}), 0);
          SDValue PairOps[] = {
              CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
              Word, CurDAG->getTargetConstant(sub0, DL, MVT::i32),
              High, CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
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
            selectScalarBitCompare(N, Shift.getOperand(0), Shift.getOperand(1), Clear))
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
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                    N->getOperand(0),
                    CurDAG->getTargetConstant(0xffff, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_AND_IMM_B32,
                                        DL, MVT::i32, Ops));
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
      SDValue One(CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL, MVT::i32,
          CurDAG->getTargetConstant(1, DL, MVT::i32)), 0);
      ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_AND_B32, DL, MVT::i1, Src,
                                           One));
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
    // `trunc i64 to i16` aborted ISel (D35).  Extract the low word first so the
    // value handed to the COPY is a plain 32-bit value, not a subregister view
    // of a 64-bit pair.
    if (N->getValueType(0) == MVT::i16 &&
        N->getOperand(0).getValueType() == MVT::i64) {
      SDLoc DL(N);
      SDValue Word = CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32,
                                                    N->getOperand(0));
      ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::COPY, DL, MVT::i16,
                                            {Word}));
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
      SDValue Word = CurDAG->getTargetExtractSubreg(
          Part, SDLoc(N), MVT::i32, Source);
      ReplaceNode(N, Word.getNode());
      return true;
    }
    return false;
  }

  case ISD::SIGN_EXTEND: {
    if (N->getValueType(0) == MVT::i64 && N->getOperand(0).getValueType() == MVT::i32) {
      SDLoc DL(N);
      SDValue Gate = CurDAG->getRegister(LGGPU::P0, MVT::i32);
      SDValue Low(CurDAG->getMachineNode(TargetOpcode::COPY_TO_REGCLASS, DL,
          MVT::i32, N->getOperand(0),
          CurDAG->getTargetConstant(LGGPU::VGPRRegClassID, DL, MVT::i32)), 0);
      SDValue Count(CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, MVT::i32,
          {Gate, CurDAG->getTargetConstant(31, DL, MVT::i32)}), 0);
      SDValue High(CurDAG->getMachineNode(LGGPU::V_SRA_B32, DL, MVT::i32,
          {Gate, Low, Count, CurDAG->getTargetConstant(0, DL, MVT::i32),
           CurDAG->getTargetConstant(0, DL, MVT::i32)}), 0);
      SDValue Ops[] = {CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
          Low, CurDAG->getTargetConstant(sub0, DL, MVT::i32),
          High, CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL, MVT::i64, Ops));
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
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_SEXT_I32_I16, DL, MVT::i32, Ops));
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
      SDValue Low = CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32, N->getOperand(0));
      SDValue CountOps[] = {Gate, CurDAG->getTargetConstant(31, DL, MVT::i32)};
      SDValue Count(CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, MVT::i32, CountOps), 0);
      SDValue ShiftOps[] = {Gate, Low, Count,
          CurDAG->getTargetConstant(0, DL, MVT::i32),
          CurDAG->getTargetConstant(0, DL, MVT::i32)};
      SDValue High(CurDAG->getMachineNode(LGGPU::V_SRA_B32, DL, MVT::i32, ShiftOps), 0);
      SDValue PairOps[] = {
          CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
          Low, CurDAG->getTargetConstant(sub0, DL, MVT::i32),
          High, CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL, MVT::i64, PairOps));
      return true;
    }
    // `sext (i1 x) to i64` -- a boolean widened to a full 64-bit mask. The input half carries the bit in position 0, so
    // move it to position 31 and shift it back arithmetically: both halves become all-ones or all-zeroes. The old high
    // word must not be copied. Three instructions, and both rows already exist (D33, test/OpenCL/int64_float_cvt.cl).
    if (N->getValueType(0) == MVT::i64 &&
        cast<VTSDNode>(N->getOperand(1))->getVT() == MVT::i1) {
      SDLoc DL(N);
      SDValue Gate = CurDAG->getRegister(LGGPU::P0, MVT::i32);
      SDValue Low = CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32, N->getOperand(0));
      SDValue CountOps[] = {Gate, CurDAG->getTargetConstant(31, DL, MVT::i32)};
      SDValue Count(CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, MVT::i32, CountOps), 0);
      SDValue ShlOps[] = {Gate, Low, Count,
          CurDAG->getTargetConstant(0, DL, MVT::i32),
          CurDAG->getTargetConstant(0, DL, MVT::i32)};
      SDValue Shifted(CurDAG->getMachineNode(LGGPU::V_SLL_B32, DL, MVT::i32, ShlOps), 0);
      SDValue SraOps[] = {Gate, Shifted, Count,
          CurDAG->getTargetConstant(0, DL, MVT::i32),
          CurDAG->getTargetConstant(0, DL, MVT::i32)};
      SDValue Mask(CurDAG->getMachineNode(LGGPU::V_SRA_B32, DL, MVT::i32, SraOps), 0);
      SDValue PairOps[] = {
          CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
          Mask, CurDAG->getTargetConstant(sub0, DL, MVT::i32),
          Mask, CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL, MVT::i64, PairOps));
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
      unsigned Opcode = Narrow == MVT::i8 ? LGGPU::S_SEXT_I32_I8
                                          : LGGPU::S_SEXT_I32_I16;
      SDValue Ops[] = {Shift};
      ReplaceNode(N, CurDAG->getMachineNode(Opcode, SDLoc(N), MVT::i32, Ops));
      return true;
    }
    if (Shift.getOpcode() == ISD::SRA && Shift.getNode()->hasOneUse() &&
        Width > 0 && Width < 32) {
      // Signed BFE shifts arithmetically before extending the extracted
      // field.  Match SRA, never SRL: they differ when offset+width exceeds
      // 32 and the input is negative.  Ordinary i8/i16 extensions below keep
      // their established rows when there is no shift to absorb.
      selectBFE(N, LGGPU::V_BFE_I32, Shift.getOperand(0),
                Shift.getOperand(1), Width);
      return true;
    }
    unsigned Opcode = Narrow == MVT::i8 ? LGGPU::V_SEXT_I32_I8 :
                      Narrow == MVT::i16 ? LGGPU::V_SEXT_I32_I16 : 0;
    if (!Opcode)
      return false;
    SDLoc DL(N);
    SDValue Ops[] = {
        CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(0),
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
      SDValue Ops[] = {
          CurDAG->getRegister(LGGPU::P0, MVT::i32),
          N->getOperand(0), N->getOperand(1), N->getOperand(2),
          CurDAG->getTargetConstant(0, DL, MVT::i32),
          CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_FMA_LEGACY_F32,
                                            DL, MVT::f32, Ops));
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
                Literal->getValueAPF().bitcastToAPInt().getZExtValue(),
                DL, MVT::i32), N->getOperand(2)};
        ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_MAC_IMM_F32, DL,
                                            MVT::f32, ImmOps));
        return true;
      }
      SDValue MacOps[] = {
          CurDAG->getRegister(LGGPU::P0, MVT::i32),
          N->getOperand(0), N->getOperand(1),
          CurDAG->getTargetConstant(0, DL, MVT::i32),
          CurDAG->getTargetConstant(0, DL, MVT::i32), N->getOperand(2)};
      ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_MAC_F32, DL,
                                            MVT::f32, MacOps));
      return true;
    }
    SDValue Ops[] = {
        CurDAG->getRegister(LGGPU::P0, MVT::i32),
        N->getOperand(0), N->getOperand(1), N->getOperand(2),
        CurDAG->getTargetConstant(0, DL, MVT::i32),
        CurDAG->getTargetConstant(0, DL, MVT::i32)};
    const unsigned Opcode = F64 ? LGGPU::V_FMA_F64 : LGGPU::V_FMA_F32;
    ReplaceNode(N, CurDAG->getMachineNode(
                       Opcode, DL,
                       N->getValueType(0), Ops));
    return true;
  }

  case ISD::FDIV: {
    // These instructions are estimates, not correctly rounded division.
    // Require every fast-math permission on the division so a lone `arcp`
    // (which only permits rewriting a/b as a*(1/b)) cannot select them.
    const EVT VT = N->getValueType(0);
    const bool F64 = VT == MVT::f64;
    const SDNodeFlags F = N->getFlags();
    // `contract` is deliberately NOT required: it licenses FMA formation, which has nothing to do with whether a reciprocal is allowed to be an
    // estimate.  Requiring it meant that `-cl-fast-relaxed-math`, which sets every other permission, still could not select V_RCP_F32 -- measured
    // 2026-11-14 with the IR showing `fdiv reassoc nnan ninf nsz arcp afn`, i.e. all six permissions that do matter were already there.  The
    // remaining six are what make the estimate sound.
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
    SDValue Ops[] = {
        CurDAG->getRegister(LGGPU::P0, MVT::i32), Src,
        CurDAG->getTargetConstant(0, DL, MVT::i32),
        CurDAG->getTargetConstant(0, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, VT, Ops));
    return true;
  }

  case ISD::SINT_TO_FP: case ISD::UINT_TO_FP:
  case ISD::FP_TO_SINT: case ISD::FP_TO_UINT: {
    // One 32-bit source and one 32-bit result, with the same predicate and
    // modifier fields.  Check both types before selecting a conversion row.
    const bool ToFP = N->getOpcode() == ISD::SINT_TO_FP ||
                      N->getOpcode() == ISD::UINT_TO_FP;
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
    default: llvm_unreachable("conversion operation checked above");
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
        IsByte = Shift && (Shift->getZExtValue() == 8 ||
                          Shift->getZExtValue() == 16 ||
                          Shift->getZExtValue() == 24);
        if (IsByte) {
          Index = Shift->getZExtValue() / 8;
          IsByte = Masked || Index == 3;
          Byte = Byte.getOperand(0);
        }
      }
      if (IsByte) {
        static const unsigned Rows[] = {LGGPU::V_FCVT_F32_U80,
                                       LGGPU::V_FCVT_F32_U81,
                                       LGGPU::V_FCVT_F32_U82,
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
    // RPI is excluded from ceil and roundeven: KCD returned -2 for -1.75, so its name
    // does not justify using it for ceil (which must return -1). KCD also
    // returned 3 for 2.5, excluding roundeven (which must return 2).
    if (N->getOpcode() == ISD::FP_TO_SINT && !F64 &&
        Src.getOpcode() == ISD::FFLOOR && Src.getNode()->hasOneUse() &&
        CurDAG->getDenormalMode(SrcVT).Input == DenormalMode::IEEE) {
      Opcode = LGGPU::V_FCVT_I32FLR_F32;
      Src = Src.getOperand(0);
    }
    SDLoc DL(N);
    SDValue Ops[] = {
        CurDAG->getRegister(LGGPU::P0, MVT::i32), Src,
        CurDAG->getTargetConstant(0, DL, MVT::i32),
        CurDAG->getTargetConstant(0, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, N->getValueType(0), Ops));
    return true;
  }

  case ISD::BITREVERSE: case ISD::ABS: case ISD::CTLZ_ZERO_UNDEF:
  case ISD::CTTZ_ZERO_UNDEF: case ISD::CTPOP:
  case ISD::FABS: case ISD::FEXP2:
  case ISD::FLOG2: case ISD::FCEIL:
  case ISD::FFLOOR: case ISD::FTRUNC: case ISD::FROUNDEVEN:
  case ISD::FSQRT: {
    // Unary vector shape: PJ2, GJ11, mod2, clmp1, with VD8 as the implicit
    // result.  The bit operations are i32; all FP operations are f32.
    EVT VT = N->getValueType(0);
    bool IsFP = N->getOpcode() == ISD::FABS ||
                N->getOpcode() == ISD::FEXP2 ||
                N->getOpcode() == ISD::FLOG2 ||
                N->getOpcode() == ISD::FCEIL ||
                N->getOpcode() == ISD::FFLOOR ||
                N->getOpcode() == ISD::FTRUNC ||
                N->getOpcode() == ISD::FROUNDEVEN ||
                N->getOpcode() == ISD::FSQRT;
    if (N->getOpcode() == ISD::FABS && VT == MVT::f64) {
      // f64 absolute value clears only the sign bit of the *high* half; the low
      // half is carried through.  (The f32 row is a hardware unary row.)
      SDLoc DL(N);
      SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
      SDValue Mask = CurDAG->getTargetConstant(0x7fffffffu, DL, MVT::i32);
      SDValue Lo = CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32,
                                                  N->getOperand(0));
      SDValue Hi = CurDAG->getTargetExtractSubreg(sub1, DL, MVT::i32,
                                                  N->getOperand(0));
      SDValue Ops[] = {Pred, Hi, Mask};
      SDValue NewHi =
          SDValue(CurDAG->getMachineNode(LGGPU::V_AND_IMM_B32, DL, MVT::i32,
                                         Ops),
                  0);
      ReplaceNode(N, buildF64Pair(CurDAG, DL, Lo, NewHi).getNode());
      return true;
    }
    if (IsFP && VT == MVT::f64) {
      // Unary f64 rows share a pair input and pair output. SQRT is an
      // approximation: never use it for a correctly rounded intrinsic.
      unsigned Op64 = 0;
      switch (N->getOpcode()) {
      case ISD::FCEIL: Op64 = LGGPU::V_CEIL_F64; break;
      case ISD::FFLOOR: Op64 = LGGPU::V_FLOOR_F64; break;
      case ISD::FTRUNC: Op64 = LGGPU::V_TRUNC_F64; break;
      case ISD::FROUNDEVEN: Op64 = LGGPU::V_RNDNE_F64; break;
      case ISD::FSQRT: {
        const SDNodeFlags F = N->getFlags();
        if (F.hasAllowReciprocal() && F.hasApproximateFuncs() &&
            F.hasNoNaNs() && F.hasNoInfs() && F.hasNoSignedZeros() &&
            F.hasAllowReassociation() && F.hasAllowContract() &&
            CurDAG->getDenormalMode(VT).Input == DenormalMode::IEEE)
          Op64 = LGGPU::V_SQRT_F64;
        break;
      }
      default: break;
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
            B = CurDAG->getTargetConstant(uint32_t(0u - uint32_t(K->getZExtValue())),
                                          DL, MVT::i32);
            break;
          }
      }
      if (A && B) {
        if (isFirstLaneValue(A) && isFirstLaneValue(B)) {
          SDValue Ops[] = {A, B};
          ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_ABSDIFF_I32, DL, MVT::i32, Ops));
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
            SDValue Ops[] = {Value, CurDAG->getTargetConstant(
                uint32_t(Literal->getZExtValue()), DL, MVT::i32)};
            ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_ABSDIFF_IMM_I32,
                                                  DL, MVT::i32, Ops));
            return true;
          }
          SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), Value,
              CurDAG->getTargetConstant(uint32_t(Literal->getZExtValue()), DL, MVT::i32)};
          ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_ABSDIFF_IMM_I32, DL, MVT::i32, Ops));
          return true;
        }
        SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), A, B,
            CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
            CurDAG->getTargetConstant(0, DL, MVT::i32),
            CurDAG->getTargetConstant(0, DL, MVT::i32)};
        ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_ABSDIFF_I32, DL, MVT::i32, Ops));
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
        case ISD::CTPOP: Opcode = LGGPU::V_BCNT0_U32; break;
        case ISD::CTLZ_ZERO_UNDEF: Opcode = LGGPU::V_CLO_U32; break;
        case ISD::CTTZ_ZERO_UNDEF: Opcode = LGGPU::V_CTO_U32; break;
        default: llvm_unreachable("count operation checked above");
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
        if (Sign.getOpcode() != ISD::SRA ||
            !Sign.getNode()->hasOneUse() || Sign.getOperand(0) != A)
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
      case LGGPU::V_ABS_I32: ScalarOpcode = LGGPU::S_ABS_I32; break;
      case LGGPU::V_BFREV_B32: ScalarOpcode = LGGPU::S_BFREV_B32; break;
      case LGGPU::V_BCNT1_U32: ScalarOpcode = LGGPU::S_BCNT_1_B32; break;
      case LGGPU::V_BCNT0_U32: ScalarOpcode = LGGPU::S_BCNT_0_B32; break;
      // These DAG nodes have zero-undef semantics: no zero-input promise.
      case LGGPU::V_CLZ_U32: ScalarOpcode = LGGPU::S_CLZ_B32; break;
      case LGGPU::V_CTZ_U32: ScalarOpcode = LGGPU::S_CTZ_B32; break;
      // The earlier complete complement match exposes the original lane
      // value for one-bit runs, without emitting a separate scalar NOT.
      case LGGPU::V_CLO_U32: ScalarOpcode = LGGPU::S_CLO_B32; break;
      case LGGPU::V_CTO_U32: ScalarOpcode = LGGPU::S_CTO_B32; break;
      // The earlier sign-normalization match retains its original lane
      // input and zero-undef domain (neither zero nor all ones).
      case LGGPU::V_CLB_U32: ScalarOpcode = LGGPU::S_CLB_B32; break;
      default: break;
      }
      if (ScalarOpcode) {
        SDValue ScalarOps[] = {Src};
        ReplaceNode(N, CurDAG->getMachineNode(ScalarOpcode, DL, VT, ScalarOps));
        return true;
      }
    }
    SDValue Ops[] = {
        CurDAG->getRegister(LGGPU::P0, MVT::i32), Src,
        CurDAG->getTargetConstant(0, DL, MVT::i32),
        CurDAG->getTargetConstant(0, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, VT, Ops));
    return true;
  }

  case ISD::FSHR: {
    // `llvm.fshr.i32(a, b, s)` concatenates a:b and shifts right by s; the
    // catalogue's `v_bitalign_b32(lo, hi, n)` is `((hi << 32) | lo) >> (n & 31)`
    // (ISA oracle, cases 0/1/4).  So a is the high half, b the low half, and the
    // count passes straight through -- the masked count is the row's own
    // behaviour, not something the selector reproduces.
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
    SDValue Ops[] = {Pred, N->getOperand(1), N->getOperand(0), Count,
                     Mod2, Clmp1};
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
    SDValue Mant = SDValue(
        CurDAG->getMachineNode(F64 ? LGGPU::V_FREXP_MANT_F64
                                  : LGGPU::V_FREXP_MANT_F32, DL, MantVT, Ops), 0);
    SDValue Exp = SDValue(
        CurDAG->getMachineNode(F64 ? LGGPU::V_FREXP_EXP_I32_F64
                                  : LGGPU::V_FREXP_EXP_I32_F32, DL, MVT::i32, Ops), 0);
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
          // with, so v4f32 <-> v4i32 is the same register copy.  Without this the
          // cast is unselectable, which is what a kernel that loads an int4 and
          // uses it as float4 hits (journal section 97).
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
    SDValue Mask = CurDAG->getTargetConstant(
        Neg ? 0x80000000u : 0x7fffffffu, DL, MVT::i32);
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
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                    N->getOperand(0),
                    CurDAG->getTargetConstant(0, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_PACK_IMM_F16RTZ_F32,
                                        DL, MVT::f16, Ops));
    return true;
  }

  case ISD::FP_EXTEND:
  case ISD::FP_ROUND: {
    // Widening and narrowing between the three floating-point widths.  `fpext`
    // f32->f64 reads one register and writes a pair (`v_fcvt_f64_f32`), and
    // `fptrunc` is the other way round (`v_fcvt_f32_f64`); half <-> float is the
    // same shape at one register (`v_fcvt_f32_f16` widens, `v_fcvt_f16_f32`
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

// The zero-accumulator 8816 MMA forms: A and B are the same constant
// repeated-word quads, and ZERO is the explicitly requested accumulator, not
// an untracked old destination.  The result quad keeps all four words live even
// when one channel is consumed, and the chain orders the MMA with the
// execution-mask transitions.
bool LGGPUDAGToDAGISel::selectMMA8816Zero(SDNode *N) {
  auto *ID = dyn_cast<ConstantSDNode>(N->getOperand(1));
  if (!ID)
    return false;
  unsigned Opcode = 0;
  switch (ID->getZExtValue()) {
  case Intrinsic::lggpu_mma_8816_i8_i8_zero:
    Opcode = LGGPU::V_MMA_8816_I8_I8_I32;
    break;
  case Intrinsic::lggpu_mma_8816_i8_u8_zero:
    Opcode = LGGPU::V_MMA_8816_I8_U8_I32;
    break;
  case Intrinsic::lggpu_mma_8816_u8_i8_zero:
    Opcode = LGGPU::V_MMA_8816_U8_I8_I32;
    break;
  case Intrinsic::lggpu_mma_8816_u8_u8_zero:
    Opcode = LGGPU::V_MMA_8816_U8_U8_I32;
    break;
  default: break;
  }
  if (!Opcode)
    return false;
  SDLoc DL(N);
  SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                  N->getOperand(2), N->getOperand(3),
                  CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
                  CurDAG->getTargetConstant(0, DL, MVT::i32),
                  CurDAG->getTargetConstant(0, DL, MVT::i32), N->getOperand(0)};
  ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL,
      CurDAG->getVTList(MVT::v4i32, MVT::Other), Ops));
  return true;
}

// Wide scalar flat loads: keep both address words live as one SGPR64 pair.
// The raw probe uses offset ZERO + literal zero; no vector address is encoded
// as scalar.
bool LGGPUDAGToDAGISel::selectScalarFlatLoad(SDNode *N, ConstantSDNode *ID) {
  if (!ID)
    return false;
  unsigned Opcode = 0;
  switch (ID->getZExtValue()) {
  case Intrinsic::lggpu_load_scalar_flat_w1: Opcode = LGGPU::LOAD_S_FLAT_W1; break;
  case Intrinsic::lggpu_load_scalar_flat_w2: Opcode = LGGPU::LOAD_S_FLAT_W2; break;
  case Intrinsic::lggpu_load_scalar_flat_w4: Opcode = LGGPU::LOAD_S_FLAT_W4; break;
  case Intrinsic::lggpu_load_scalar_flat_w8: Opcode = LGGPU::LOAD_S_FLAT_W8; break;
  case Intrinsic::lggpu_load_scalar_flat_w16: Opcode = LGGPU::LOAD_S_FLAT_W16; break;
  default: return false;
  }
  SDLoc DL(N);
  SDValue Address = readFirstLaneI64(N->getOperand(2), DL);
  SDValue Ops[] = {Address, CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
                   CurDAG->getTargetConstant(0, DL, MVT::i32),
                   N->getOperand(0)};
  ReplaceNode(N, CurDAG->getMachineNode(
      Opcode, DL, CurDAG->getVTList(N->getValueType(0), MVT::Other), Ops));
  return true;
}

bool LGGPUDAGToDAGISel::selectIntrinsicWithChain(SDNode *N) {
  // Raw SM accesses carry a chain even though their address is an integer
  // byte offset. Keep store/load ordering; this does not assign SM to LDS.
  auto *ID = dyn_cast<ConstantSDNode>(N->getOperand(1));
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_set_exec_mask) {
    auto *Mask = dyn_cast<ConstantSDNode>(N->getOperand(2));
    if (!Mask)
      report_fatal_error("LGGPU execution mask must be a literal i32");
    SDValue Ops[] = {CurDAG->getTargetConstant(Mask->getZExtValue(), SDLoc(N), MVT::i32),
                    N->getOperand(0)};
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::SET_EXEC_MASK, SDLoc(N), MVT::Other, Ops));
    return true;
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_workitem_id) {
    // v0 holds the work-item id the dispatch preloaded: 0..31 for a one-wave group, and
    // 0..255 for a 256-thread one.  Anchoring the copy at the entry node and marking v0
    // live-in is what keeps the allocator from treating it as free before this point.
    MachineFunction &MF = CurDAG->getMachineFunction();
    // v0 is preloaded by the dispatch for the whole wave, so it is genuinely available in every
    // block -- and it has to be declared that way.  Declaring it live-in on the entry block alone
    // is not enough: the COPY is a value node anchored to the entry chain, and the scheduler may
    // sink it into a later block, where the verifier then rejects it as an undefined physical
    // register.  That is D38: `for (i<256) acc += (int)(P[i] & 255u);` failed with
    // "%N:vgpr = COPY $v0" in the .exit block while the float-accumulating version of the same
    // loop compiled, because only the integer form's copy got sunk.
    // LGGPURegisterInfo reserves v0 for exactly these functions, so the blanket live-in is legal:
    // the machine verifier rejects an *allocatable* live-in on a non-entry block, and every
    // `--abi 5` kernel used to abort there.
    for (MachineBasicBlock &MBB : MF)
      if (!MBB.isLiveIn(LGGPU::V0))
        MBB.addLiveIn(LGGPU::V0);
    SDValue Value = CurDAG->getCopyFromReg(CurDAG->getEntryNode(), SDLoc(N),
                                           LGGPU::V0, MVT::i32);
    ReplaceNode(N, Value.getNode());
    return true;
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_thread_id) {
    // The chain ties the observation to preceding mask changes. Pure
    // arithmetic consuming this value then inherits the same ordering.
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(0)};
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_THREADID_U32, SDLoc(N),
        CurDAG->getVTList(MVT::i32, MVT::Other), Ops));
    return true;
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_getreg) {
    SDLoc DL(N);
    // INTRINSIC_W_CHAIN: operand 0 is the id, operand 1 the chain, operand
    // 2 the first argument.
    auto *Sel = dyn_cast<ConstantSDNode>(N->getOperand(2));
    if (!Sel)
      report_fatal_error("LGGPU environment read requires a literal selector");
    // Result (operand 0) is the VGPR the pseudo copies S0 into; operand 1
    // is the selector, operand 2 keeps the incoming chain.
    SDValue Ops[] = {
        CurDAG->getTargetConstant(uint32_t(Sel->getZExtValue()), DL, MVT::i32),
        N->getOperand(0)};
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::READ_ENV_REG, DL,
        CurDAG->getVTList(MVT::i32, MVT::Other), Ops));
    return true;
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_getsgpr) {
    SDLoc DL(N);
    // Same shape as the environment read: operand 0 is the id, operand 1 the
    // chain, operand 2 the literal SGPR number.
    auto *Sel = dyn_cast<ConstantSDNode>(N->getOperand(2));
    if (!Sel)
      report_fatal_error("LGGPU user SGPR read requires a literal index");
    // The field is six bits wide -- the assembler encodes s40 and s63 without complaint -- so
    // the old s0-s31 limit was guessing, not encoding.  The vendor's kernel reads s40-s43
    // before writing them, which is above that limit and out of reach because of it
    // (journal 842).
    if (Sel->getZExtValue() > 63)
      report_fatal_error("LGGPU user SGPR read covers s0-s63 only");
    SDValue Ops[] = {CurDAG->getTargetConstant(uint32_t(Sel->getZExtValue()), DL,
                                               MVT::i32),
                     N->getOperand(0)};
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::READ_SGPR, DL,
        CurDAG->getVTList(MVT::i32, MVT::Other), Ops));
    return true;
  }
  if (selectMMA8816Zero(N))
    return true;
  if (ID) {
    // In-place window forms. The hardware's accumulator is the 32-word
    // window at V64 and the destination is that same window, so an
    // accumulate leaves the running sum in place; the register mask narrows
    // to exactly that window instead of killing every VGPR. A and B are the
    // same constant repeated-word quads the C=A form accepts.
    // Window word readback. The window form above returns word zero only,
    // while the measured layout (loonggpu-re/authority/lg200/encoding.md:
    // row = reg/8, col = (reg%8)/2, all 32 dwords distinct, one MMA covers
    // 32x32x16) means a kernel needs the other 31 words too. The index is a
    // constant so the physical register is fixed at selection time, and the
    // call is side-effecting so its chain lands after the MMA that wrote the
    // window.
    const bool WordIsWin2 =
        ID->getZExtValue() ==
        Intrinsic::lggpu_mma_323216_acc_win2_word;
    const bool WordIsWin3 =
        ID->getZExtValue() ==
        Intrinsic::lggpu_mma_323216_acc_win3_word;
    const bool WordIsWin4 =
        ID->getZExtValue() ==
        Intrinsic::lggpu_mma_323216_acc_win4_word;
    if (ID->getZExtValue() ==
            Intrinsic::lggpu_mma_323216_acc_win_word ||
        WordIsWin2 || WordIsWin3 || WordIsWin4) {
      SDLoc DL(N);
      MachineFunction &MF = CurDAG->getMachineFunction();
      const unsigned WindowBase =
          WordIsWin4 ? LGGPU::V160
                     : (WordIsWin3 ? LGGPU::V128
                                   : (WordIsWin2 ? LGGPU::V96
                                                 : LGGPU::V64));
      if (N->getNumOperands() < 3 || !isa<ConstantSDNode>(N->getOperand(2)))
        report_fatal_error(
            "MMA323216 acc.win.word requires a constant window index", false);
      unsigned Index = cast<ConstantSDNode>(N->getOperand(2))->getZExtValue();
      if (Index > 31)
        report_fatal_error(
            "MMA323216 acc.win.word index outside the V64..V95 window",
            false);
      unsigned Reg = WindowBase + Index;
      if (!MF.front().isLiveIn(Reg))
        MF.front().addLiveIn(Reg);
      SDValue Word =
          CurDAG->getCopyFromReg(N->getOperand(0), DL, Reg, MVT::i32);
      SDValue Results[] = {Word, N->getOperand(0)};
      CurDAG->ReplaceAllUsesWith(N, Results);
      CurDAG->RemoveDeadNode(N);
      return true;
    }
    unsigned WinOpcode = 0;
    switch (ID->getZExtValue()) {
    case Intrinsic::lggpu_mma_323216_i8_i8_acc_win:
      WinOpcode = LGGPU::MMA323216_I8_I8_ACC_WIN;
      break;
    case Intrinsic::lggpu_mma_323216_i8_u8_acc_win:
      WinOpcode = LGGPU::MMA323216_I8_U8_ACC_WIN;
      break;
    case Intrinsic::lggpu_mma_323216_u8_i8_acc_win:
      WinOpcode = LGGPU::MMA323216_U8_I8_ACC_WIN;
      break;
    case Intrinsic::lggpu_mma_323216_u8_u8_acc_win:
      WinOpcode = LGGPU::MMA323216_U8_U8_ACC_WIN;
      break;
    case Intrinsic::lggpu_mma_323216_i8_i8_acc_win2:
      WinOpcode = LGGPU::MMA323216_I8_I8_ACC_WIN2;
      break;
    case Intrinsic::lggpu_mma_323216_i8_u8_acc_win2:
      WinOpcode = LGGPU::MMA323216_I8_U8_ACC_WIN2;
      break;
    case Intrinsic::lggpu_mma_323216_u8_i8_acc_win2:
      WinOpcode = LGGPU::MMA323216_U8_I8_ACC_WIN2;
      break;
    case Intrinsic::lggpu_mma_323216_u8_u8_acc_win2:
      WinOpcode = LGGPU::MMA323216_U8_U8_ACC_WIN2;
      break;
    case Intrinsic::lggpu_mma_323216_i8_i8_acc_win3:
      WinOpcode = LGGPU::MMA323216_I8_I8_ACC_WIN3;
      break;
    case Intrinsic::lggpu_mma_323216_u8_u8_acc_win3:
      WinOpcode = LGGPU::MMA323216_U8_U8_ACC_WIN3;
      break;
    case Intrinsic::lggpu_mma_323216_i8_i8_acc_win4:
      WinOpcode = LGGPU::MMA323216_I8_I8_ACC_WIN4;
      break;
    case Intrinsic::lggpu_mma_323216_u8_u8_acc_win4:
      WinOpcode = LGGPU::MMA323216_U8_U8_ACC_WIN4;
      break;
    default: break;
    }
    // Which physical 32-word window this call accumulates into. The ISA takes
    // the base from GA11; only the pseudo opcode decides it here.
    const unsigned WindowBase =
        mmaWindowBase((Intrinsic::ID)ID->getZExtValue());
    bool ZeroWindow =
        ID->getZExtValue() == Intrinsic::lggpu_mma_323216_acc_zero ||
        ID->getZExtValue() == Intrinsic::lggpu_mma_323216_acc_win2_zero ||
        ID->getZExtValue() == Intrinsic::lggpu_mma_323216_acc_win3_zero ||
        ID->getZExtValue() == Intrinsic::lggpu_mma_323216_acc_win4_zero;
    bool FillWindow =
        ID->getZExtValue() == Intrinsic::lggpu_mma_323216_acc_fill ||
        ID->getZExtValue() == Intrinsic::lggpu_mma_323216_acc_win2_fill ||
        ID->getZExtValue() == Intrinsic::lggpu_mma_323216_acc_win3_fill ||
        ID->getZExtValue() == Intrinsic::lggpu_mma_323216_acc_win4_fill;
    if (WinOpcode || ZeroWindow || FillWindow) {
      SDLoc DL(N);
      MachineFunction &MF = CurDAG->getMachineFunction();
      SDValue Chain = N->getOperand(0);
      // Materialise every staged word after the incoming chain, so nothing
      // observed by the tensor unit is set up before the mask transition.
      auto StageWord = [&](uint32_t Word) {
        SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                         CurDAG->getTargetConstant(Word, DL, MVT::i32), Chain};
        SDNode *Move = CurDAG->getMachineNode(
            LGGPU::V_MOV_IMM_B32, DL, CurDAG->getVTList(MVT::i32, MVT::Other),
            Ops);
        Chain = SDValue(Move, 1);
        return SDValue(Move, 0);
      };
      if (ZeroWindow || FillWindow) {
        // Intrinsic nodes carry (chain, intrinsic-id, args...), so the fill
        // word is operand 2, not operand 1.
        if (FillWindow && N->getNumOperands() > 2 &&
            !isa<ConstantSDNode>(N->getOperand(2)))
          report_fatal_error("MMA323216 acc.fill requires a constant word",
                             false);
        uint32_t Word =
            FillWindow ? cast<ConstantSDNode>(N->getOperand(2))->getZExtValue()
                       : 0;
        SDValue Staged = StageWord(Word);
        for (unsigned I = 0; I != 32; ++I)
          Chain = CurDAG->getCopyToReg(Chain, DL, WindowBase + I, Staged);
        ReplaceNode(N, Chain.getNode());
        return true;
      }
      auto StageQuad = [&](SDValue Value) {
        // If conversion guards a load that feeds a row with a select whose
        // other arm is undef: the interpreter re-emits the block once with a
        // single mask for the whole wave, so the value is only meaningful
        // where the guard held, and the tensor unit needs the quad itself.
        // Looking through that select is what lets a row live inside a guard
        // -- the shape a wave-owned work item needs
        // (journal/lg200/wave-concurrency-20261106.md section 14).
        // If conversion guards a load that feeds a row, so the quad arrives as
        // a select whose other arm is the placeholder for "guard false":
        // undef, or the staged zero. The tensor unit needs the load itself,
        // and the interpreter re-emits the row with one mask for the whole
        // wave, so the value is only meaningful where the guard held
        // (journal/lg200/wave-concurrency-20261106.md section 14).
        for (unsigned Depth = 0; Depth != 4; ++Depth) {
          SDValue TrueArm, FalseArm;
          if (Value.getOpcode() == ISD::SELECT ||
              Value.getOpcode() == ISD::VSELECT) {
            TrueArm = Value.getOperand(1);
            FalseArm = Value.getOperand(2);
          } else if (Value.getOpcode() == ISD::SELECT_CC) {
            // A comparison folded into the select: lhs, rhs, true, false, cc.
            TrueArm = Value.getOperand(2);
            FalseArm = Value.getOperand(3);
          } else {
            break;
          }
          const bool TrueIsQuad = TrueArm.getOpcode() == ISD::LOAD &&
                                  TrueArm.getValueType() == MVT::v4i32;
          const bool FalseIsQuad = FalseArm.getOpcode() == ISD::LOAD &&
                                   FalseArm.getValueType() == MVT::v4i32;
          if (TrueIsQuad && !FalseIsQuad)
            Value = TrueArm;
          else if (FalseIsQuad && !TrueIsQuad)
            Value = FalseArm;
          else if (FalseArm.isUndef())
            Value = TrueArm;
          else if (TrueArm.isUndef())
            Value = FalseArm;
          else if (TrueIsQuad && FalseIsQuad &&
                   Value.getOpcode() == ISD::SELECT_CC) {
            // Both arms are vector loads: the guard decides *which row* the
            // row reads, so select the address and issue one load from it.
            // Selecting the value instead needs a v4i32 select, which this
            // backend does not model at all
            // (journal/lg200/wave-concurrency-20261106.md section 17).
            auto *LA = cast<LoadSDNode>(TrueArm.getNode());
            auto *LB = cast<LoadSDNode>(FalseArm.getNode());
            SDValue Ptr = CurDAG->getSelectCC(
                DL, Value.getOperand(0), Value.getOperand(1),
                LA->getBasePtr(), LB->getBasePtr(),
                cast<CondCodeSDNode>(Value.getOperand(4))->get());
            Value = CurDAG->getLoad(MVT::v4i32, DL, LA->getChain(), Ptr,
                                    LA->getMemOperand());
          } else
            break;
        }
        // The published form is a constant splat, materialised as one MOV per
        // word. A four-element BUILD_VECTOR is bound word by word instead,
        // which is what lets a kernel feed real matrix data through ordinary
        // loads (D25 in loonggpu-re/authority/lg200/experiments.md). Anything
        // else still fails loudly rather than silently computing garbage.
        SDValue Stages[4];
        auto StageConstant = [&](uint32_t Bits) {
          for (unsigned I = 0; I != 4; ++I)
            Stages[I] = StageWord(Bits);
        };
        if (auto *Words = dyn_cast<BuildVectorSDNode>(Value)) {
          if (auto *Splat = Words->getConstantSplatNode())
            StageConstant(Splat->getZExtValue());
          else if (Words->getNumOperands() == 4)
            for (unsigned I = 0; I != 4; ++I)
              Stages[I] = Words->getOperand(I);
          else
            report_fatal_error("MMA323216 window form requires a word quad",
                               false);
        } else if (auto *Word = dyn_cast<ConstantSDNode>(Value)) {
          StageConstant(Word->getZExtValue());
        } else if (Value.getOpcode() == ISD::LOAD &&
                   Value.getValueType() == MVT::v4i32) {
          // A four-word vector load already lands the quad in one VGPR128
          // group, which is exactly what the pseudo takes. Feeding it
          // straight through is what keeps the operands off the MMA's
          // critical path: the element-by-element form costs four scalar
          // loads plus the address arithmetic, and the `check k vm vs` that
          // guards them sits immediately before the MMA (journal: 17
          // instructions per MMA, 8 of them loads).
          auto *LD = cast<LoadSDNode>(Value);
          if (LD->getAlign() < Align(16))
            report_fatal_error("MMA323216 vector operand load needs align 16",
                               false);
          return Value;
        } else {
          report_fatal_error("MMA323216 window form requires a word quad",
                             false);
        }
        SDValue Pairs[2];
        for (unsigned I = 0; I != 2; ++I) {
          SDValue Words[] = {
              CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
              Stages[2 * I], CurDAG->getTargetConstant(sub0, DL, MVT::i32),
              Stages[2 * I + 1], CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
          Pairs[I] = SDValue(CurDAG->getMachineNode(
              TargetOpcode::REG_SEQUENCE, DL, MVT::i64, Words), 0);
        }
        SDValue Quad[] = {
            CurDAG->getTargetConstant(LGGPU::VGPR128RegClassID, DL, MVT::i32),
            Pairs[0], CurDAG->getTargetConstant(sublo64, DL, MVT::i32),
            Pairs[1], CurDAG->getTargetConstant(subhi64, DL, MVT::i32)};
        return SDValue(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                              MVT::v4i32, Quad), 0);
      };
      // Take the two word quads in operand order; anything else on the
      // intrinsic node (the chain) is not part of the accumulator contract.
      SmallVector<SDValue, 2> Quads;
      for (unsigned I = 1; I != N->getNumOperands(); ++I)
        if (N->getOperand(I).getValueType() == MVT::v4i32)
          Quads.push_back(StageQuad(N->getOperand(I)));
      if (Quads.size() != 2)
        report_fatal_error("MMA323216 window form needs two word quads", false);
      SDValue A = Quads[0], B = Quads[1];
      // The pseudo names the whole window in Uses/Defs, so it needs no
      // catch-all register mask: the mask would kill the very word this
      // form reads back.
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), A, B, Chain};
      SDNode *MMA = CurDAG->getMachineNode(
          WinOpcode, DL, CurDAG->getVTList(MVT::Other), Ops);
      // Window word zero is the accumulated value's first channel; the rest
      // of the window stays implicit in V64..V95. The word is a physical
      // register the pseudo defines, so declare it live-in the way the
      // geometry registers are and read it on the MMA's chain.
      if (!MF.front().isLiveIn(WindowBase))
        MF.front().addLiveIn(WindowBase);
      // Measured 2026-10-31: the tensor unit writes the window back late. A
      // read issued directly after the instruction returns the
      // pre-instruction contents, and inserting the barrier path's CHECK
      // (mask 15) does not change that, so the right completion wait is still
      // unknown and no fake drain is emitted here. Evidence:
      // journal/lg200/compiler-issues-verification-20261030.md §51.
      SDValue Word = CurDAG->getCopyFromReg(SDValue(MMA, 0), DL, WindowBase,
                                            MVT::i32);
      SDValue Results[] = {Word, SDValue(MMA, 0)};
      CurDAG->ReplaceAllUsesWith(N, Results);
      CurDAG->RemoveDeadNode(N);
      return true;
    }
    unsigned Opcode = 0;
    switch (ID->getZExtValue()) {
    case Intrinsic::lggpu_mma_323216_i8_i8_acc:
      Opcode = LGGPU::MMA323216_I8_I8_ACC;
      break;
    case Intrinsic::lggpu_mma_323216_i8_u8_acc:
      Opcode = LGGPU::MMA323216_I8_U8_ACC;
      break;
    case Intrinsic::lggpu_mma_323216_u8_i8_acc:
      Opcode = LGGPU::MMA323216_U8_I8_ACC;
      break;
    case Intrinsic::lggpu_mma_323216_u8_u8_acc:
      Opcode = LGGPU::MMA323216_U8_U8_ACC;
      break;
    default: break;
    }
    if (Opcode) {
      SDLoc DL(N);
      MachineFunction &MF = CurDAG->getMachineFunction();
      const TargetRegisterInfo *TRI = MF.getSubtarget().getRegisterInfo();
      uint32_t *Mask = MF.allocateRegMask();
      // allocateRegMask starts cleared. Preserve only valid register IDs;
      // bit zero is NoRegister and padding bits must not become live regs.
      for (unsigned R = 1; R < TRI->getNumRegs(); ++R)
        Mask[R / 32] |= uint32_t(1) << (R % 32);
      // The instruction's own operand list already declares the result quad;
      // the earlier blanket VGPR clobber made the intrinsic unusable from
      // source, because every live value (including the kernel's pointers)
      // was destroyed by the call. Narrow the model to the declared window
      // and let the probe show whether the hardware destroys more.
      if (getenv("LGGPU_MMA_WIDE_CLOBBER")) {
        for (MCPhysReg Reg : LGGPU::VGPRRegClass.getRegisters())
          for (MCRegAliasIterator Alias(Reg, TRI, true); Alias.isValid(); ++Alias) {
            unsigned R = (*Alias).id();
            Mask[R / 32] &= ~(uint32_t(1) << (R % 32));
          }
      }
      // Constants are normally free to materialize before a mask setter.
      // MMA observes other lanes, so each source word must instead be
      // initialized after the incoming chain (and hence after SET_EXEC_MASK).
      // Clone only constant windows; the IR admission gate rejects dynamic
      // inputs. Cache shared words/windows so C=A remains the same tuple.
      SDValue Chain = N->getOperand(0);
      DenseMap<SDValue, SDValue> Staged;
      auto Stage = [&](auto &&Self, SDValue Value) -> SDValue {
        auto Found = Staged.find(Value);
        if (Found != Staged.end())
          return Found->second;
        SDValue Result;
        if (Value.getOpcode() == ISD::BUILD_VECTOR &&
            Value.getValueType() == MVT::v4i32) {
          SDValue Pairs[2];
          for (unsigned I = 0; I != 2; ++I) {
            SDValue Words[] = {
                CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
                Self(Self, Value.getOperand(2*I)),
                CurDAG->getTargetConstant(sub0, DL, MVT::i32),
                Self(Self, Value.getOperand(2*I+1)),
                CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
            Pairs[I] = SDValue(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE,
                DL, MVT::i64, Words), 0);
          }
          SDValue Quad[] = {
              CurDAG->getTargetConstant(LGGPU::VGPR128RegClassID, DL, MVT::i32),
              Pairs[0], CurDAG->getTargetConstant(sublo64, DL, MVT::i32),
              Pairs[1], CurDAG->getTargetConstant(subhi64, DL, MVT::i32)};
          Result = SDValue(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE,
              DL, MVT::v4i32, Quad), 0);
        } else if (Value.isMachineOpcode() &&
            Value.getMachineOpcode() == TargetOpcode::REG_SEQUENCE) {
          SmallVector<SDValue, 9> Operands(Value->op_begin(), Value->op_end());
          for (unsigned I = 1; I < Operands.size(); I += 2)
            Operands[I] = Self(Self, Operands[I]);
          Result = SDValue(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE,
              DL, Value.getValueType(), Operands), 0);
        } else {
          SDValue Literal = Value;
          if (Value.isMachineOpcode() &&
              Value.getMachineOpcode() == LGGPU::V_MOV_IMM_B32)
            Literal = Value.getOperand(1);
          auto *Bits = dyn_cast<ConstantSDNode>(Literal);
          if (!Bits)
            report_fatal_error("MMA323216 constant window was not selected");
          SDValue MoveOps[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
              CurDAG->getTargetConstant(Bits->getZExtValue(), DL, MVT::i32), Chain};
          SDNode *Move = CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL,
              CurDAG->getVTList(MVT::i32, MVT::Other), MoveOps);
          Result = SDValue(Move, 0);
          Chain = SDValue(Move, 1);
        }
        Staged[Value] = Result;
        return Result;
      };
      SDValue B = Stage(Stage, N->getOperand(3));
      SDValue A = Stage(Stage, N->getOperand(2));
      SDValue C = Stage(Stage, N->getOperand(4));
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), A, B, C,
                      CurDAG->getRegisterMask(Mask), Chain};
      // InstrEmitter maps this value to the descriptor's implicit V64
      // definition and keeps it live. No guessed vector result width is
      // exposed; the register mask kills all other vector state.
      ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL,
          CurDAG->getVTList(MVT::i32, MVT::Other), Ops));
      return true;
    }
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_opencl_barrier) {
    if (!CurDAG->getMachineFunction().getFunction().hasFnAttribute("lggpu-opencl-kernarg-base"))
      report_fatal_error("OpenCL barrier requires the native single-wave ABI", false);
    // All work-items of this group execute this instruction together: native
    // groups are at most one wave, with no divergent control admitted. CHECK
    // finishes earlier flat/global/local accesses before the next phase.
    SDValue Ops[] = {CurDAG->getTargetConstant(15, SDLoc(N), MVT::i32), N->getOperand(0)};
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::CHECK, SDLoc(N), MVT::Other, Ops));
    return true;
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_barrier) {
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::BARRIER, SDLoc(N), MVT::Other, N->getOperand(0)));
    return true;
  }

  if (ID && (ID->getZExtValue() == Intrinsic::lggpu_perm_sm_i32 ||
             ID->getZExtValue() == Intrinsic::lggpu_bperm_sm_i32)) {
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                    N->getOperand(2), N->getOperand(3), N->getOperand(0)};
    unsigned Opcode = ID->getZExtValue() == Intrinsic::lggpu_perm_sm_i32
                          ? LGGPU::V_PERM_SM_B32 : LGGPU::V_BPERM_SM_B32;
    ReplaceNode(N, CurDAG->getMachineNode(Opcode, SDLoc(N),
        CurDAG->getVTList(MVT::i32, MVT::Other), Ops));
    return true;
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_getpc) {
    // A real scalar pair is defined, including the high word. The chain
    // prevents commoning two observations at different code positions.
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::GETPC, SDLoc(N),
        CurDAG->getVTList(MVT::i64, MVT::Other), N->getOperand(0)));
    return true;
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_nop) {
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::NOP, SDLoc(N),
                                         MVT::Other, N->getOperand(0)));
    return true;
  }
  if (selectScalarFlatLoad(N, ID))
    return true;
  unsigned BufferOpcode = 0;
  // True for the *_off intrinsics: their operand 1 is the immediate byte offset
  // that belongs in the instruction's $uo12 field (journal section 146).
  bool OffsetFromOperand = false;
  // True for the *_off_idx intrinsics: operand 2 is a per-lane byte index that the instruction
  // adds with idxen set.  This is what a kernel whose operand base differs per lane needs: the
  // descriptor itself is an SGPR quad and therefore wave-uniform, so a lane-varying base cannot
  // live in it at all -- selecting one anyway is what made the fp32 GEMM take a VM protection
  // fault on hardware (journal 792, 793).  Flat loads have no such split; the buffer form does,
  // and the ISA defines the address as descriptor base + constant offset (offen) + per-lane
  // index (idxen).
  bool IndexFromOperand = false;
  if (ID) {
    switch (ID->getZExtValue()) {
    case Intrinsic::lggpu_load_scalar_buffer_w8: BufferOpcode = LGGPU::LOAD_S_BUFF_W8; break;
    case Intrinsic::lggpu_load_scalar_buffer_w16: BufferOpcode = LGGPU::LOAD_S_BUFF_W16; break;
    case Intrinsic::lggpu_load_scalar_buffer_w4: BufferOpcode = LGGPU::LOAD_S_BUFF_W4; break;
    case Intrinsic::lggpu_load_scalar_buffer_w1: BufferOpcode = LGGPU::LOAD_S_BUFF_W1; break;
    case Intrinsic::lggpu_load_scalar_buffer_w2: BufferOpcode = LGGPU::LOAD_S_BUFF_W2; break;
    case Intrinsic::lggpu_store_buffer_b8: BufferOpcode = LGGPU::STORE_V_BUFF_B8; break;
    case Intrinsic::lggpu_store_buffer_b16: BufferOpcode = LGGPU::STORE_V_BUFF_B16; break;
    case Intrinsic::lggpu_atomic_buffer_add_i64: BufferOpcode = LGGPU::ATOMIC_V_BUFF_ADD_I64; break;
    case Intrinsic::lggpu_atomic_buffer_inc_i64: BufferOpcode = LGGPU::ATOMIC_V_BUFF_INC_U64; break;
    case Intrinsic::lggpu_atomic_buffer_dec_i64: BufferOpcode = LGGPU::ATOMIC_V_BUFF_DEC_U64; break;
    case Intrinsic::lggpu_atomic_buffer_sub_i64: BufferOpcode = LGGPU::ATOMIC_V_BUFF_SUB_I64; break;
    case Intrinsic::lggpu_atomic_buffer_smin_i64: BufferOpcode = LGGPU::ATOMIC_V_BUFF_MIN_I64; break;
    case Intrinsic::lggpu_atomic_buffer_smax_i64: BufferOpcode = LGGPU::ATOMIC_V_BUFF_MAX_I64; break;
    case Intrinsic::lggpu_atomic_buffer_umin_i64: BufferOpcode = LGGPU::ATOMIC_V_BUFF_MIN_U64; break;
    case Intrinsic::lggpu_atomic_buffer_umax_i64: BufferOpcode = LGGPU::ATOMIC_V_BUFF_MAX_U64; break;
    case Intrinsic::lggpu_atomic_buffer_swap_i64: BufferOpcode = LGGPU::ATOMIC_V_BUFF_SWAP_B64; break;
    case Intrinsic::lggpu_atomic_buffer_and_i64: BufferOpcode = LGGPU::ATOMIC_V_BUFF_AND_B64; break;
    case Intrinsic::lggpu_atomic_buffer_or_i64: BufferOpcode = LGGPU::ATOMIC_V_BUFF_OR_B64; break;
    case Intrinsic::lggpu_atomic_buffer_xor_i64: BufferOpcode = LGGPU::ATOMIC_V_BUFF_XOR_B64; break;
    case Intrinsic::lggpu_atomic_buffer_cmpswap_i64: BufferOpcode = LGGPU::ATOMIC_V_BUFF_CMPSWAP_B64; break;
    case Intrinsic::lggpu_atomic_buffer_cmpswap_i32: BufferOpcode = LGGPU::ATOMIC_V_BUFF_CMPSWAP_B32; break;
    case Intrinsic::lggpu_atomic_buffer_add_i32: BufferOpcode = LGGPU::ATOMIC_V_BUFF_ADD_I32; break;
    case Intrinsic::lggpu_atomic_buffer_inc_i32: BufferOpcode = LGGPU::ATOMIC_V_BUFF_INC_U32; break;
    case Intrinsic::lggpu_atomic_buffer_dec_i32: BufferOpcode = LGGPU::ATOMIC_V_BUFF_DEC_U32; break;
    case Intrinsic::lggpu_atomic_buffer_sub_i32: BufferOpcode = LGGPU::ATOMIC_V_BUFF_SUB_I32; break;
    case Intrinsic::lggpu_atomic_buffer_smin_i32: BufferOpcode = LGGPU::ATOMIC_V_BUFF_MIN_I32; break;
    case Intrinsic::lggpu_atomic_buffer_smax_i32: BufferOpcode = LGGPU::ATOMIC_V_BUFF_MAX_I32; break;
    case Intrinsic::lggpu_atomic_buffer_umin_i32: BufferOpcode = LGGPU::ATOMIC_V_BUFF_MIN_U32; break;
    case Intrinsic::lggpu_atomic_buffer_umax_i32: BufferOpcode = LGGPU::ATOMIC_V_BUFF_MAX_U32; break;
    case Intrinsic::lggpu_atomic_buffer_swap_i32: BufferOpcode = LGGPU::ATOMIC_V_BUFF_SWAP_B32; break;
    case Intrinsic::lggpu_atomic_buffer_and_i32: BufferOpcode = LGGPU::ATOMIC_V_BUFF_AND_B32; break;
    case Intrinsic::lggpu_atomic_buffer_or_i32: BufferOpcode = LGGPU::ATOMIC_V_BUFF_OR_B32; break;
    case Intrinsic::lggpu_atomic_buffer_xor_i32: BufferOpcode = LGGPU::ATOMIC_V_BUFF_XOR_B32; break;
    case Intrinsic::lggpu_store_buffer_fmtdesc_c1: BufferOpcode = LGGPU::STORE_V_BUFF_FMTDESC_C1; break;
    case Intrinsic::lggpu_store_buffer_fmtdesc_c2: BufferOpcode = LGGPU::STORE_V_BUFF_FMTDESC_C2; break;
    case Intrinsic::lggpu_store_buffer_fmtdesc_c3: BufferOpcode = LGGPU::STORE_V_BUFF_FMTDESC_C3; break;
    case Intrinsic::lggpu_store_buffer_fmtdesc_c4: BufferOpcode = LGGPU::STORE_V_BUFF_FMTDESC_C4; break;
    case Intrinsic::lggpu_store_buffer_b128: BufferOpcode = LGGPU::STORE_V_BUFF_B128; break;
    case Intrinsic::lggpu_store_buffer_b96: BufferOpcode = LGGPU::STORE_V_BUFF_B96; break;
    case Intrinsic::lggpu_store_buffer_b64: BufferOpcode = LGGPU::STORE_V_BUFF_B64; break;
    case Intrinsic::lggpu_store_buffer_b32: BufferOpcode = LGGPU::STORE_V_BUFF_B32; break;
    case Intrinsic::lggpu_load_buffer_b96: BufferOpcode = LGGPU::LOAD_V_BUFF_B96; break;
    case Intrinsic::lggpu_load_buffer_b128: BufferOpcode = LGGPU::LOAD_V_BUFF_B128; break;
    case Intrinsic::lggpu_load_buffer_b64: BufferOpcode = LGGPU::LOAD_V_BUFF_B64; break;
    case Intrinsic::lggpu_load_buffer_b32: BufferOpcode = LGGPU::LOAD_V_BUFF_B32; break;
    // The *_off forms carry an immediate byte offset that the instruction writes
    // into $uo12, so a lane's operands need no address arithmetic (journal
    // section 146).  OffsetZeroStays is false for them, which is what makes the
    // selection below read the offset from operand 1 instead of hardcoding 0.
    case Intrinsic::lggpu_load_buffer_b128_off_idx:
      BufferOpcode = LGGPU::LOAD_V_BUFF_B128; OffsetFromOperand = true;
      IndexFromOperand = true; break;
    case Intrinsic::lggpu_load_buffer_b128_off:
      BufferOpcode = LGGPU::LOAD_V_BUFF_B128; OffsetFromOperand = true; break;
    case Intrinsic::lggpu_load_buffer_b64_off:
      BufferOpcode = LGGPU::LOAD_V_BUFF_B64; OffsetFromOperand = true; break;
    case Intrinsic::lggpu_load_buffer_b32_off:
      BufferOpcode = LGGPU::LOAD_V_BUFF_B32; OffsetFromOperand = true; break;
    case Intrinsic::lggpu_load_buffer_fmtdesc_c2: BufferOpcode = LGGPU::LOAD_V_BUFF_FMTDESC_C2; break;
    case Intrinsic::lggpu_load_buffer_fmtdesc_c3: BufferOpcode = LGGPU::LOAD_V_BUFF_FMTDESC_C3; break;
    case Intrinsic::lggpu_load_buffer_fmtdesc_c4: BufferOpcode = LGGPU::LOAD_V_BUFF_FMTDESC_C4; break;
    case Intrinsic::lggpu_load_buffer_fmtdesc_c1:
      BufferOpcode = LGGPU::LOAD_V_BUFF_FMTDESC_C1; break;
    case Intrinsic::lggpu_load_buffer_u8: BufferOpcode = LGGPU::LOAD_V_BUFF_U8; break;
    case Intrinsic::lggpu_load_buffer_i8: BufferOpcode = LGGPU::LOAD_V_BUFF_I8; break;
    case Intrinsic::lggpu_load_buffer_u16: BufferOpcode = LGGPU::LOAD_V_BUFF_U16; break;
    case Intrinsic::lggpu_load_buffer_i16: BufferOpcode = LGGPU::LOAD_V_BUFF_I16; break;
    default: break;
    }
  }
  if (BufferOpcode) {
    const bool Atomic64 = BufferOpcode == LGGPU::ATOMIC_V_BUFF_ADD_I64 ||
                          BufferOpcode == LGGPU::ATOMIC_V_BUFF_SWAP_B64 ||
                          BufferOpcode == LGGPU::ATOMIC_V_BUFF_AND_B64 ||
                          BufferOpcode == LGGPU::ATOMIC_V_BUFF_OR_B64 ||
                          BufferOpcode == LGGPU::ATOMIC_V_BUFF_XOR_B64 ||
                          BufferOpcode == LGGPU::ATOMIC_V_BUFF_MIN_I64 ||
                          BufferOpcode == LGGPU::ATOMIC_V_BUFF_MAX_I64 ||
                          BufferOpcode == LGGPU::ATOMIC_V_BUFF_MIN_U64 ||
                          BufferOpcode == LGGPU::ATOMIC_V_BUFF_MAX_U64 ||
                          BufferOpcode == LGGPU::ATOMIC_V_BUFF_INC_U64 ||
                          BufferOpcode == LGGPU::ATOMIC_V_BUFF_DEC_U64 ||
                          BufferOpcode == LGGPU::ATOMIC_V_BUFF_SUB_I64;
    const bool AtomicNoBl2 = BufferOpcode == LGGPU::ATOMIC_V_BUFF_INC_U32 ||
                             BufferOpcode == LGGPU::ATOMIC_V_BUFF_DEC_U32 ||
                             BufferOpcode == LGGPU::ATOMIC_V_BUFF_SUB_I32 ||
                             BufferOpcode == LGGPU::ATOMIC_V_BUFF_INC_U64 ||
                             BufferOpcode == LGGPU::ATOMIC_V_BUFF_DEC_U64 ||
                             BufferOpcode == LGGPU::ATOMIC_V_BUFF_SUB_I64;
    const bool AtomicCmp32 = BufferOpcode == LGGPU::ATOMIC_V_BUFF_CMPSWAP_B32;
    const bool Atomic = AtomicCmp32 || AtomicNoBl2 || Atomic64 || BufferOpcode == LGGPU::ATOMIC_V_BUFF_ADD_I32 ||
                        BufferOpcode == LGGPU::ATOMIC_V_BUFF_SWAP_B32 ||
                        BufferOpcode == LGGPU::ATOMIC_V_BUFF_AND_B32 ||
                        BufferOpcode == LGGPU::ATOMIC_V_BUFF_OR_B32 ||
                        BufferOpcode == LGGPU::ATOMIC_V_BUFF_XOR_B32 ||
                        BufferOpcode == LGGPU::ATOMIC_V_BUFF_MIN_I32 ||
                        BufferOpcode == LGGPU::ATOMIC_V_BUFF_MAX_I32 ||
                        BufferOpcode == LGGPU::ATOMIC_V_BUFF_MIN_U32 ||
                        BufferOpcode == LGGPU::ATOMIC_V_BUFF_MAX_U32;
    // Formatted stores consume the same complete data tuples as raw stores.
    // Their descriptor selects the packed float layout; unlike older raw
    // forms, they have no VQ operand. Keep that distinction explicit below
    // so adding a format cannot silently add a spurious address register.
    const bool FormattedStore = BufferOpcode == LGGPU::STORE_V_BUFF_FMTDESC_C1 ||
                                BufferOpcode == LGGPU::STORE_V_BUFF_FMTDESC_C2 ||
                                BufferOpcode == LGGPU::STORE_V_BUFF_FMTDESC_C3 ||
                                BufferOpcode == LGGPU::STORE_V_BUFF_FMTDESC_C4;
    const bool Store = FormattedStore || BufferOpcode == LGGPU::STORE_V_BUFF_B128 ||
                       BufferOpcode == LGGPU::STORE_V_BUFF_B96 ||
                       BufferOpcode == LGGPU::STORE_V_BUFF_B64 ||
                       BufferOpcode == LGGPU::STORE_V_BUFF_B32 ||
                       BufferOpcode == LGGPU::STORE_V_BUFF_B8 ||
                       BufferOpcode == LGGPU::STORE_V_BUFF_B16;
    SDValue Descriptor = N->getOperand(2);
    bool ScalarQuad = false;
    if (Descriptor.isMachineOpcode() &&
        Descriptor.getMachineOpcode() == TargetOpcode::REG_SEQUENCE) {
      auto *Class = dyn_cast<ConstantSDNode>(Descriptor.getOperand(0));
      ScalarQuad = Class && Class->getZExtValue() == LGGPU::SGPR128RegClassID;
    } else if (Descriptor.getOpcode() == ISD::INTRINSIC_WO_CHAIN) {
      auto *Producer = dyn_cast<ConstantSDNode>(Descriptor.getOperand(0));
      ScalarQuad = Producer && isBufferDescriptorID(Producer->getZExtValue());
    } else if (Descriptor.getValueType().getSizeInBits() == 128 &&
               Descriptor.getValueType().isVector()) {
      // A descriptor that was legalised before selection no longer arrives as the descriptor
      // intrinsic: the three-operand form measured descop=52 with two operands, i.e. the
      // 128-bit value was split and re-concatenated (journal 795).  Any 128-bit vector in this
      // operand position is the descriptor -- nothing else is passed there -- so accept it and
      // let the register class check decide whether it can be materialised.
      ScalarQuad = true;
    }

    if (ScalarQuad) {
      SDLoc DL(N);
      if (BufferOpcode == LGGPU::LOAD_S_BUFF_W1 ||
          BufferOpcode == LGGPU::LOAD_S_BUFF_W2 ||
          BufferOpcode == LGGPU::LOAD_S_BUFF_W4 ||
          BufferOpcode == LGGPU::LOAD_S_BUFF_W8 ||
          BufferOpcode == LGGPU::LOAD_S_BUFF_W16) {
        // Reuse the proven descriptor constructor and keep its full quad
        // live. These scalar reads have no predicate or vector address.
        SDValue Ops[] = {Descriptor, CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
                        CurDAG->getTargetConstant(0, DL, MVT::i32),
                        N->getOperand(0)};
        ReplaceNode(N, CurDAG->getMachineNode(BufferOpcode, DL,
            CurDAG->getVTList(N->getValueType(0), MVT::Other), Ops));
        return true;
      }
      if (BufferOpcode == LGGPU::ATOMIC_V_BUFF_CMPSWAP_B64) {
        // This opcode has no VQ operand. The tied destination quad holds
        // compare in its low pair and replacement in its high pair.
        SDValue SeqOps[] = {
            CurDAG->getTargetConstant(LGGPU::VGPR128RegClassID, DL, MVT::i32),
            N->getOperand(3), CurDAG->getTargetConstant(sublo64, DL, MVT::i32),
            N->getOperand(4), CurDAG->getTargetConstant(subhi64, DL, MVT::i32)};
        SDValue Data(CurDAG->getMachineNode(
            TargetOpcode::REG_SEQUENCE, DL, MVT::v4i32, SeqOps), 0);
        SDValue CmpOps[] = {
            CurDAG->getRegister(LGGPU::P0, MVT::i32), Descriptor,
            CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
            CurDAG->getTargetConstant(0, DL, MVT::i32), // offset
            CurDAG->getTargetConstant(0, DL, MVT::i32), // offen
            CurDAG->getTargetConstant(0, DL, MVT::i32), // idxen
            CurDAG->getTargetConstant(1, DL, MVT::i32), // bl1
            CurDAG->getTargetConstant(0, DL, MVT::i32), // bl2
            Data, N->getOperand(0)};
        SDNode *Quad = CurDAG->getMachineNode(BufferOpcode, DL,
            CurDAG->getVTList(MVT::v4i32, MVT::Other), CmpOps);
        // Only the old 64-bit cell is defined by our IR contract.
        SDValue Old = CurDAG->getTargetExtractSubreg(
            sublo64, DL, MVT::i64, SDValue(Quad, 0));
        CurDAG->ReplaceAllUsesOfValueWith(SDValue(N, 0), Old);
        CurDAG->ReplaceAllUsesOfValueWith(SDValue(N, 1), SDValue(Quad, 1));
        CurDAG->RemoveDeadNode(N);
        return true;
      }
      SmallVector<SDValue, 10> Ops = {
          CurDAG->getRegister(LGGPU::P0, MVT::i32)};
      if (BufferOpcode == LGGPU::STORE_V_BUFF_B128 || BufferOpcode == LGGPU::STORE_V_BUFF_FMTDESC_C4) {
        // VGPR128 consists of two whole pairs. Keep all four data words
        // live through allocation; no ignored or fabricated fourth word.
        SDValue SeqOps[] = {
            CurDAG->getTargetConstant(LGGPU::VGPR128RegClassID, DL, MVT::i32),
            N->getOperand(3), CurDAG->getTargetConstant(sublo64, DL, MVT::i32),
            N->getOperand(4), CurDAG->getTargetConstant(subhi64, DL, MVT::i32)};
        Ops.push_back(SDValue(CurDAG->getMachineNode(
            TargetOpcode::REG_SEQUENCE, DL, MVT::v4i32, SeqOps), 0));
      } else if (BufferOpcode == LGGPU::STORE_V_BUFF_B96 || BufferOpcode == LGGPU::STORE_V_BUFF_FMTDESC_C3) {
        // B96 consumes exactly three live vector words. Split the caller's
        // low pair into the VGPR96 direct subregisters, then append word 2.
        SDValue Low = N->getOperand(3);
        SDValue SeqOps[] = {
            CurDAG->getTargetConstant(LGGPU::VGPR96RegClassID, DL, MVT::i32),
            CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32, Low),
            CurDAG->getTargetConstant(sub0, DL, MVT::i32),
            CurDAG->getTargetExtractSubreg(sub1, DL, MVT::i32, Low),
            CurDAG->getTargetConstant(sub1, DL, MVT::i32),
            N->getOperand(4), CurDAG->getTargetConstant(sub2, DL, MVT::i32)};
        Ops.push_back(SDValue(CurDAG->getMachineNode(
            TargetOpcode::REG_SEQUENCE, DL, MVT::v3i32, SeqOps), 0));
      } else if (Store)
        Ops.push_back(N->getOperand(3));
      // Raw loads/stores ignore VQ with zero offen/idxen. Atomics instead
      // explicitly alias VQ to the data base. VQ encodes only one register,
      // so the pair case uses sub0 while the tied data remains full i64.
      if (Atomic)
        Ops.push_back((Atomic64 || AtomicCmp32)
            ? CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32,
                                            N->getOperand(3))
            : N->getOperand(3));
      else if (!FormattedStore && BufferOpcode != LGGPU::LOAD_V_BUFF_U8 &&
               BufferOpcode != LGGPU::LOAD_V_BUFF_I8 &&
               BufferOpcode != LGGPU::STORE_V_BUFF_B8 &&
               BufferOpcode != LGGPU::LOAD_V_BUFF_FMTDESC_C2 &&
               BufferOpcode != LGGPU::LOAD_V_BUFF_FMTDESC_C3 &&
               BufferOpcode != LGGPU::LOAD_V_BUFF_FMTDESC_C4)
        // Byte and wide formatted-descriptor forms have no VQ operand. Their public assembly template
        // selects the tested bit27-set mode; do not invent a vector address.
        // vq8 is the per-lane vector address the hardware adds when idxen is set.  The plain
        // forms leave it IMPLICIT_DEF; the *_off_idx form supplies the lane's own byte offset
        // here, which is the only place a lane-varying value can go (journal 793, 795).
        Ops.push_back(IndexFromOperand
                          ? N->getOperand(4)
                          : SDValue(CurDAG->getMachineNode(
                                TargetOpcode::IMPLICIT_DEF, DL, MVT::i32), 0));
      // $uo12 is the byte offset the instruction adds to the descriptor base.
      // The offset-zero forms keep the 0 this backend has always emitted; the
      // *_off forms take it from their immediate operand, which is what lets an
      // inner loop address its operands without building a 64-bit address
      // (journal section 146).
      // The offset operand has to reach the encoder as a target constant: $uo12
      // is an immediate field, and handing it a generic i32 value asserts later.
      // The intrinsic marks it ImmArg, so a non-constant here is a caller bug and
      // is reported as one.
      SDValue ByteOffset = CurDAG->getTargetConstant(0, DL, MVT::i32);
      if (OffsetFromOperand) {
        // Operand layout of a chained intrinsic node: 0 = chain, 1 = intrinsic
        // id, 2 = descriptor, 3 = the immediate offset.  Reading operand 1 here
        // would take the id.
        auto *Off = dyn_cast<ConstantSDNode>(N->getOperand(3));
        if (!Off)
          report_fatal_error("lggpu load_buffer_*_off requires a constant offset");
        ByteOffset = CurDAG->getTargetConstant(Off->getZExtValue(), DL, MVT::i32);
      }
      // rk8 is the per-lane index the hardware adds when idxen is set.  The plain forms keep it
      // as ZERO with idxen clear, which is why a lane-varying base could not be expressed.
      // The field only accepts a vector register: an index that arrives in another class has to
      // be copied, which the encoder otherwise rejects with "register class not allowed in
      // offset source" (journal 795).
      // rk8 is a SCALAR offset field (the encoder accepts only s0..s255 there), so it stays
      // ZERO; the per-lane index is the vector address operand vq8, which the plain forms fill
      // with IMPLICIT_DEF further down (journal 795).
      SDValue IndexReg = CurDAG->getRegister(LGGPU::ZERO, MVT::i32);
      Ops.append({Descriptor, IndexReg,
                  ByteOffset,
                  // offen: the vendor's own buffer rows all carry it set, and with
                  // it clear the hardware may ignore the immediate offset entirely
                  // (journal section 155's wrong results with offen(0)).
                  CurDAG->getTargetConstant(OffsetFromOperand ? 1 : 0, DL, MVT::i32),
                  // idxen stays clear on purpose.  The vendor's own rows never set it
                  // (journal 798): their vq8 holds the same VGPR in every row and their rk8 is
                  // sometimes an SGPR, so the vector operand is added unconditionally and
                  // idxen names a different index source.  Setting it here made the per-lane
                  // index have no effect at all, which is what the unit probe measured.
                  CurDAG->getTargetConstant(0, DL, MVT::i32),
                  CurDAG->getTargetConstant(1, DL, MVT::i32)});
      // inc/dec/sub have nine wire operands: their public rule omits bl2.
      // Do not shift the tied data or chain into a nonexistent flag slot.
      if (!AtomicNoBl2)
        Ops.push_back(CurDAG->getTargetConstant(0, DL, MVT::i32));
      if (Atomic) {
        // VD encodes both incoming RMW data and outgoing old value. The
        // extra SSA input is tied in TableGen and stripped only at MC.
        Ops.push_back(N->getOperand(3));
      }
      Ops.push_back(N->getOperand(0));
      if (AtomicCmp32) {
        // Hardware consumes compare/replacement as one tied pair. Keep
        // both live in the machine node, but expose only old word 0 to IR;
        // no meaning is assigned to the post-instruction high word.
        SDNode *Pair = CurDAG->getMachineNode(BufferOpcode, DL,
            CurDAG->getVTList(MVT::i64, MVT::Other), Ops);
        SDValue Old = CurDAG->getTargetExtractSubreg(
            sub0, DL, MVT::i32, SDValue(Pair, 0));
        CurDAG->ReplaceAllUsesOfValueWith(SDValue(N, 0), Old);
        CurDAG->ReplaceAllUsesOfValueWith(SDValue(N, 1), SDValue(Pair, 1));
        CurDAG->RemoveDeadNode(N);
        return true;
      }
      if (Store)
        ReplaceNode(N, CurDAG->getMachineNode(BufferOpcode, DL, MVT::Other, Ops));
      else
        ReplaceNode(N, CurDAG->getMachineNode(BufferOpcode,
                         DL, CurDAG->getVTList(N->getValueType(0), MVT::Other), Ops));
      return true;
    }
  }
  if (ID && (ID->getZExtValue() == Intrinsic::lggpu_atomic_sm_cmpswap_i32 ||
             ID->getZExtValue() == Intrinsic::lggpu_atomic_sm_cmpswap_i64)) {
    // Wire order is compare, byte offset, replacement, old-value result.
    // The result is supplied by the machine output, not a tied input.
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                     N->getOperand(3), N->getOperand(2), N->getOperand(4),
                     N->getOperand(0)};
    unsigned Opcode = N->getValueType(0) == MVT::i64
                        ? LGGPU::ATOMIC_SM_CMPSWAP_EQ_U64
                        : LGGPU::ATOMIC_SM_CMPSWAP_EQ_U32;
    ReplaceNode(N, CurDAG->getMachineNode(Opcode,
                    SDLoc(N), CurDAG->getVTList(N->getValueType(0), MVT::Other), Ops));
    return true;
  }
  unsigned LoadOpcode = 0, StoreOpcode = 0, AtomicOpcode = 0;
  if (ID) {
    switch (ID->getZExtValue()) {
    case Intrinsic::lggpu_load_sm_i64: LoadOpcode = LGGPU::LOAD_SM_B64; break;
    case Intrinsic::lggpu_load_sm_swizzle_i64: LoadOpcode = LGGPU::LOAD_SM_SWIZZLE_B64; break;
    case Intrinsic::lggpu_store_sm_swizzle_i64: StoreOpcode = LGGPU::STORE_SM_SWIZZLE_B64; break;
    case Intrinsic::lggpu_store_sm_i64: StoreOpcode = LGGPU::STORE_SM_B64; break;
    case Intrinsic::lggpu_load_sm_i32: LoadOpcode = LGGPU::LOAD_SM_B32; break;
    case Intrinsic::lggpu_load_sm_matrix_x2:
      // Two native result words, not a conventional 64-bit memory load.
      // The shared path preserves the address word, predicate and chain.
      LoadOpcode = LGGPU::LOAD_SM_MATRIX_X2;
      break;
    case Intrinsic::lggpu_load_sm_matrix_x4:
      // Four consecutive planes into one 128-bit tuple.  The destination class is what makes it
      // selectable at all -- a single VGPR cannot hold v4i32 -- so this case only became
      // expressible once LOAD_SM_MATRIX_X4 declared VGPR128 (journal 909.4).
      LoadOpcode = LGGPU::LOAD_SM_MATRIX_X4;
      break;
    case Intrinsic::lggpu_load_sm_matrix_x1:
      // Native address word, not an LLVM pointer. Keep the incoming memory
      // chain and predicate; the completion pass waits before consumers.
      LoadOpcode = LGGPU::LOAD_SM_MATRIX_X1;
      break;
    case Intrinsic::lggpu_load_sm_u8: LoadOpcode = LGGPU::LOAD_SM_U8; break;
    case Intrinsic::lggpu_load_sm_i8: LoadOpcode = LGGPU::LOAD_SM_I8; break;
    case Intrinsic::lggpu_load_sm_u16: LoadOpcode = LGGPU::LOAD_SM_U16; break;
    case Intrinsic::lggpu_load_sm_i16: LoadOpcode = LGGPU::LOAD_SM_I16; break;
    case Intrinsic::lggpu_store_sm_i32: StoreOpcode = LGGPU::STORE_SM_B32; break;
    case Intrinsic::lggpu_store_sm_i8: StoreOpcode = LGGPU::STORE_SM_B8; break;
    case Intrinsic::lggpu_store_sm_i16: StoreOpcode = LGGPU::STORE_SM_B16; break;
    case Intrinsic::lggpu_atomic_sm_and_i64: AtomicOpcode = LGGPU::ATOMIC_SM_AND_B64; break;
    case Intrinsic::lggpu_atomic_sm_or_i64: AtomicOpcode = LGGPU::ATOMIC_SM_OR_B64; break;
    case Intrinsic::lggpu_atomic_sm_xor_i64: AtomicOpcode = LGGPU::ATOMIC_SM_XOR_B64; break;
    case Intrinsic::lggpu_atomic_sm_swap_i64: AtomicOpcode = LGGPU::ATOMIC_SM_SWAP_B64; break;
    case Intrinsic::lggpu_atomic_sm_smin_i64: AtomicOpcode = LGGPU::ATOMIC_SM_MIN_I64; break;
    case Intrinsic::lggpu_atomic_sm_smax_i64: AtomicOpcode = LGGPU::ATOMIC_SM_MAX_I64; break;
    case Intrinsic::lggpu_atomic_sm_umin_i64: AtomicOpcode = LGGPU::ATOMIC_SM_MIN_U64; break;
    case Intrinsic::lggpu_atomic_sm_umax_i64: AtomicOpcode = LGGPU::ATOMIC_SM_MAX_U64; break;
    case Intrinsic::lggpu_atomic_sm_inc_i64: AtomicOpcode = LGGPU::ATOMIC_SM_INC_U64; break;
    case Intrinsic::lggpu_atomic_sm_dec_i64: AtomicOpcode = LGGPU::ATOMIC_SM_DEC_U64; break;
    case Intrinsic::lggpu_atomic_sm_sub_i64: AtomicOpcode = LGGPU::ATOMIC_SM_SUB_U64; break;
    case Intrinsic::lggpu_atomic_sm_add_i64: AtomicOpcode = LGGPU::ATOMIC_SM_ADD_U64; break;
    case Intrinsic::lggpu_atomic_sm_add_i32: AtomicOpcode = LGGPU::ATOMIC_SM_ADD_U32; break;
    case Intrinsic::lggpu_atomic_sm_and_i32: AtomicOpcode = LGGPU::ATOMIC_SM_AND_B32; break;
    case Intrinsic::lggpu_atomic_sm_or_i32: AtomicOpcode = LGGPU::ATOMIC_SM_OR_B32; break;
    case Intrinsic::lggpu_atomic_sm_xor_i32: AtomicOpcode = LGGPU::ATOMIC_SM_XOR_B32; break;
    case Intrinsic::lggpu_atomic_sm_swap_i32: AtomicOpcode = LGGPU::ATOMIC_SM_SWAP_B32; break;
    case Intrinsic::lggpu_atomic_sm_smin_i32: AtomicOpcode = LGGPU::ATOMIC_SM_MIN_I32; break;
    case Intrinsic::lggpu_atomic_sm_smax_i32: AtomicOpcode = LGGPU::ATOMIC_SM_MAX_I32; break;
    case Intrinsic::lggpu_atomic_sm_umin_i32: AtomicOpcode = LGGPU::ATOMIC_SM_MIN_U32; break;
    case Intrinsic::lggpu_atomic_sm_umax_i32: AtomicOpcode = LGGPU::ATOMIC_SM_MAX_U32; break;
    case Intrinsic::lggpu_atomic_sm_inc_i32: AtomicOpcode = LGGPU::ATOMIC_SM_INC_U32; break;
    case Intrinsic::lggpu_atomic_sm_dec_i32: AtomicOpcode = LGGPU::ATOMIC_SM_DEC_U32; break;
    case Intrinsic::lggpu_atomic_sm_sub_i32: AtomicOpcode = LGGPU::ATOMIC_SM_SUB_U32; break;
    default: break;
    }
  }
  if (AtomicOpcode) {
    // Native SM atomic operands are address, data, then the old-value
    // destination. The machine result supplies that last register.
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                     N->getOperand(2), N->getOperand(3), N->getOperand(0)};
    ReplaceNode(N, CurDAG->getMachineNode(AtomicOpcode,
                    SDLoc(N), CurDAG->getVTList(N->getValueType(0), MVT::Other), Ops));
    return true;
  }
  if (LoadOpcode) {
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                     N->getOperand(2), N->getOperand(0)};
    ReplaceNode(N, CurDAG->getMachineNode(LoadOpcode, SDLoc(N),
                    CurDAG->getVTList(N->getValueType(0), MVT::Other), Ops));
    return true;
  }
  if (StoreOpcode) {
    // ISA operand order is data, address; intrinsic order is offset, data.
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                     N->getOperand(3), N->getOperand(2), N->getOperand(0)};
    ReplaceNode(N, CurDAG->getMachineNode(StoreOpcode, SDLoc(N),
                                         MVT::Other, Ops));
    return true;
  }
  return false;
}

// ABI 6: the flat row's address operand is a VGPR pair, so copy the two scalar
// halves of the preloaded base in and add the offset there. The kernel never
// writes s6/s7 and both are reserved in this mode, so the copies read the
// dispatch's own values. Used by the geometry record and, since the argument
// record needs the same treatment, by the kernarg intrinsic.
SDValue LGGPUDAGToDAGISel::dynamicFlatAddress(uint64_t Offset, const SDLoc &DL) {
  SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
  auto MoveReg = [&](unsigned Reg) {
    SDValue Ops[] = {Pred, CurDAG->getRegister(Reg, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32)};
    return SDValue(CurDAG->getMachineNode(LGGPU::V_MOV_B32, DL, MVT::i32, Ops),
                   0);
  };
  auto MoveImm = [&](uint32_t Word) {
    SDValue Ops[] = {Pred, CurDAG->getTargetConstant(Word, DL, MVT::i32)};
    return SDValue(CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, MVT::i32,
                                          Ops), 0);
  };
  SDValue Mod2 = CurDAG->getTargetConstant(0, DL, MVT::i32);
  SDValue Clmp1 = CurDAG->getTargetConstant(0, DL, MVT::i32);
  SDValue LowOps[] = {Pred, MoveReg(LGGPU::S6), MoveImm(uint32_t(Offset)), Mod2,
                      Clmp1};
  SDNode *LowAdd = CurDAG->getMachineNode(
      LGGPU::V_ADD_U32, DL, CurDAG->getVTList(MVT::i32, MVT::i32), LowOps);
  SDValue Carry(LowAdd, 1);
  SDValue HighOps[] = {Pred, MoveReg(LGGPU::S7),
                       MoveImm(uint32_t(Offset >> 32)), Carry, Mod2, Clmp1};
  SDNode *HighAdd = CurDAG->getMachineNode(LGGPU::V_ADDC_U32, DL, MVT::i32,
                                          HighOps);
  SDValue PairOps[] = {
      CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
      SDValue(LowAdd, 0), CurDAG->getTargetConstant(sub0, DL, MVT::i32),
      SDValue(HighAdd, 0), CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
  return SDValue(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL, MVT::i64,
                                        PairOps), 0);
}

bool LGGPUDAGToDAGISel::selectIntrinsicWithoutChain(SDNode *N) {
  // Target intrinsics retain explicit hardware semantics instead of
  // pretending to be ordinary arithmetic or a software function call.
  auto *ID = dyn_cast<ConstantSDNode>(N->getOperand(0));
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_dp4a) {
    // Emitted by LGGPUDot4.  This is a WO_CHAIN node, so the arguments start at operand 1:
    // <wordA, wordB, signednessPair>.  GA11 is the zero register because the instruction table
    // documents dp4a as a pure product sum, and LO[23:16] is left selecting s0 by the caller.
    auto *Kind = dyn_cast<ConstantSDNode>(N->getOperand(3));
    unsigned Row = LGGPU::V_DP4A_I8_U8_I32;
    if (Kind)
      switch (Kind->getZExtValue()) {
      case 0: Row = LGGPU::V_DP4A_U8_U8_I32; break;
      case 1: Row = LGGPU::V_DP4A_U8_I8_I32; break;
      case 2: Row = LGGPU::V_DP4A_I8_U8_I32; break;
      default: Row = LGGPU::V_DP4A_I8_I8_I32; break;
      }
    SDLoc DL(N);
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(1),
                     N->getOperand(2), CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(Row, DL, MVT::i32, Ops));
    return true;
  }
  // No case for lggpu_cvt_f16_i16 / u16 on purpose.  Their intrinsic declarations
  // exist, but the ISA table records for v_fcvt_f16_i16 that on this silicon the
  // destination register is NOT written ("A pre-loaded 0xa5a5a5a5 survives every
  // vector of this row on both pipes"), so a native row for them would expose an
  // instruction measured to do nothing.  Generic casts keep using the f32
  // expansion, and test/Phase2/unsupported/native_half_{i16,u16}.ll pin the
  // refusal.  I wired these two up on 2026-11-08 without reading that row and had
  // to revert it the same day; the reservation is in the ISA row, not the .td.
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_opencl_geometry) {
    auto *Slot = dyn_cast<ConstantSDNode>(N->getOperand(1));
    MachineFunction &MF = CurDAG->getMachineFunction();
    if (Slot && Slot->getZExtValue() >= 23)
      report_fatal_error("LGGPU geometry slot is out of range", false);
    // v5: the record is host-written, read-only GPU memory at a fixed
    // address. Reading it as a load keeps the uniformity analysis (which
    // knows the intrinsic, not the load) valid, and the chain is the entry
    // node because nothing in the kernel writes this record.
    const Function &F = MF.getFunction();
    if (Attribute Base = F.getFnAttribute("lggpu-opencl-geometry-base");
        Base.isValid() && !Base.getValueAsString().empty()) {
      uint64_t Address = 0;
      if (Base.getValueAsString().getAsInteger(10, Address))
        report_fatal_error("invalid native OpenCL geometry address", false);
      static const uint32_t Words[] = {
          0, 4, 8, 12, 16, 20,           // global offsets x/y/z
          24, 32, 40,                    // group offsets x/y/z
          48, 52, 56, 60, 64, 68,        // global sizes x/y/z
          72, 76, 80,                    // number of groups x/y/z
          84,                            // work_dim (low byte) + chunk
          88, 92, 96,                    // local sizes x/y/z
          84};                           // packed work_dim/chunk word
      SDLoc DL(N);
      uint64_t TargetAddress = Address + Words[Slot->getZExtValue()];
      SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
      SDValue Addr;
      if (F.hasFnAttribute("lggpu-opencl-kernarg-dynamic")) {
        // ABI 6: the record is at s6:s7 + the offset the attribute carries
        // (journal/lg200/abi6-gate0-kernarg-sgpr-20261128.md measured that
        // pair: 0x00010000:0x00000007 for slot 0, 0x00080000:0x00000007 for
        // slot 1). The flat row's address operand is a VGPR pair, so copy the
        // two scalar halves in and add the offset there. The kernel never
        // writes s6/s7 and both are reserved in this mode, so the copies read
        // the dispatch's own values.
        auto MoveReg = [&](unsigned Reg) {
          SDValue Ops[] = {Pred, CurDAG->getRegister(Reg, MVT::i32),
                           CurDAG->getTargetConstant(0, DL, MVT::i32),
                           CurDAG->getTargetConstant(0, DL, MVT::i32)};
          return SDValue(CurDAG->getMachineNode(LGGPU::V_MOV_B32, DL, MVT::i32,
                                                Ops), 0);
        };
        auto MoveImm = [&](uint32_t Word) {
          SDValue Ops[] = {Pred, CurDAG->getTargetConstant(Word, DL, MVT::i32)};
          return SDValue(CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL,
                                                MVT::i32, Ops), 0);
        };
        SDValue Mod2 = CurDAG->getTargetConstant(0, DL, MVT::i32);
        SDValue Clmp1 = CurDAG->getTargetConstant(0, DL, MVT::i32);
        SDValue LowOps[] = {Pred, MoveReg(LGGPU::S6),
                            MoveImm(uint32_t(TargetAddress)), Mod2, Clmp1};
        SDNode *LowAdd = CurDAG->getMachineNode(LGGPU::V_ADD_U32, DL,
            CurDAG->getVTList(MVT::i32, MVT::i32), LowOps);
        SDValue Carry(LowAdd, 1);
        SDValue HighOps[] = {Pred, MoveReg(LGGPU::S7),
                             MoveImm(uint32_t(TargetAddress >> 32)), Carry,
                             Mod2, Clmp1};
        SDNode *HighAdd = CurDAG->getMachineNode(LGGPU::V_ADDC_U32, DL,
                                                 MVT::i32, HighOps);
        SDValue PairOps[] = {
            CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
            SDValue(LowAdd, 0), CurDAG->getTargetConstant(sub0, DL, MVT::i32),
            SDValue(HighAdd, 0), CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
        Addr = SDValue(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                              MVT::i64, PairOps), 0);
      } else {
        // The address is a compile-time constant; materialize its two words
        // explicitly, exactly as type legalization does for an argument load.
        auto Move = [&](uint32_t Word) {
          SDValue Ops[] = {Pred, CurDAG->getTargetConstant(Word, DL, MVT::i32)};
          return SDValue(CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL,
                                                MVT::i32, Ops), 0);
        };
        SDValue PairOps[] = {
            CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
            Move(uint32_t(TargetAddress)),
            CurDAG->getTargetConstant(sub0, DL, MVT::i32),
            Move(uint32_t(TargetAddress >> 32)),
            CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
        Addr = SDValue(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE,
            DL, MVT::i64, PairOps), 0);
      }
      SDValue Scalar = CurDAG->getRegister(LGGPU::S20, MVT::i32);
      SDValue Ops[] = {Pred, Addr, Scalar,
          CurDAG->getTargetConstant(1, DL, MVT::i32),
          CurDAG->getTargetConstant(0, DL, MVT::i32),
          CurDAG->getEntryNode()};
      MachineSDNode *Res = CurDAG->getMachineNode(LGGPU::LOAD_V_FLAT_B32, DL,
          CurDAG->getVTList(MVT::i32, MVT::Other), Ops);
      ReplaceNode(N, Res);
      return true;
    }
    if (!F.hasFnAttribute("lggpu-opencl-geometry") || !Slot || Slot->getZExtValue() >= 7)
      report_fatal_error("LGGPU geometry requires the native OpenCL v3 ABI", false);
    static const unsigned Registers[] = {LGGPU::V120, LGGPU::V121,
        LGGPU::V122, LGGPU::V123, LGGPU::V124, LGGPU::V125, LGGPU::V126};
    unsigned Reg = Registers[Slot->getZExtValue()];
    if (!MF.front().isLiveIn(Reg))
      MF.front().addLiveIn(Reg);
    SDValue Value = CurDAG->getCopyFromReg(CurDAG->getEntryNode(), SDLoc(N),
                                          Reg, MVT::i32);
    ReplaceNode(N, Value.getNode());
    return true;
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_opencl_kernarg) {
    auto *Offset = dyn_cast<ConstantSDNode>(N->getOperand(1));
    MachineFunction &MF = CurDAG->getMachineFunction();
    const Function &F = MF.getFunction();
    // ABI 6: the record's base is s6:s7 and the launcher's copy of the argument
    // blob sits at a fixed offset inside that page, so the address is
    // s6:s7 + (kernarg offset + argument offset). Keeping this intrinsic on the
    // dynamic ABI matters for more than tidiness: the kernels that use the
    // tile/MMA family compile differently when their pointer arguments are
    // ordinary loads, and that shape is not correct on this board yet
    // (loonggpu-re/authority/lg200/experiments.md D30).
    if (F.hasFnAttribute("lggpu-opencl-kernarg-dynamic")) {
      uint64_t KernargOffset = 0;
      const Attribute OffAttr =
          F.getFnAttribute("lggpu-opencl-kernarg-offset");
      if (!Offset || !OffAttr.isValid() ||
          OffAttr.getValueAsString().getAsInteger(10, KernargOffset))
        report_fatal_error("ABI 6 kernarg read requires the kernarg offset",
                           false);
      const uint64_t TargetOffset = KernargOffset + Offset->getZExtValue();
      if (TargetOffset != uint32_t(TargetOffset))
        report_fatal_error("ABI 6 kernarg offset does not fit one word", false);
      SDLoc DL(N);
      SDValue Addr = dynamicFlatAddress(TargetOffset, DL);
      SDValue Scalar = CurDAG->getRegister(LGGPU::S20, MVT::i32);
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), Addr, Scalar,
                       CurDAG->getTargetConstant(1, DL, MVT::i32),
                       CurDAG->getTargetConstant(0, DL, MVT::i32),
                       CurDAG->getEntryNode()};
      MachineSDNode *Res = CurDAG->getMachineNode(LGGPU::LOAD_V_FLAT_B64, DL,
          CurDAG->getVTList(MVT::i64, MVT::Other), Ops);
      ReplaceNode(N, Res);
      return true;
    }
    Attribute Base = F.getFnAttribute("lggpu-opencl-kernarg-base");
    if (!Offset || !Base.isValid() || Base.getValueAsString().empty())
      report_fatal_error("LGGPU kernarg read requires the native OpenCL ABI",
                         false);
    uint64_t Address = 0;
    if (Base.getValueAsString().getAsInteger(10, Address))
      report_fatal_error("invalid native OpenCL argument-buffer address", false);
    // The record is host-written and read-only while the kernel runs, so the
    // read is invariant and the work-group loop may hoist it.  A 64-bit load
    // covers a pointer argument exactly; scalar arguments truncate the result
    // in IR, which costs nothing because the extra half is never used.
    SDLoc DL(N);
    uint64_t TargetAddress = Address + Offset->getZExtValue();
    SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
    auto Move = [&](uint32_t Word) {
      SDValue Ops[] = {Pred, CurDAG->getTargetConstant(Word, DL, MVT::i32)};
      return SDValue(CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL,
                                            MVT::i32, Ops), 0);
    };
    SDValue PairOps[] = {
        CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
        Move(uint32_t(TargetAddress)),
        CurDAG->getTargetConstant(sub0, DL, MVT::i32),
        Move(uint32_t(TargetAddress >> 32)),
        CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
    SDValue Addr = SDValue(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE,
        DL, MVT::i64, PairOps), 0);
    SDValue Scalar = CurDAG->getRegister(LGGPU::S20, MVT::i32);
    SDValue Ops[] = {Pred, Addr, Scalar,
        CurDAG->getTargetConstant(1, DL, MVT::i32),
        CurDAG->getTargetConstant(0, DL, MVT::i32),
        CurDAG->getEntryNode()};
    MachineSDNode *Res = CurDAG->getMachineNode(LGGPU::LOAD_V_FLAT_B64, DL,
        CurDAG->getVTList(MVT::i64, MVT::Other), Ops);
    ReplaceNode(N, Res);
    return true;
  }
  if (ID && (ID->getZExtValue() == Intrinsic::lggpu_subb_imm_i32 ||
             ID->getZExtValue() == Intrinsic::lggpu_subbrev_imm_i32)) {
    SDValue Data = N->getOperand(1), Borrow = N->getOperand(3);
    auto *Literal = dyn_cast<ConstantSDNode>(N->getOperand(2));
    if (Literal && isFirstLaneValue(Data) && isFirstLaneValue(Borrow)) {
      SDLoc DL(N);
      // The encoded row has no carry register field: hardware reads SCC.
      // MOV sets SCC from a zero/nonzero word. Glue prevents any intervening
      // SCC writer, including a register copy introduced during selection.
      SDNode *Stage = CurDAG->getMachineNode(LGGPU::S_MOV_B32, DL,
          CurDAG->getVTList(MVT::i32, MVT::Glue), Borrow);
      unsigned Opcode = ID->getZExtValue() == Intrinsic::lggpu_subb_imm_i32
                          ? LGGPU::S_SUBB_IMM_U32 : LGGPU::S_SUBBREV_IMM_U32;
      SDValue Ops[] = {Data,
          CurDAG->getTargetConstant(Literal->getZExtValue(), DL, MVT::i32),
          SDValue(Stage, 1)};
      ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops));
      return true;
    }
    // Do not silently put varying VGPR words into scalar arithmetic.
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_read_first_lane_i64) {
    ReplaceNode(N, readFirstLaneI64(N->getOperand(1), SDLoc(N)).getNode());
    return true;
  }
  if (ID && isBufferDescriptorID(ID->getZExtValue())) {
    SDLoc DL(N);
    SDValue Address = readFirstLaneI64(N->getOperand(1), DL);
    // The bound is what the hardware masks an access against.  64 bytes covers a
    // lane's whole operand row (16 A rows x 4 B, or 8 B columns x 4 B); with the
    // offset enable set this bound was measured to be correct (journal section
    // 155/156: a 512^3 GEMM came back bad=0 with 64 and with 4096, so the bound
    // was never the defect -- offen was).
    // descriptor_row: one A row at KMAX=1024 is exactly 4096 bytes, which is also the largest
    // span the instruction's 12-bit immediate offset can name, so a row descriptor plus
    // immediate offsets replaces the per-access 64-bit address computation (journal 786).
    unsigned Extent = ID->getZExtValue() == Intrinsic::lggpu_buffer_descriptor_row ? 4096 :
                      ID->getZExtValue() == Intrinsic::lggpu_buffer_descriptor64 ? 64 :
                      ID->getZExtValue() == Intrinsic::lggpu_buffer_descriptor16 ? 16 : 8;
    unsigned ControlBits = 0x27fac;
    if (ID->getZExtValue() == Intrinsic::lggpu_buffer_descriptor_f32) {
      auto *Channels = dyn_cast<ConstantSDNode>(N->getOperand(2));
      if (!Channels || Channels->getZExtValue() < 1 || Channels->getZExtValue() > 4)
        report_fatal_error("LGGPU float descriptor requires constant channels 1..4");
      unsigned Count = Channels->getZExtValue();
      // Only these tested packed float layouts are exposed. Do not infer
      // support for arbitrary format codes, strides or missing channels.
      constexpr unsigned Formats[] = {4, 11, 13, 14};
      // Format code occupies bits 15+, float numeric format is 7 in bits
      // 12..14. The remaining tested control bits stay fixed at 0xfac.
      // C1/C2 retain the proven 8-byte bound; C3/C4 use 16 bytes. These are
      // tested descriptor bounds, not a claim about arbitrary array strides.
      ControlBits = (Formats[Count - 1] << 15) | (7 << 12) | 0xfac;
      Extent = Count <= 2 ? 8 : 16;
    }
    SDValue Size(CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL, MVT::i32,
        CurDAG->getTargetConstant(Extent, DL, MVT::i32)), 0);
    SDValue Control(CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL, MVT::i32,
        CurDAG->getTargetConstant(ControlBits, DL, MVT::i32)), 0);
    SDValue MetaOps[] = {
        CurDAG->getTargetConstant(LGGPU::SGPR64RegClassID, DL, MVT::i32),
        Size, CurDAG->getTargetConstant(sub0, DL, MVT::i32),
        Control, CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
    SDValue Metadata(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE,
                                           DL, MVT::i64, MetaOps), 0);
    // Two scalar pairs form one aligned quad; all four words are live.
    SDValue Ops[] = {
        CurDAG->getTargetConstant(LGGPU::SGPR128RegClassID, DL, MVT::i32),
        Address, CurDAG->getTargetConstant(sublo64, DL, MVT::i32),
        Metadata, CurDAG->getTargetConstant(subhi64, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE,
                                        DL, MVT::v4i32, Ops));
    return true;
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_extract_sgpr_word) {
    SDLoc DL(N);
    auto *Literal = dyn_cast<ConstantSDNode>(N->getOperand(1));
    SDValue Index = N->getOperand(2);
    if (!Literal || !isFirstLaneValue(Index))
      report_fatal_error("LGGPU SGPR word extraction requires a literal pair and first-lane index");
    uint64_t Bits = Literal->getZExtValue();
    SDValue Words[2];
    for (unsigned I = 0; I != 2; ++I)
      Words[I] = SDValue(CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32,
          DL, MVT::i32, CurDAG->getTargetConstant(
              uint32_t(Bits >> (32 * I)), DL, MVT::i32)), 0);
    SDValue PairOps[] = {
        CurDAG->getTargetConstant(LGGPU::SGPR64RegClassID, DL, MVT::i32),
        Words[0], CurDAG->getTargetConstant(sub0, DL, MVT::i32),
        Words[1], CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
    SDValue Pair(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE,
                                       DL, MVT::i64, PairOps), 0);
    Index = SDValue(CurDAG->getMachineNode(LGGPU::S_AND_IMM_B32,
        DL, MVT::i32, Index, CurDAG->getTargetConstant(1, DL, MVT::i32)), 0);
    // Bound the physical register lookup to the two live tuple words.
    // Stage the verified zero-valued RA and SCC=0 last. Glue prevents a
    // scalar producer from changing SCC between this stage and the read.
    SDNode *Zero = CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL,
        CurDAG->getVTList(MVT::i32, MVT::Glue),
        CurDAG->getTargetConstant(0, DL, MVT::i32));
    SDValue Ops[] = {Pair, Index, SDValue(Zero, 0), SDValue(Zero, 1)};
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::EXTRACT_SGPR_WORD,
                                        DL, MVT::i32, Ops));
    return true;
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_legacy_eq_imm_i32) {
    SDLoc DL(N);
    SDValue Data = N->getOperand(1);
    auto *Literal = dyn_cast<ConstantSDNode>(N->getOperand(2));
    if (!isFirstLaneValue(Data) || !Literal)
      report_fatal_error("LGGPU legacy immediate equality requires first-lane data and a literal");
    SDValue One(CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL,
        MVT::i32, CurDAG->getTargetConstant(1, DL, MVT::i32)), 0);
    SDValue CompareOps[] = {Data, CurDAG->getTargetConstant(
        uint32_t(Literal->getZExtValue()), DL, MVT::i32)};
    SDValue Condition(CurDAG->getMachineNode(LGGPU::S_CMP_IMM, DL,
                                            MVT::Glue, CompareOps), 0);
    // Scalar literal moves also write SCC. Glue keeps compare/select
    // adjacent, forcing the value 1 to be staged before the comparison.
    SDValue SelectOps[] = {One, CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
        CurDAG->getRegister(LGGPU::SCC, MVT::i32), Condition};
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_SELECT_B32, DL,
                                        MVT::i32, SelectOps));
    return true;
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_legacy_ne_i32) {
    SDLoc DL(N);
    SDValue LHS = N->getOperand(1), RHS = N->getOperand(2);
    if (!isFirstLaneValue(LHS) || !isFirstLaneValue(RHS))
      report_fatal_error("LGGPU legacy inequality requires first-lane operands");
    SDValue One(CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL,
        MVT::i32, CurDAG->getTargetConstant(1, DL, MVT::i32)), 0);
    SDValue CompareOps[] = {LHS, RHS};
    SDValue Condition(CurDAG->getMachineNode(LGGPU::LEGACY_NE_SCC, DL,
                                            MVT::Glue, CompareOps), 0);
    // Materialize truth without assuming the full SCC bit pattern. Glue
    // also keeps the SCC-writing constant stage before compare/select.
    SDValue SelectOps[] = {One, CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
        CurDAG->getRegister(LGGPU::SCC, MVT::i32), Condition};
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_SELECT_B32, DL,
                                        MVT::i32, SelectOps));
    return true;
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_read_first_lane) {
    SDLoc DL(N);
    // The machine descriptor gives this value an SGPR destination. A
    // following vector operation may consume that scalar through AnyReg;
    // do not replace the lane read with a vector copy of the IR argument.
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                    N->getOperand(1),
                    CurDAG->getTargetConstant(0, DL, MVT::i32),
                    CurDAG->getTargetConstant(0, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_FIRSTV2S_B32, DL,
                                        MVT::i32, Ops));
    return true;
  }
  if (ID && (ID->getZExtValue() == Intrinsic::lggpu_read_lane_zero ||
             ID->getZExtValue() == Intrinsic::lggpu_broadcast_zero)) {
    const bool Broadcast = ID->getZExtValue() == Intrinsic::lggpu_broadcast_zero;
    SDValue Data = N->getOperand(1);
    // A varying vector word must never masquerade as a scalar broadcast.
    // The explicit first-lane producer gives Data a scalar register class.
    if (!Broadcast || isFirstLaneValue(Data)) {
      SDLoc DL(N);
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), Data,
                      CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
                      CurDAG->getTargetConstant(0, DL, MVT::i32),
                      CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(
          Broadcast ? LGGPU::V_S2V_B32 : LGGPU::V_V2S_B32,
          DL, MVT::i32, Ops));
      return true;
    }
  }
  // Explicit constant predicates remain native operations instead of
  // being folded like generic icmp/fcmp. Each row states its type and
  // operand form; the public opcode defines the width, including low16.
  struct ConstantCompare {
    unsigned ID, FalseOpcode, TrueOpcode;
    bool Immediate;
  };
  static const ConstantCompare ConstantCompares[] = {
      {Intrinsic::lggpu_cmp_constant_i16, LGGPU::V_CMP_F_I16, LGGPU::V_CMP_TRU_I16, false},
      {Intrinsic::lggpu_cmp_constant_u16, LGGPU::V_CMP_F_U16, LGGPU::V_CMP_TRU_U16, false},
      {Intrinsic::lggpu_cmp_constant_i32, LGGPU::V_CMP_F_I32, LGGPU::V_CMP_TRU_I32, false},
      {Intrinsic::lggpu_cmp_constant_u32, LGGPU::V_CMP_F_U32, LGGPU::V_CMP_TRU_U32, false},
      {Intrinsic::lggpu_cmp_constant_i64, LGGPU::V_CMP_F_I64, LGGPU::V_CMP_TRU_I64, false},
      {Intrinsic::lggpu_cmp_constant_u64, LGGPU::V_CMP_F_U64, LGGPU::V_CMP_TRU_U64, false},
      {Intrinsic::lggpu_cmp_constant_f16, LGGPU::V_CMP_F_F16, LGGPU::V_CMP_TRU_F16, false},
      {Intrinsic::lggpu_cmp_constant_f32, LGGPU::V_CMP_F_F32, LGGPU::V_CMP_TRU_F32, false},
      {Intrinsic::lggpu_cmp_constant_f64, LGGPU::V_CMP_F_F64, LGGPU::V_CMP_TRU_F64, false},
      {Intrinsic::lggpu_cmp_constant_imm_i16, LGGPU::V_CMP_IMM_F_I16, LGGPU::V_CMP_IMM_TRU_I16, true},
      {Intrinsic::lggpu_cmp_constant_imm_u16, LGGPU::V_CMP_IMM_F_U16, LGGPU::V_CMP_IMM_TRU_U16, true},
      {Intrinsic::lggpu_cmp_constant_imm_i32, LGGPU::V_CMP_IMM_F_I32, LGGPU::V_CMP_IMM_TRU_I32, true},
      {Intrinsic::lggpu_cmp_constant_imm_u32, LGGPU::V_CMP_IMM_F_U32, LGGPU::V_CMP_IMM_TRU_U32, true},
      {Intrinsic::lggpu_cmp_constant_imm_f16, LGGPU::V_CMP_IMM_F_F16, LGGPU::V_CMP_IMM_TRU_F16, true},
      {Intrinsic::lggpu_cmp_constant_imm_f32, LGGPU::V_CMP_IMM_F_F32, LGGPU::V_CMP_IMM_TRU_F32, true},
  };
  for (const auto &Compare : ConstantCompares) {
    if (!ID || ID->getZExtValue() != Compare.ID)
      continue;
    SDLoc DL(N);
    auto *Truth = dyn_cast<ConstantSDNode>(N->getOperand(3));
    if (!Truth || Truth->getZExtValue() > 1)
      report_fatal_error("LGGPU constant compare requires literal predicate 0 or 1");
    unsigned Opcode = Truth->isZero() ? Compare.FalseOpcode : Compare.TrueOpcode;
    SDValue Gate = CurDAG->getRegister(LGGPU::P0, MVT::i32);
    SDValue Mask;
    if (Compare.Immediate) {
      SDValue RHS = N->getOperand(2);
      uint32_t Bits;
      if (auto *Integer = dyn_cast<ConstantSDNode>(RHS))
        Bits = uint32_t(Integer->getZExtValue());
      else if (auto *Float = dyn_cast<ConstantFPSDNode>(RHS))
        Bits = uint32_t(Float->getValueAPF().bitcastToAPInt().getZExtValue());
      else
        report_fatal_error("LGGPU immediate constant compare requires literal RHS");
      SDValue Ops[] = {Gate, N->getOperand(1),
                      CurDAG->getTargetConstant(Bits, DL, MVT::i32)};
      Mask = SDValue(CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops), 0);
    } else {
      // The public F/TRU 64-bit rows have single-word GJ11 and pair GK11.
      // Their result ignores both values; preserve that operand layout
      // rather than forcing an i64 tuple through a 32-bit register field.
      SDValue LHS = N->getOperand(1);
      if (LHS.getValueType().getSizeInBits() == 64)
        LHS = CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32, LHS);
      SDValue Ops[] = {Gate, LHS, N->getOperand(2),
                      CurDAG->getTargetConstant(0, DL, MVT::i32),
                      CurDAG->getTargetConstant(0, DL, MVT::i32)};
      Mask = SDValue(CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops), 0);
    }
    // Inactive bits of the raw compare destination are not a value ABI.
    // Return only the active-lane mask, with a normal tracked dependency.
    SDValue AndOps[] = {Gate, Mask};
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_AND_B32, DL, MVT::i32, AndOps));
    return true;
  }
  if (ID && (ID->getZExtValue() == Intrinsic::lggpu_quadmask_i32 ||
             ID->getZExtValue() == Intrinsic::lggpu_wqm_i32)) {
    // Keep scalar provenance explicit. The result is a numeric mask;
    // neither instruction changes the active-lane predicate here.
    SDValue Source = N->getOperand(1);
    if (!isFirstLaneValue(Source))
      report_fatal_error("LGGPU scalar mask intrinsic requires read.first.lane input");
    unsigned Opcode = ID->getZExtValue() == Intrinsic::lggpu_quadmask_i32
                          ? LGGPU::S_QUADMASK_B32 : LGGPU::S_WQM_B32;
    ReplaceNode(N, CurDAG->getMachineNode(Opcode, SDLoc(N), MVT::i32, Source));
    return true;
  }
  if (ID && (ID->getZExtValue() == Intrinsic::lggpu_sin_turns_f32 ||
             ID->getZExtValue() == Intrinsic::lggpu_cos_turns_f32)) {
    SDLoc DL(N);
    // This explicit native interface already uses turns. Do not route
    // generic radian-valued FSIN/FCOS here without range/accuracy handling.
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                    N->getOperand(1),
                    CurDAG->getTargetConstant(0, DL, MVT::i32),
                    CurDAG->getTargetConstant(0, DL, MVT::i32)};
    unsigned Opcode = ID->getZExtValue() == Intrinsic::lggpu_sin_turns_f32
                          ? LGGPU::V_SIN_F32 : LGGPU::V_COS_F32;
    ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, MVT::f32, Ops));
    return true;
  }
  if (ID && (ID->getZExtValue() == Intrinsic::lggpu_max3_f32 ||
             ID->getZExtValue() == Intrinsic::lggpu_min3_f32 ||
             ID->getZExtValue() == Intrinsic::lggpu_med3_f32)) {
    SDLoc DL(N);
    // Three-input max/min/median: (predicate, a, b, c, mod, clmp).  Only the
    // explicit intrinsic reaches these rows.  The ISA records that they flush a
    // denormal candidate to a signed zero before comparing, so synthesizing one
    // from a maxnum chain would change results on denormals; a caller that wants
    // the row must ask for it (journal section 296/298).
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(1),
                     N->getOperand(2), N->getOperand(3),
                     CurDAG->getTargetConstant(0, DL, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32)};
    const uint64_t IDv = ID->getZExtValue();
    unsigned Opcode = IDv == Intrinsic::lggpu_max3_f32 ? LGGPU::V_MAX3_F32
                          : IDv == Intrinsic::lggpu_min3_f32
                                ? LGGPU::V_MIN3_F32
                                : LGGPU::V_MED3_F32;
    ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, MVT::f32, Ops));
    return true;
  }
  unsigned CubeOpcode = 0;
  if (ID) {
    switch (ID->getZExtValue()) {
    case Intrinsic::lggpu_cubema_f32:
      CubeOpcode = LGGPU::V_CUBEMA_F32;
      break;
    case Intrinsic::lggpu_cubeface_f32:
      CubeOpcode = LGGPU::V_CUBEFACE_F32;
      break;
    case Intrinsic::lggpu_cubes_f32:
      CubeOpcode = LGGPU::V_CUBES_F32;
      break;
    case Intrinsic::lggpu_cubet_f32:
      CubeOpcode = LGGPU::V_CUBET_F32;
      break;
    default:
      break;
    }
  }
  if (CubeOpcode) {
    SDLoc DL(N);
    // Operand zero is the intrinsic ID, followed by x,y,z. All four
    // instructions share this layout: predicate, three coordinates,
    // source modifiers, clamp. Keep modifiers and clamp explicitly zero,
    // matching the native forms checked by the finite-input KCD fixture.
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                    N->getOperand(1), N->getOperand(2), N->getOperand(3),
                    CurDAG->getTargetConstant(0, DL, MVT::i32),
                    CurDAG->getTargetConstant(0, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(CubeOpcode, DL, MVT::f32, Ops));
    return true;
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_mbcnt) {
    SDLoc DL(N);
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                    N->getOperand(1), N->getOperand(2),
                    CurDAG->getTargetConstant(0, DL, MVT::i32),
                    CurDAG->getTargetConstant(0, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_MBCNT_U32, DL, MVT::i32, Ops));
    return true;
  }
  return false;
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
                       N->getOperand(1-I)};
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
    SDNode *Stage = CurDAG->getMachineNode(LGGPU::S_AND_IMM_B32, DL,
        CurDAG->getVTList(MVT::i32, MVT::Glue), StageOps);
    SDValue Ops[] = {Data,
        CurDAG->getTargetConstant(Literal->getZExtValue(), DL, MVT::i32),
        SDValue(Stage, 1)};
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_ADDC_IMM_U32, DL,
                                        MVT::i32, Ops));
    return true;
  }

  // LLVM spells wrapping a-b-1 as a+(~b). Preserve the minuend and the
  // original subtrahend, and stage the fixed verified borrow context.
  for (unsigned I = 0; I != 2; ++I) {
    SDValue A = N->getOperand(I), Complement = N->getOperand(1-I);
    if (Complement.getOpcode() != ISD::XOR)
      continue;
    auto *All = dyn_cast<ConstantSDNode>(Complement.getOperand(1));
    SDValue B = Complement.getOperand(0);
    if (!All || !All->isAllOnes() || !isFirstLaneValue(A) || !isFirstLaneValue(B))
      continue;
    SDLoc DL(N);
    SDNode *Borrow = CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL,
        CurDAG->getVTList(MVT::i32, MVT::Glue),
        CurDAG->getTargetConstant(1, DL, MVT::i32));
    SDValue Ops[] = {A, B, SDValue(Borrow, 0), SDValue(Borrow, 1)};
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_SUBB_U32, DL, MVT::i32, Ops));
    return true;
  }

  // Wrapping (a+b)+1, with two explicit first-lane values. The constant
  // may be reassociated into either inner operand, so inspect both levels.
  for (unsigned I = 0; I != 2; ++I) {
    SDValue Inner = N->getOperand(I), Other = N->getOperand(1-I);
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
          A = Inner.getOperand(1-J);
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
    SDNode *Carry = CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL,
        CurDAG->getVTList(MVT::i32, MVT::Glue),
        CurDAG->getTargetConstant(1, DL, MVT::i32));
    SDValue Ops[] = {A, B, SDValue(Carry, 0), SDValue(Carry, 1)};
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_ADDC_U32, DL, MVT::i32, Ops));
    return true;
  }
  return false;
}

// The f32 immediate rows the vendor actually emits: v_add_imm_f32 (3,951
// corpus words) and v_mul_imm_f32 (4,917).  The literal is the f32 bit
// pattern, so the constant no longer needs a VGPR of its own.  DAGCombine
// already puts the constant on the right and rewrites a subtraction into
// `fadd x, -C` with the sign inside the literal; explicit nnan nsz can recover
// the direct subtraction row from a negative addend.
bool LGGPUDAGToDAGISel::selectF32ImmediateALU(SDNode *N) {
  if (N->getValueType(0) != MVT::f32)
    return false;
  auto *Literal = dyn_cast<ConstantFPSDNode>(N->getOperand(1));
  if (!Literal)
    return false;
  unsigned Opcode = 0;
  switch (N->getOpcode()) {
  case ISD::FADD: Opcode = LGGPU::V_ADD_IMM_F32; break;
  case ISD::FMUL:
    Opcode = permitsLegacyF32(CurDAG, N) ? LGGPU::V_MUL_LEGACY_IMM_F32
                                         : LGGPU::V_MUL_IMM_F32;
    break;
  default: break;
  }
  APInt Bits = Literal->getValueAPF().bitcastToAPInt();
  // FSub against a literal becomes FAdd with its negated value in
  // DAGCombine. With nnan nsz, recover the direct subtraction row
  // from a negative addend. Flip only the sign bit of the literal;
  // this leaves every magnitude bit and the source direction intact.
  if (N->getOpcode() == ISD::FADD && Bits.getBitWidth() == 32 &&
      Bits[31] && N->getFlags().hasNoNaNs() &&
      N->getFlags().hasNoSignedZeros()) {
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
  const bool ReverseF32Sub =
      N->getOpcode() == ISD::FSUB && VT == MVT::f32 &&
      N->getFlags().hasNoNaNs() && N->getFlags().hasNoSignedZeros();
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
  Ops.push_back(Pred);     // PJ2 (Predicate2)
  Ops.push_back(Src0);     // GJ11 (GeneralSource11)
  Ops.push_back(Src1);     // GK11 (GeneralSource11)
  if (HasVcc)
    Ops.push_back(Vcc);    // RD8 (Vcc8)
  Ops.push_back(Mod2);     // M.mod2 (Modifier)
  Ops.push_back(Clmp1);    // M.clmp1 (Modifier)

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
    case ISD::ADD: case ISD::SUB: case ISD::MUL:
    case ISD::AND: case ISD::OR: case ISD::XOR:
    // Shifts use the same widening: the 32-bit row shifts the widened value and
    // the low half is the narrow result.  An amount at or past the narrow width
    // is poison in IR, so no masking is needed here.  Without these the selector
    // aborted on a re-narrowed shift ("Cannot select: i16 = shl", journal
    // section 184).
    case ISD::SHL: case ISD::SRL: case ISD::SRA: case ISD::ROTR:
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
          SDValue Ops[] = {Pred, Widen(N->getOperand(0)),
                           Widen(N->getOperand(1)),
                           CurDAG->getRegister(LGGPU::ZERO, MVT::i32), Mod2,
                           Clmp1};
          Wide = SDValue(CurDAG->getMachineNode(Opc, DL, MVT::i32, Ops), 0);
        } else {
          SDValue Ops[] = {Pred, Widen(N->getOperand(0)),
                           Widen(N->getOperand(1)), Mod2, Clmp1};
          Wide = SDValue(CurDAG->getMachineNode(Opc, DL, MVT::i32, Ops), 0);
        }
        ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::COPY, DL,
                                              MVT::i16, Wide));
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
      Opcode = N->getOpcode() == ISD::AND ? LGGPU::S_ANDN1_B32
                                          : LGGPU::S_ORN1_B32;
      Ops[0] = Original;
      Ops[1] = Other;
    } else {
      // a & ~b keeps the complement's original in native source two.
      Opcode = N->getOpcode() == ISD::AND ? LGGPU::S_ANDN2_B32
                                          : LGGPU::S_ORN2_B32;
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
          ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_BITSET0_B32,
                                                SDLoc(N), MVT::i32, Ops));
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
    if (Mask.getOpcode() != ISD::SHL ||
        !isFirstLaneValue(Mask.getOperand(1)))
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
  unsigned Opcode = N->getOpcode() == ISD::SHL ? LGGPU::S_SLLREV_IMM_B32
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
// row from the operation and its flags, and replace the node -- and they used to
// be ~60 lines of inline bodies in the middle of selectBinaryALU, between the
// shift row and the scalar-op table.  Extracted so selectBinaryALU reads as a
// dispatch table: one line per shape, in the same order as before.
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
      unsigned Opcode = Subtract
          ? (Signed ? LGGPU::S_SUB_IMM_I32 : LGGPU::S_SUB_IMM_U32)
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
      case ISD::SMIN: Opcode = LGGPU::S_MIN_IMM_I32; break;
      case ISD::SMAX: Opcode = LGGPU::S_MAX_IMM_I32; break;
      case ISD::UMIN: Opcode = LGGPU::S_MIN_IMM_U32; break;
      case ISD::UMAX: Opcode = LGGPU::S_MAX_IMM_U32; break;
      default: llvm_unreachable("integer min/max checked above");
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
                            ? LGGPU::S_MUL_IMM_U32 : LGGPU::S_MUL_IMM_I32;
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
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_INEG_I32, SDLoc(N),
                                          MVT::i32, Ops));
    return true;
  }
  // The native reverse form takes register first, literal second,
  // and computes literal-register. Preserve the IR subtraction order.
  SDLoc DL(N);
  SDValue Ops[] = {Value, CurDAG->getTargetConstant(
      uint32_t(Imm->getZExtValue()), DL, MVT::i32)};
  unsigned Opcode = N->getFlags().hasNoSignedWrap()
                        ? LGGPU::S_SUBREV_IMM_I32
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
        ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_PACK_IMM_UNORM16_F32,
                                            DL, MVT::i32, Ops));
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
        ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_PACK_UNORM16_F32,
                                            DL, MVT::i32, Ops));
        return true;
      }
      SDValue A = packedRTZSource(Lo, false);
      SDValue B = packedRTZSource(HighValue, true);
      if (A && B) {
        SDLoc DL(N);
        SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), A, B,
                        CurDAG->getTargetConstant(0, DL, MVT::i32),
                        CurDAG->getTargetConstant(0, DL, MVT::i32)};
        ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_PACK_F16RTZ_F32,
                                            DL, MVT::i32, Ops));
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
          SDValue Ops[] = {
              CurDAG->getRegister(LGGPU::P0, MVT::i32), A,
              CurDAG->getTargetConstant(Literal.bitcastToAPInt(), DL, MVT::i32)};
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
          SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), NormA, NormB,
                          CurDAG->getTargetConstant(0, DL, MVT::i32),
                          CurDAG->getTargetConstant(0, DL, MVT::i32)};
          ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_PACK_SNORM16_F32,
                                              DL, MVT::i32, Ops));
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
        SDValue Ops[] = {
            CurDAG->getRegister(LGGPU::P0, MVT::i32), A,
            CurDAG->getTargetConstant(Bits, DL, MVT::i32)};
        ReplaceNode(N, CurDAG->getMachineNode(
                           Signed ? LGGPU::V_PACK_IMM_I16_I32
                                  : LGGPU::V_PACK_IMM_U16_U32,
                           DL, MVT::i32, Ops));
        return true;
      }
      SDValue B = saturatedInteger(HighValue, Signed, 16);
      if (!B)
        continue;
      SDValue Ops[] = {
          CurDAG->getRegister(LGGPU::P0, MVT::i32), A, B,
          CurDAG->getTargetConstant(0, DL, MVT::i32),
          CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(
                         Signed ? LGGPU::V_PACK_I16_I32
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
  if (N->getOpcode() != ISD::OR || N->getValueType(0) != MVT::i32)
    return false;
  {
    // Bit selection: (a & mask) | (b & ~mask).  BFI's first source is
    // the mask, its second supplies the set bits, and its third supplies
    // the clear bits.  Require complementary masks; otherwise replacing
    // the OR would invent bits that neither AND produces in the IR.
    auto MaskedSource = [](SDValue Value, SDValue &Source,
                           const ConstantSDNode *&Mask) {
      if (Value.getOpcode() != ISD::AND ||
          !Value.getNode()->hasOneUse())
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
        (uint32_t(MaskA->getZExtValue()) ^
         uint32_t(MaskB->getZExtValue())) == 0xffffffffu) {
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
        SDValue Selector(CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32,
                                                DL, MVT::i32, SelectOps), 0);
        SDValue Ops[] = {
            CurDAG->getRegister(LGGPU::P0, MVT::i32), LowA ? A : B,
            LowA ? B : A, Selector,
            CurDAG->getTargetConstant(0, DL, MVT::i32),
            CurDAG->getTargetConstant(0, DL, MVT::i32)};
        ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_BYTEPERM_B32,
                                              DL, MVT::i32, Ops));
        return true;
      }
      // Keep a normal DAG constant so register materialisation emits the
      // mask move.  BFI has three register sources and no IK32 field.
      SDValue Ops[] = {
          CurDAG->getRegister(LGGPU::P0, MVT::i32),
          CurDAG->getConstant(uint32_t(MaskA->getZExtValue()), DL, MVT::i32),
          A, B, CurDAG->getTargetConstant(0, DL, MVT::i32),
          CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_BFI_B32, DL,
                                            MVT::i32, Ops));
      return true;
    }
  }
  return false;
}

// The scalar rows: an i32 operation whose two sources are both explicit
// first-active-lane results stays in SGPRs, because a single uniform input does not
// make a varying expression uniform -- the rule is kept local and visible rather
// than inferred from wave uniformity.  The descriptor supplies the implicit SCC
// definition and the return copies back to a VGPR; both sources stay in IR order,
// which matters for SUB.
//
// The signed/unsigned choice follows the IR promises and nothing else: MUL takes the
// unsigned row only under nuw, ADD/SUB take the signed row only under nsw, and plain
// wrapping IR keeps the unsigned spelling.  SCC is clobbered, not returned as an
// LLVM overflow result.
//
// Extracted from selectBinaryALU, where it sat between the shift-immediate row and
// the f64 block; body unchanged.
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
    ScalarOpcode = N->getFlags().hasNoUnsignedWrap() ? LGGPU::S_MUL_U32
                                                   : LGGPU::S_MUL_I32;
    break;
  case ISD::ADD:
    // Both rows agree on the low word. An explicit signed no-wrap promise
    // selects the signed row; plain wrapping IR keeps its existing row.
    // SCC is clobbered, not returned as an LLVM overflow result.
    ScalarOpcode = N->getFlags().hasNoSignedWrap() ? LGGPU::S_ADD_I32
                                                 : LGGPU::S_ADD_U32;
    break;
  case ISD::SUB:
    ScalarOpcode = N->getFlags().hasNoSignedWrap() ? LGGPU::S_SUB_I32
                                                 : LGGPU::S_SUB_U32;
    break;
  // AND retains its existing predicate-only destination contract.
  case ISD::OR:  ScalarOpcode = LGGPU::S_OR_B32; break;
  case ISD::XOR: ScalarOpcode = LGGPU::S_XOR_B32; break;
  // LLVM defines i32 shifts only below 32; native masking agrees there.
  case ISD::SHL: ScalarOpcode = LGGPU::S_SLL_B32; break;
  case ISD::SRL: ScalarOpcode = LGGPU::S_SRL_B32; break;
  case ISD::SRA: ScalarOpcode = LGGPU::S_SRA_B32; break;
  case ISD::ROTR: ScalarOpcode = LGGPU::S_ROTR_B32; break;
  case ISD::MULHS: ScalarOpcode = LGGPU::S_MUL_HI_I32; break;
  case ISD::MULHU: ScalarOpcode = LGGPU::S_MUL_HI_U32; break;
  case ISD::SMIN: ScalarOpcode = LGGPU::S_MIN_I32; break;
  case ISD::SMAX: ScalarOpcode = LGGPU::S_MAX_I32; break;
  case ISD::UMIN: ScalarOpcode = LGGPU::S_MIN_U32; break;
  case ISD::UMAX: ScalarOpcode = LGGPU::S_MAX_U32; break;
  default: break;
  }
  if (ScalarOpcode &&
      isFirstLaneValue(N->getOperand(0)) &&
      isFirstLaneValue(N->getOperand(1))) {
    // Preserve both sources in IR order (especially SUB). The descriptor
    // supplies the implicit SCC definition; the return copies back to VGPR.
    SDValue Ops[] = {N->getOperand(0), N->getOperand(1)};
    ReplaceNode(N, CurDAG->getMachineNode(ScalarOpcode, SDLoc(N), MVT::i32, Ops));
    return true;
  }
  return false;
}

// The general i32 immediate rows: one VGPR source and one full 32-bit literal.  They
// have to stay after the NOT/XNOR patterns above, which give `xor x,-1` a more
// specific one-source meaning.
//
// ADD and SUB use only the unsigned rows, and the reason is a hardware
// counterexample rather than a spelling preference: on this part the signed
// `v_add_imm_i32` and `v_sub_imm_i32` do not write their result.  KCD readback left
// the destination at its input value for discriminating inputs, which matches why
// the ISA probe files both as observation-only and why neither appears in the vendor
// corpus.  The unsigned rows are the ones the vendor compiler actually emits, and a
// wrapping add is bit-identical either way; a negative ADD literal becomes unsigned
// SUB with its two's-complement negation.  Evidence:
// loonggpu-re/journal/lg200/llvm-i32-imm-20261008.md.
//
// MUL does take the signed spelling under nsw, because nsw is a promise and not
// saturating arithmetic; signed ADD/SUB stay excluded by the counterexample above.
//
// Extracted from selectBinaryALU, where it sat after the high-multiply row; body
// unchanged.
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
    // with their two's-complement negation. Evidence:
    // loonggpu-re/journal/lg200/llvm-i32-imm-20261008.md.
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
      case ISD::AND: Opcode = LGGPU::V_AND_IMM_B32; break;
      case ISD::OR:  Opcode = LGGPU::V_OR_IMM_B32; break;
      case ISD::XOR:
        // DAGCombine folds ~(a xor C) into a xor ~C. A negative folded
        // literal can use XNOR with its complement: a xor K = ~(a xor ~K).
        // Positive literals retain XOR; the all-ones NOT case was handled
        // above. Both paths preserve every bit of the original expression.
        Opcode = (Imm & 0x80000000u) ? LGGPU::V_XNOR_IMM_B32
                                     : LGGPU::V_XOR_IMM_B32;
        if (Imm & 0x80000000u)
          Imm = ~Imm;
        break;
      default: break;
      }
      if (Opcode) {
        SDLoc DL(N);
        SDValue Ops[] = {
            CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(0),
            CurDAG->getTargetConstant(Imm, DL, MVT::i32)};
        ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops));
        return true;
      }
    }
  }
  return false;
}

// High multiply against a literal: `v_mul_hi_imm_u32` / `_i32` keep the literal in
// IK32 like the other immediate rows, so the constant no longer needs a VGPR of its
// own.  That is the vendor's word for `mulhu(a, 5)` / `mulhs(a, 7)`
// (`v_mul_hi.imm.u32 p0, v0, v0, 0x5`).  Both ops are commutative, so a constant on
// either side is the literal -- the operand order is checked explicitly rather than
// relying on the constant-to-the-right canonicalisation -- and a negative literal
// keeps its two's-complement bits (`mulhs(a, -5)` -> IK32 0xfffffffb), which is what
// the vendor prints as `0xfffffffffffffffb`.
//
// Extracted from selectBinaryALU, where it sat between the min/max immediate row
// and the general immediate rows; body unchanged.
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
      unsigned Opcode = N->getOpcode() == ISD::MULHU
                            ? LGGPU::V_MUL_HI_IMM_U32
                            : LGGPU::V_MUL_HI_IMM_I32;
      SDLoc DL(N);
      SDValue Ops[] = {
          CurDAG->getRegister(LGGPU::P0, MVT::i32), Src,
          CurDAG->getTargetConstant(uint32_t(Literal->getZExtValue()), DL,
                                    MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops));
      return true;
    }
  }
  return false;
}

// min/max with one constant source: the literal lives in IK32 and the other source
// stays in a VGPR.  Min/max are symmetric, so the constant may be either operand.
//
// The strict float forms are admitted here and only with nnan+nsz, and the reason is
// a reachability fact rather than a preference: a float min/max with a constant
// operand never reaches the selector as FMINNUM, because the custom lowering turns
// it into FMINIMUM/FMAXIMUM under nnan+nsz (and into a NaN-fixup select chain
// without them).  Matching only FMINNUM left v_min_imm_f32 / v_max_imm_f32
// unreachable, so `minnum(x, 0.5)` cost a v_mov_imm_b32 plus the register row
// instead of the single immediate row (journal section 301).
//
// Extracted from selectBinaryALU, where it sat after the rev_imm shift rows; body
// unchanged.
bool LGGPUDAGToDAGISel::selectMinMaxImmediateALU(SDNode *N) {
  const EVT VT = N->getValueType(0);
  const unsigned Op = N->getOpcode();
  if (Op != ISD::SMIN && Op != ISD::SMAX && Op != ISD::UMIN && Op != ISD::UMAX &&
      Op != ISD::FMINNUM && Op != ISD::FMAXNUM &&
      // A float min/max with a constant operand never reaches the selector as
      // FMINNUM: the custom lowering turns it into FMINIMUM/FMAXIMUM under
      // nnan+nsz (and into a NaN-fixup select chain without them).  Matching only
      // FMINNUM left v_min_imm_f32 / v_max_imm_f32 unreachable, so
      // `minnum(x, 0.5)` cost a v_mov_imm_b32 plus the register row instead of the
      // single immediate row (journal section 301).  Admit the strict forms only
      // with nnan+nsz, where minimum/maximum and minnum/maxnum agree.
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
      case ISD::SMIN:    Opcode = LGGPU::V_MIN_IMM_I32; break;
      case ISD::SMAX:    Opcode = LGGPU::V_MAX_IMM_I32; break;
      case ISD::UMIN:    Opcode = LGGPU::V_MIN_IMM_U32; break;
      case ISD::UMAX:    Opcode = LGGPU::V_MAX_IMM_U32; break;
      case ISD::FMINNUM:
      case ISD::FMINIMUM: Opcode = LGGPU::V_MIN_IMM_F32; break;
      case ISD::FMAXNUM:
      case ISD::FMAXIMUM: Opcode = LGGPU::V_MAX_IMM_F32; break;
      default: llvm_unreachable("min/max opcode checked above");
      }
      uint32_t Bits = IntLit
                          ? uint32_t(IntLit->getZExtValue())
                          : uint32_t(FloatLit->getValueAPF()
                                         .bitcastToAPInt().getZExtValue());
      SDLoc DL(N);
      SDValue Ops[] = {
          CurDAG->getRegister(LGGPU::P0, MVT::i32), Src,
          CurDAG->getTargetConstant(Bits, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, VT, Ops));
      return true;
    }
  }
  return false;
}

// min(min(a,b),c) and max(max(a,b),c) are one three-source row.  The nested call
// may sit on either side of the outer one, and the inner value must have one use,
// otherwise fusing it would drop the value its other consumer needs.  For f32 both
// calls must waive NaN and signed-zero corner cases; KCD witnesses only finite
// inputs.
//
// Extracted from selectBinaryALU, where it sat after the median-of-three row; body
// unchanged.
bool LGGPUDAGToDAGISel::selectThreeSourceMinMaxALU(SDNode *N) {
  const EVT VT = N->getValueType(0);
  const unsigned Op = N->getOpcode();
  if (Op != ISD::SMIN && Op != ISD::SMAX && Op != ISD::UMIN && Op != ISD::UMAX &&
      Op != ISD::FMINNUM && Op != ISD::FMAXNUM)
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
    if (Inner.getOpcode() == N->getOpcode() &&
        Inner.getNode()->hasOneUse() &&
        (VT != MVT::f32 ||
         (Inner.getNode()->getFlags().hasNoNaNs() &&
          Inner.getNode()->getFlags().hasNoSignedZeros()))) {
      unsigned Opcode = 0;
      switch (N->getOpcode()) {
      case ISD::SMIN: Opcode = LGGPU::V_MIN3_I32; break;
      case ISD::SMAX: Opcode = LGGPU::V_MAX3_I32; break;
      case ISD::UMIN: Opcode = LGGPU::V_MIN3_U32; break;
      case ISD::UMAX: Opcode = LGGPU::V_MAX3_U32; break;
      case ISD::FMINNUM: Opcode = LGGPU::V_MIN3_F32; break;
      case ISD::FMAXNUM: Opcode = LGGPU::V_MAX3_F32; break;
      default: llvm_unreachable("three-source min/max opcode checked above");
      }
      SDLoc DL(N);
      SDValue Ops[] = {
          CurDAG->getRegister(LGGPU::P0, MVT::i32),
          Inner.getOperand(0), Inner.getOperand(1), Third,
          CurDAG->getTargetConstant(0, DL, MVT::i32),
          CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, VT, Ops));
      return true;
    }
  }
  return false;
}

// The rev_imm shift rows: IK32 is the *value* and the register is the count.  KCD
// exposed the direction -- encoding `shl x,5` as v_sllrev_imm produced
// `5 << (x & 31)`, not `x << 5` -- so only `shl/lshr/ashr/rotr constant_value,
// variable_count` is matched here; ordinary constant-count shifts keep the
// proven register-source path.
//
// Extracted from selectBinaryALU, where it sat after the f32 immediate rows; body
// unchanged.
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
      case ISD::SHL:  Opcode = LGGPU::V_SLLREV_IMM_B32; break;
      case ISD::SRL:  Opcode = LGGPU::V_SRLREV_IMM_B32; break;
      case ISD::SRA:  Opcode = LGGPU::V_SRAREV_IMM_B32; break;
      case ISD::ROTR: Opcode = LGGPU::V_ROTRREV_IMM_B32; break;
      default: llvm_unreachable("immediate-value shift checked above");
      }
      SDLoc DL(N);
      SDValue Ops[] = {
          CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(1),
          CurDAG->getTargetConstant(
              uint32_t(Value->getZExtValue()), DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops));
      return true;
    }
  }
  return false;
}

// median(a,b,c) = max(min(a,b), min(max(a,b),c)), which is one MED3 row.  The whole
// expression has to match, including the same unordered (a,b) pair in both inner
// calls: a shorter test could discard an unrelated IR input.  Either child of a
// commutative min/max may come first.  For f32 every inner call must waive NaN and
// signed-zero corner cases too, because our hardware inputs are finite and nonzero
// and those semantics stay unclaimed.
//
// The f32 flag guard just above stays in the caller: it *rejects* the node rather
// than selecting it, so it cannot become part of this helper without changing what
// selectBinaryALU answers for an FMINNUM it does not match.
//
// Extracted from selectBinaryALU, where it sat between the fractional-part row and
// the min/max rows; body unchanged.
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
    const unsigned MinOp = N->getOpcode() == ISD::SMAX ? ISD::SMIN
                           : N->getOpcode() == ISD::UMAX ? ISD::UMIN
                                                             : ISD::FMINNUM;
    const unsigned MedOp = N->getOpcode() == ISD::SMAX ? LGGPU::V_MED3_I32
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
        if (Hi.getOpcode() != N->getOpcode() ||
            !Hi.getNode()->hasOneUse())
          continue;
        SDValue A = Lo.getOperand(0), B = Lo.getOperand(1);
        bool SamePair =
            (Hi.getOperand(0) == A && Hi.getOperand(1) == B) ||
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
        SDValue Ops[] = {
            CurDAG->getRegister(LGGPU::P0, MVT::i32), A, B, Third,
            CurDAG->getTargetConstant(0, DL, MVT::i32),
            CurDAG->getTargetConstant(0, DL, MVT::i32)};
        ReplaceNode(N, CurDAG->getMachineNode(MedOp, DL, VT, Ops));
        return true;
      }
    }
  }
  return false;
}

// `x ^ 0xffffffff` is bitwise NOT, and when the complemented value is itself one
// binary operation the whole thing is that operation's complemented row: NAND,
// NOR, XNOR.  The scalar forms need both original inputs to be explicit uniform
// reads; the vector XNOR row takes the two sources directly.  A partial mask is
// none of these and must keep its ordinary XOR.
//
// Extracted from selectBinaryALU, where it sat after the subtraction family;
// body unchanged.
bool LGGPUDAGToDAGISel::selectComplementFormsALU(SDNode *N) {
  if (N->getOpcode() != ISD::XOR || N->getValueType(0) != MVT::i32)
    return false;
  {
    // A complete i32 mask is bitwise NOT.  Keep this ordinary IR shape
    // distinct from XOR with a general second input.
    auto *Mask = dyn_cast<ConstantSDNode>(N->getOperand(1));
    if (Mask && Mask->getZExtValue() == 0xffffffffu) {
      SDLoc DL(N);
      SDValue Src = N->getOperand(0);
      if (isFirstLaneValue(Src)) {
        // A complete complement of an explicitly uniform value can stay
        // in SGPRs. The result returns through the normal VGPR ABI copy.
        SDValue ScalarOps[] = {Src};
        ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_NOT_B32, DL,
                                              MVT::i32, ScalarOps));
        return true;
      }
      if ((Src.getOpcode() == ISD::AND || Src.getOpcode() == ISD::OR) &&
          isFirstLaneValue(Src.getOperand(0)) &&
          isFirstLaneValue(Src.getOperand(1))) {
        // NAND/NOR complement the complete binary result. A partial mask
        // is not this operation; both original inputs must be uniform.
        unsigned Opcode = Src.getOpcode() == ISD::AND ? LGGPU::S_NAND_B32
                                                      : LGGPU::S_NOR_B32;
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
          ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_XNOR_B32, DL,
                                                MVT::i32, ScalarOps));
          return true;
        }
        // `~(a xor b)` is one XNOR word.  Match the complete complement so
        // the plain two-source XOR and unrelated NOT remain unchanged.
        SDValue Ops[] = {
            CurDAG->getRegister(LGGPU::P0, MVT::i32),
            Src.getOperand(0), Src.getOperand(1),
            CurDAG->getTargetConstant(0, DL, MVT::i32),
            CurDAG->getTargetConstant(0, DL, MVT::i32)};
        ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_XNOR_B32, DL,
                                              MVT::i32, Ops));
        return true;
      }
      SDValue Ops[] = {
          CurDAG->getRegister(LGGPU::P0, MVT::i32), Src,
          CurDAG->getTargetConstant(0, DL, MVT::i32),
          CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_NOT_B32, DL,
                                            MVT::i32, Ops));
      return true;
    }
  }
  return false;
}

// `x - floor(x)` is the fractional part, one FRACT row.  nnan+nsz waives the cases
// where the short ISA row has no established NaN or zero-sign behaviour.
//
// Extracted from selectBinaryALU, where it sat after the complement rows; body
// unchanged.
bool LGGPUDAGToDAGISel::selectFractALU(SDNode *N) {
  if (N->getOpcode() != ISD::FSUB || N->getValueType(0) != MVT::f32 ||
      !N->getFlags().hasNoNaNs() ||
      !N->getFlags().hasNoSignedZeros() ||
      N->getOperand(1).getOpcode() != ISD::FFLOOR ||
      N->getOperand(0) != N->getOperand(1).getOperand(0))
    return false;
  // x-floor(x) is the fractional part.  nnan+nsz waives cases where
  // the short ISA row has no established NaN or zero-sign behavior.
  SDLoc DL(N);
  SDValue Ops[] = {
      CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(0),
      CurDAG->getTargetConstant(0, DL, MVT::i32),
      CurDAG->getTargetConstant(0, DL, MVT::i32)};
  ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_FRACT_F32, DL,
                                        MVT::f32, Ops));
  return true;
}

// The three i32 subtraction rows that are not the ordinary binary subtract: the
// unary `0 - x` negate, `literal - register` (the only form whose literal stays on
// the left), and the nuw two-register reverse row, which takes b first and a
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
      SDValue Ops[] = {
          CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(1),
          CurDAG->getTargetConstant(0, DL, MVT::i32),
          CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_INEG_I32, DL,
                                            MVT::i32, Ops));
      return true;
    }
    if (auto *Literal = dyn_cast<ConstantSDNode>(N->getOperand(0))) {
      // The reverse-immediate row computes IK32 - register.  Keep zero on
      // the unary negate path above, and leave register - constant to its
      // existing add-immediate lowering.  This ordering matters because
      // only the first form has the literal on the left in LLVM IR.
      SDLoc DL(N);
      SDValue Ops[] = {
          CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(1),
          CurDAG->getTargetConstant(uint32_t(Literal->getZExtValue()),
                                    DL, MVT::i32)};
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
      SDValue Ops[] = {
          CurDAG->getRegister(LGGPU::P0, MVT::i32),
          N->getOperand(1), N->getOperand(0),
          CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
          CurDAG->getTargetConstant(0, DL, MVT::i32),
          CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_SUBREV_U32, DL,
                                            MVT::i32, Ops));
      return true;
    }
  }
  return false;
}

// The three f32 rows whose immediate is a bit pattern in IK32 rather than a small
// integer: copysign (IK32 supplies magnitude, the register supplies sign -- KCD
// showed the swapped form returns the wrong sign), ldexp (IK32 is the exponent's
// two's-complement integer bits, not a float), and `literal - register` (IK32
// holds the literal unchanged, including negatives, which the rev_imm row handles
// without a sign flip).
//
// Extracted from selectBinaryALU, where they sat between the min/max rows and the
// integer shift rows; bodies unchanged.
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
        SDValue Ops[] = {
            CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(1),
            CurDAG->getTargetConstant(uint32_t(Bits.getZExtValue()), DL,
                                      MVT::i32)};
        ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_COPYSIGN_IMM_F32,
                                              DL, MVT::f32, Ops));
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
      SDValue Ops[] = {
          CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(0),
          CurDAG->getTargetConstant(uint32_t(Exponent->getZExtValue()),
                                    DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_LDEXP_IMM_F32, DL,
                                            MVT::f32, Ops));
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
    // Evidence: loonggpu-re/journal/lg200/llvm-f32-subrev-20261008.md.
    auto *Literal = dyn_cast<ConstantFPSDNode>(N->getOperand(0));
    if (Literal) {
      APInt Bits = Literal->getValueAPF().bitcastToAPInt();
      if (Bits.getBitWidth() == 32) {
        SDLoc DL(N);
        SDValue Ops[] = {
            CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(1),
            CurDAG->getTargetConstant(uint32_t(Bits.getZExtValue()), DL,
                                      MVT::i32)};
        ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_SUBREV_IMM_F32,
                                              DL, MVT::f32, Ops));
        return true;
      }
    }
  }
  return false;
}

// Packed four-byte dot product: `add(mul(sext/zext pairs))` over the four i8 lanes
// of each word, which is one DP4A row.  KCD proves GA11 is an encoded third
// source, and unlike MAC, DP4A does not read its destination, so no tied SSA
// operand is needed.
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
      unsigned Row = ASigned
          ? (BSigned ? LGGPU::V_DP4A_I8_I8_I32 : LGGPU::V_DP4A_I8_U8_I32)
          : (BSigned ? LGGPU::V_DP4A_U8_I8_I32 : LGGPU::V_DP4A_U8_U8_I32);
      // KCD proves GA11 is an encoded third source. Unlike MAC, DP4A
      // does not read its destination and needs no tied SSA operand.
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), A, B, Acc,
                      CurDAG->getTargetConstant(0, DL, MVT::i32),
                      CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(Row, DL, MVT::i32, Ops));
      return true;
    }
  }
  return false;
}

// A multiply consumed only by this add is one three-source integer MAD.  The 24-bit
// form absorbs both explicit narrowings; otherwise the low 32 bits of a signed and
// an unsigned product are identical, so the unsigned row is used only when *both*
// IR operations promise no unsigned wrap.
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
        SDValue Ops[] = {
            CurDAG->getRegister(LGGPU::P0, MVT::i32), A24, B24, Addend,
            CurDAG->getTargetConstant(0, DL, MVT::i32),
            CurDAG->getTargetConstant(0, DL, MVT::i32)};
        ReplaceNode(N, CurDAG->getMachineNode(
                           Signed ? LGGPU::V_MAD24_I32 : LGGPU::V_MAD24_U32,
                           DL, MVT::i32, Ops));
        return true;
      }
      unsigned Opcode =
          N->getFlags().hasNoUnsignedWrap() &&
                  Mul.getNode()->getFlags().hasNoUnsignedWrap()
              ? LGGPU::V_MAD_U32 : LGGPU::V_MAD_I32;
      SDLoc DL(N);
      SDValue Ops[] = {
          CurDAG->getRegister(LGGPU::P0, MVT::i32),
          Mul.getOperand(0), Mul.getOperand(1), Addend,
          CurDAG->getTargetConstant(0, DL, MVT::i32),
          CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(Opcode, DL, MVT::i32, Ops));
      return true;
    }
  }
  return false;
}

// Replace one byte of a word while keeping the other three: `shl <v>, 8 | (keep &
// 0xffff00ff)`.  PACK8 takes value, byte index, original word, and saturates, so
// the value has to be clamped first; three spellings reach here (unsigned,
// signed -- which needs its low byte masked so a negative does not overwrite the
// later bytes -- and the float clamp that lowers to FMINNUM/FMAXNUM or the strict
// FMINIMUM/FMAXIMUM form).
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
      if (Byte.getOpcode() != ISD::SHL ||
          !Byte.getNode()->hasOneUse() || Keep.getOpcode() != ISD::AND ||
          !Keep.getNode()->hasOneUse())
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
          // precedes a saturating float->u8 conversion reaches the selector as the
          // strict form (the custom lowering rewrites minnum under nnan+nsz), so
          // accepting only FMINNUM left V_PACK_U8_F32 unreachable -- the last dead
          // selection found by the corpus audit (journal section 302).
          const bool Min = Opcode == ISD::FMINNUM;
          const bool Max = Opcode == ISD::FMAXNUM;
          const bool OpcodeOk =
              Min ? (V.getOpcode() == ISD::FMINNUM ||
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
          if (Value.getOpcode() != ISD::AND ||
              !Value.getNode()->hasOneUse())
            continue;
          auto *LowMask = dyn_cast<ConstantSDNode>(Value.getOperand(1));
          if (!LowMask || LowMask->getZExtValue() != 0xffu)
            continue;
          Value = Value.getOperand(0);
        }
        SDValue Source = Float ? FloatSource
                               : saturatedInteger(Value, Signed, 8);
        if (!Source)
          continue;
        SDLoc DL(N);
        // This index is created during selection, so emit its VGPR move
        // here rather than relying on another DAG selection visit.
        SDValue IndexOps[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                              CurDAG->getTargetConstant(1, DL, MVT::i32)};
        SDValue Index(CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32,
                                             DL, MVT::i32, IndexOps), 0);
        SDValue Ops[] = {
            CurDAG->getRegister(LGGPU::P0, MVT::i32), Source,
            Index, Keep.getOperand(0),
            CurDAG->getTargetConstant(0, DL, MVT::i32),
            CurDAG->getTargetConstant(0, DL, MVT::i32)};
        ReplaceNode(N, CurDAG->getMachineNode(
                           Float ? LGGPU::V_PACK_U8_F32
                                 : Signed ? LGGPU::V_PACK_I8_I32
                                          : LGGPU::V_PACK_U8_U32,
                           DL, MVT::i32, Ops));
        return true;
      }
    }
  }
  return false;
}

// The two BFE narrowing shapes: `(x >> offset) & mask` with a contiguous low-bit
// mask (unsigned extraction) and `ashr(shl(ashr(x, offset), K), K)` (sign
// extension of a 32-K field, which survives as a shift chain instead of
// SIGN_EXTEND_INREG).  BFE's sources are value, offset, width -- not a bit mask.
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
    if (Mask && Shift.getOpcode() == ISD::SRL &&
        Shift.getNode()->hasOneUse()) {
      uint32_t Bits = uint32_t(Mask->getZExtValue());
      // Width is encoded modulo 32, so a full-width mask must retain its
      // ordinary shift.  Zero is folded earlier; non-contiguous masks are
      // not extraction and must keep their AND.
      if (Bits && Bits != 0xffffffffu && (Bits & (Bits + 1)) == 0) {
        unsigned Width = 0;
        for (uint32_t Remaining = Bits; Remaining; Remaining >>= 1)
          ++Width;
        selectBFE(N, LGGPU::V_BFE_U32, Shift.getOperand(0),
                  Shift.getOperand(1), Width);
        return true;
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
      if (LeftCount && LeftCount->getZExtValue() == RightCount->getZExtValue() &&
          Shift.getOpcode() == ISD::SRA && Shift.getNode()->hasOneUse()) {
        selectBFE(N, LGGPU::V_BFE_I32, Shift.getOperand(0),
                  Shift.getOperand(1), 32 - RightCount->getZExtValue());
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
// Extracted from selectBinaryALU, where it sat between the narrow/shift rows and
// the AND rows; the body is unchanged.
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
      bool MinusOne = Literal &&
          (Low.getOpcode() == ISD::SUB ? Literal->getZExtValue() == 1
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
            ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_BFM_B32, DL,
                                                  MVT::i32, Ops));
            return true;
          }
          SDValue Ops[] = {
              CurDAG->getRegister(LGGPU::P0, MVT::i32),
              OneShift.getOperand(1), N->getOperand(1),
              CurDAG->getTargetConstant(0, DL, MVT::i32),
              CurDAG->getTargetConstant(0, DL, MVT::i32)};
          ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_BFM_B32, DL,
                                                MVT::i32, Ops));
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
      SDValue Ops[] = {
          CurDAG->getRegister(LGGPU::P0, MVT::i32), A, B,
          CurDAG->getTargetConstant(0, DL, MVT::i32),
          CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(
                         Signed ? LGGPU::V_MUL24_I32 : LGGPU::V_MUL24_U32,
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
      SDValue Ops[] = {
          CurDAG->getRegister(LGGPU::P0, MVT::i32), A, B,
          CurDAG->getTargetConstant(0, DL, MVT::i32),
          CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(
                         Signed ? LGGPU::V_MUL24_HI_I32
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
  // (f64 and other unsupported widths) has no lowering, so fall through to SelectCode and
  // fail with the ordinary "Cannot select" diagnostic rather than build a
  // machine node whose result type does not match the node it replaces
  // (which trips ReplaceAllUsesWith instead of naming the operation).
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
  if (VT == MVT::f64) {
    // FRACT flushes denormal input, so require the function's input FTZ
    // mode as well as nnan+nsz. Ordinary f64 subtraction remains refused.
    if (N->getOpcode() == ISD::FSUB && N->getFlags().hasNoNaNs() &&
        N->getFlags().hasNoSignedZeros() &&
        CurDAG->getDenormalMode(VT).inputsAreZero() &&
        N->getOperand(1).getOpcode() == ISD::FFLOOR &&
        N->getOperand(0) == N->getOperand(1).getOperand(0)) {
      SDLoc DL(N);
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                      N->getOperand(0),
                      CurDAG->getTargetConstant(0, DL, MVT::i32),
                      CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(LGGPU::V_FRACT_F64, DL,
                                            MVT::f64, Ops));
      return true;
    }
    // f64 value sources use even-based pairs; LDEXP keeps an i32 exponent.
    // The min/max rows are used only when IR explicitly waives NaN and signed
    // zero differences: the single instruction's corner-case semantics
    // have not been established by the finite-input KCD tests.
    unsigned Op64 = 0;
    switch (N->getOpcode()) {
    case ISD::FADD: Op64 = LGGPU::V_ADD_F64; break;
    case ISD::FMUL: Op64 = LGGPU::V_MUL_F64; break;
    case ISD::FLDEXP: Op64 = LGGPU::V_LDEXP_F64; break;
    case ISD::FMINNUM: Op64 = LGGPU::V_MIN_F64; break;
    case ISD::FMAXNUM: Op64 = LGGPU::V_MAX_F64; break;
    case ISD::FMINIMUM: Op64 = LGGPU::V_MIN_F64; break;
    case ISD::FMAXIMUM: Op64 = LGGPU::V_MAX_F64; break;
    default: break;
    }
    if (!Op64)
      return false;
    if ((N->getOpcode() == ISD::FMINNUM ||
         N->getOpcode() == ISD::FMAXNUM) &&
        (!N->getFlags().hasNoNaNs() ||
         !N->getFlags().hasNoSignedZeros()))
      return false;
    SDLoc DL64(N);
    SDValue P64 = CurDAG->getRegister(LGGPU::P0, MVT::i32);
    SDValue M64 = CurDAG->getTargetConstant(0, DL64, MVT::i32);
    SDValue C64 = CurDAG->getTargetConstant(0, DL64, MVT::i32);
    SDValue Ops64[] = {P64, N->getOperand(0), N->getOperand(1), M64, C64};
    ReplaceNode(N, CurDAG->getMachineNode(Op64, DL64, MVT::f64, Ops64));
    return true;
  }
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
        SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                        Source,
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
      if (!Constant ||
          (Signed ? !Constant->getAPIntValue().isSignedIntN(24)
                  : !Constant->getAPIntValue().isIntN(24)))
        continue;
      SDValue A = source24(Src, Signed);
      if (!A)
        continue;
      unsigned Opcode = High
          ? (Signed ? LGGPU::V_MUL24_HI_IMM_I32 : LGGPU::V_MUL24_HI_IMM_U32)
          : (Signed ? LGGPU::V_MUL24_IMM_I32 : LGGPU::V_MUL24_IMM_U32);
      SDLoc DL(N);
      SDValue Ops[] = {
          CurDAG->getRegister(LGGPU::P0, MVT::i32), A,
          CurDAG->getTargetConstant(uint32_t(Constant->getZExtValue()),
                                    DL, MVT::i32)};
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

FunctionPass *llvm::createLGGPUISelDag(LGGPUTargetMachine &TM) {
  return new LGGPUDAGToDAGISelLegacy(TM);
}
