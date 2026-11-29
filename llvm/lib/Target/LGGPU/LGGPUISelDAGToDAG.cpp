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
#include "LGGPUISelDAGToDAG.h"
#include "LGGPUISelDAGCommon.h"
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

// The instruction and register enums come from LGGPUISelDAGCommon.h, which is the
// one place that defines them for every selector unit.

using namespace llvm;

#define DEBUG_TYPE "lggpu-isel"
#define PASS_NAME "LGGPU DAG->DAG Pattern Instruction Selection"

// The three knobs below are shared with the convert unit, so they are inline
// definitions in LGGPUISelDAGCommon.h: one instance per program, as with any
// command-line option.

char LGGPUDAGToDAGISelLegacy::ID = 0;

// Shared with the branch unit, which inserts the same CHECK before a branch that
// this unit's dispatch inserts elsewhere; declared in LGGPUISelDAGCommon.h.  The
// option itself stays internal to this unit.
unsigned completionMask() {
  const unsigned Mask = CompletionMask & 0xf;
  return Mask ? Mask : 15;
}






// Map an integer comparison condition to the v_cmp row that computes the same
// per-lane mask.  The family is uniform (PJ2, RD8, GJ11, GK11, M.mod2,
// M.clmp1), so one table covers signed and unsigned forms.
unsigned cmpOpcodeForCC(ISD::CondCode CC) {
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




// The 64-bit rows.  Like the 32-bit family they take the predicate literally;
// the operands are even-based vector *pairs* (the field names the base and the
// hardware reads the neighbouring register as the high half), which is the same
// contract as the flat address pair.
unsigned cmpOpcodeForI64CC(ISD::CondCode CC) {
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
// loonggpu-re/journal/lg200/).  The struct itself is shared with the branch unit,
// so it lives in LGGPUISelDAGCommon.h.
FcmpRows fcmpRowsForCC(ISD::CondCode CC) {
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
unsigned fcmpOpcodeForCC(ISD::CondCode CC) {
  return fcmpRowsForCC(CC).F32;
}


unsigned fcmpImmOpcodeForCC(ISD::CondCode CC) {
  return fcmpRowsForCC(CC).F32Imm;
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






// The zero-accumulator 8816 MMA forms: A and B are the same constant
// repeated-word quads, and ZERO is the explicitly requested accumulator, not
// an untracked old destination.  The result quad keeps all four words live even
// when one channel is consumed, and the chain orders the MMA with the
// execution-mask transitions.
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


// The f32 immediate rows the vendor actually emits: v_add_imm_f32 (3,951
// corpus words) and v_mul_imm_f32 (4,917).  The literal is the f32 bit
// pattern, so the constant no longer needs a VGPR of its own.  DAGCombine
// already puts the constant on the right and rewrites a subtraction into
// `fadd x, -C` with the sign inside the literal; explicit nnan nsz can recover
// the direct subtraction row from a negative addend.
