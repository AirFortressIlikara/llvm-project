//===-- LGGPUISelLowering.cpp - LGGPU DAG Lowering -----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file tells the generic legalizer which value types and operations the
// target selector can handle, and maps arguments/returns to registers. Legal
// means "leave this operation for our selector", not "all uses of this type
// are implemented". LGGPUUnmodelledCheck diagnoses unsupported IR contracts
// before legalization; LGGPUISelDAGToDAG performs the actual instruction
// choice.
//
// Read the register classes first, the operation actions second, and argument
// and return lowering last. Adding a type requires all three to agree; changing
// an action to Legal without a matching selector only postpones the failure.
//
//===----------------------------------------------------------------------===//

#include "LGGPUISelLowering.h"
#include "LGGPUSelectionDAGInfo.h" // for LGGPUISD::RET_GLUE
#include "LGGPUSubtarget.h"
#include "llvm/CodeGen/CallingConvLower.h"
#include "llvm/CodeGen/DAGCombine.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/TargetLoweringObjectFileImpl.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

#define GET_REGINFO_ENUM
#include "LGGPUGenRegisterInfo.inc"

// Auto-generated calling convention tables (needs CallingConvLower.h above).
namespace llvm {
#include "LGGPUGenCallingConv.inc"
} // namespace llvm

using namespace llvm;

LGGPUTargetLowering::LGGPUTargetLowering(const TargetMachine &TM,
                                         const LGGPUSubtarget &STI)
    : TargetLowering(TM, STI), Subtarget(STI) {

  // ---- register classes ---------------------------------------------------
  addRegisterClass(MVT::i32, &LGGPU::VGPRRegClass);
  addRegisterClass(MVT::f32, &LGGPU::VGPRRegClass);

  // The target owns its scheduling preference, the way AMDGPU's SIISelLowering
  // does (SIISelLowering.cpp:1058, where the choice is Sched::RegPressure).
  // This target's choice is **source order**, and it is a measured one:
  //
  //   source order      gemm32 2584 instructions / 215 VGPR / 4 shared-memory
  //   q4u 72 / 127 / 3 Sched::RegPressure gemm32 2600 / 213 / 36 (spills) q4u
  //   78 / 127 / 7 (spills)
  //
  // The reason is that a load here is used by the very next MMA, so any
  // reordering trades a longer live range for a shorter critical path on a
  // kernel that is already at the register ceiling -- the same conclusion the
  // machine scheduler's check reaches from the other side
  // (LGGPUSchedStrategy.cpp).  The preference lives here rather than in the
  // driver script, which had been passing -pre-RA-sched=source for every kernel
  // since 2026-11-02.
  setSchedulingPreference(Sched::Source);

  // Scalar operations use SGPR (but we legalize through VGPR for simplicity
  // in phase 2; scalar promotion can come later).
  // A lane mask lives in a predicate register, so i1 must be PRED-class: an i1
  // that crosses a block boundary is carried in a register, and while this was
  // VGPR-class the boundary copy had to move a vector register into a
  // predicate, which no instruction in this ISA does.
  addRegisterClass(MVT::i1, &LGGPU::PREDRegClass);
  // 64-bit values live in a VGPR pair (see VReg64 in the generated
  // register file).  Pointers use this pair too; the numeric meaning of the
  // scalar descriptor pair in flat memory operations remains unresolved.
  addRegisterClass(MVT::i64, &LGGPU::VGPR64RegClass);
  // Internal four-word cmpswap tuple; needed by the DAG scheduler as well
  // as allocation. This does not admit vector IR through the strict checker.
  addRegisterClass(MVT::v3i32, &LGGPU::VGPR96RegClass);
  addRegisterClass(MVT::v4i32, &LGGPU::VGPR128RegClass);
  // Internal raw scalar-load results. All 8/16 words stay live as one value;
  // fixtures extract constant words and return only a checked four-word window.
  addRegisterClass(MVT::v8i32, &LGGPU::SGPR256RegClass);
  addRegisterClass(MVT::v16i32, &LGGPU::SGPR512RegClass);
  setOperationAction(ISD::INTRINSIC_W_CHAIN, MVT::v8i32, Legal);
  setOperationAction(ISD::INTRINSIC_W_CHAIN, MVT::v16i32, Legal);
  // f64 lives in the same even-based pair.  Registering the type is what lets
  // the 64-bit float rows be selected at all; the ones the catalogue does not
  // have (there is no `v_sub_f64` at all) still fail by name in the selector,
  // and the IR pass names them first.
  addRegisterClass(MVT::f64, &LGGPU::VGPR64RegClass);
  // f16 lives in the *low 16 bits* of a 32-bit VGPR: every half row in the
  // catalogue reads a single register, and the public oracle's half compares
  // mask the operand to its low half and ignore the rest (its `cmp_f16_bits`
  // documents that, and this round measures it).  Registering the type is what
  // lets those rows be selected at all; the operations the catalogue has no row
  // for are named by the IR pass before the legalizer can soften them.
  addRegisterClass(MVT::f16, &LGGPU::VGPRRegClass);
  // Explicit RTZ narrowing uses the half packer, not the ordinary RTNE
  // conversion row. The IR check restricts the accepted intrinsic modes.
  setOperationAction(ISD::FPTRUNC_ROUND, MVT::f16, Legal);
  // Explicit LGGPU operations are selected from their intrinsic IDs.
  setOperationAction(ISD::INTRINSIC_W_CHAIN, MVT::i32, Legal);
  setOperationAction(ISD::INTRINSIC_W_CHAIN, MVT::i64, Legal);
  setOperationAction(ISD::INTRINSIC_VOID, MVT::Other, Legal);
  setOperationAction(ISD::INTRINSIC_WO_CHAIN, MVT::i32, Legal);
  setOperationAction(ISD::INTRINSIC_WO_CHAIN, MVT::f32, Legal);
  // i16 lives in the low 16 bits of a 32-bit VGPR for the same reason, and the
  // public oracle's 16-bit integer compares say how it is read: the signed rows
  // sign-extend the low half, the unsigned rows mask to it (`sext16` /
  // `a & 0xffff` in `oracle_cmp_*_i16/u16`), and the rest of the register is
  // ignored.  Registering the type is what lets those rows be selected; the
  // operations the catalogue has no row for are named by the IR pass first.
  addRegisterClass(MVT::i16, &LGGPU::VGPRRegClass);
  // The register class alone makes i16 arithmetic "legal", but the catalogue
  // has no 16-bit ALU row: an i16 add would reach the selector and die with
  // "Cannot select: i16 = add". Promote the arithmetic instead, so the DAG
  // legalizer widens it to i32 and truncates back; narrowing is a storage
  // operation here (clpeak's char kernel, 2026-11-01). Compares keep their
  // dedicated rows and are deliberately not in this list.
  for (unsigned Op : {ISD::ADD, ISD::SUB, ISD::MUL, ISD::AND, ISD::OR, ISD::XOR,
                      ISD::SHL, ISD::SRL, ISD::SRA, ISD::SELECT})
    setOperationAction(Op, MVT::i16, Promote);
  // Registering the class is not enough: without these the legalizer expands
  // f64 arithmetic into a libcall (`no libcall available for fadd`).  Only the
  // operations below have explicit selectors; the rest keep their defaults
  // and are refused by name in the IR pass before reaching a libcall.
  setOperationAction(ISD::FADD, MVT::f64, Legal);
  setOperationAction(ISD::FMUL, MVT::f64, Legal);
  setOperationAction(ISD::FMA, MVT::f64, Legal);
  setOperationAction(ISD::FMINNUM, MVT::f64, Legal);
  setOperationAction(ISD::FMAXNUM, MVT::f64, Legal);
  setOperationAction(ISD::FCEIL, MVT::f64, Legal);
  setOperationAction(ISD::FFLOOR, MVT::f64, Legal);
  setOperationAction(ISD::FTRUNC, MVT::f64, Legal);
  setOperationAction(ISD::FROUNDEVEN, MVT::f64, Legal);
  setOperationAction(ISD::FSQRT, MVT::f64, Legal);
  setOperationAction(ISD::FDIV, MVT::f64, Legal);
  setOperationAction(ISD::FP_EXTEND, MVT::f64, Legal);
  setOperationAction(ISD::FP_ROUND, MVT::f32, Legal);
  // A signed 64-bit to f32 conversion is rebuilt after operation legalization,
  // so the Custom action never sees it; fold it in a DAG combine instead.
  setTargetDAGCombine(ISD::SINT_TO_FP);
  // A dynamic element index into a four-lane vector becomes a comparison chain.
  setTargetDAGCombine(ISD::EXTRACT_VECTOR_ELT);
  setTargetDAGCombine(ISD::INSERT_VECTOR_ELT);
  setTargetDAGCombine(ISD::OR);
  // bfloat16 is storage plus two conversions: the ISA has no bf16 ALU row, and
  // LLVM already promotes bf16 arithmetic to f32, so only the two conversion
  // nodes needed a lowering. The action table is keyed by the node's RESULT
  // type: BF16_TO_FP produces f32 and FP_TO_BF16 produces i16 (getting these
  // backwards leaves the node with no action at all and selection aborts with
  // "Cannot select: bf16_to_fp").
  setOperationAction(ISD::BF16_TO_FP, MVT::f32, Custom);
  setOperationAction(ISD::FP_TO_BF16, MVT::i16, Custom);
  // Type legalization promotes the narrow result, so the action has to be
  // present for the promoted type too or the node survives to selection.
  setOperationAction(ISD::FP_TO_BF16, MVT::f32, Custom);
  setOperationAction(ISD::FP_TO_BF16, MVT::i32, Custom);
  setOperationAction(ISD::SINT_TO_FP, MVT::f64, Legal);
  setOperationAction(ISD::UINT_TO_FP, MVT::f64, Legal);
  setOperationAction(ISD::FP_TO_SINT, MVT::f64, Legal);
  setOperationAction(ISD::FP_TO_UINT, MVT::f64, Legal);

  // ---- type legalization --------------------------------------------------
  // 64-bit add/sub are legal here: the value type i64 is legal (VGPR pair), so
  // there is nothing for the type legalizer to split, and the "Expand" action
  // this used to carry could not expand either -- it aborted in
  // LegalizeDAG (isOperationLegalOrCustom(ADD, i64) fails, so the SUB->ADD+XOR
  // fallback is unavailable).  They are selected explicitly in
  // LGGPUISelDAGToDAG.cpp as the vendor's carry chain.
  setOperationAction(ISD::ADD, MVT::i64, Legal);
  setOperationAction(ISD::SUB, MVT::i64, Legal);
  // Bitwise operations act independently on the low and high halves.  The
  // selector maps each half to the corresponding 32-bit vector instruction.
  setOperationAction(ISD::AND, MVT::i64, Legal);
  setOperationAction(ISD::OR, MVT::i64, Legal);
  setOperationAction(ISD::XOR, MVT::i64, Legal);
  setOperationAction(ISD::SHL, MVT::i64, Legal);
  setOperationAction(ISD::SRL, MVT::i64, Legal);
  setOperationAction(ISD::SRA, MVT::i64, Legal);
  // The selector expands the low 64 bits into four measured i32 products.
  // Keep MUL intact: the default expansion assumes a native i64 LOHI row.
  setOperationAction(ISD::MUL, MVT::i64, Legal);
  // Preserve x-floor(x) for FRACT selection. The IR guard still refuses
  // ordinary f64 subtraction: there is no v_sub_f64 row.
  setOperationAction(ISD::FSUB, MVT::f64, Legal);

  // i32 ALU: legal (maps to v_add_i32, v_sub_i32, v_mul_i32 etc.)
  setOperationAction(ISD::ADD, MVT::i32, Legal);
  setOperationAction(ISD::SUB, MVT::i32, Legal);
  setOperationAction(ISD::MUL, MVT::i32, Legal);
  setOperationAction(ISD::AND, MVT::i32, Legal);
  setOperationAction(ISD::OR, MVT::i32, Legal);
  setOperationAction(ISD::XOR, MVT::i32, Legal);
  setOperationAction(ISD::SHL, MVT::i32, Legal);
  setOperationAction(ISD::SRL, MVT::i32, Legal);
  setOperationAction(ISD::SRA, MVT::i32, Legal);
  // `llvm.fshr.i32(x, x, count)` is a rotate-right.  Preserve that DAG node
  // until selection so the one-word v_rotr_b32 row is used.
  setOperationAction(ISD::ROTR, MVT::i32, Legal);
  // LLVM recognizes the high half of a product of two extended i32 values
  // as MULHU/MULHS.  Keep both operations for their signed/unsigned rows.
  setOperationAction(ISD::MULHU, MVT::i32, Legal);
  setOperationAction(ISD::MULHS, MVT::i32, Legal);
  // The high half of an unsigned 64x64 product has no row of its own: only the
  // 32-bit multiply-high rows exist. LLVM's own expansion would ask for
  // UMUL_LOHI i64 and come straight back to MULHU, so the sequence is built
  // here from 32x32 products carried in 64-bit lanes.
  setOperationAction(ISD::MULHU, MVT::i64, Custom);
  // The signed high half is built from the unsigned one plus two correction
  // terms; a 64-bit signed constant division lowers to exactly this node.
  setOperationAction(ISD::MULHS, MVT::i64, Custom);
  // `sext (trunc i32 x to i8/i16) to i32` reaches selection as a single
  // SIGN_EXTEND_INREG node with an i32 source; the narrow type names the row.
  setOperationAction(ISD::SIGN_EXTEND_INREG, MVT::i32, Legal);
  // Each signed and unsigned min/max has a direct vector instruction.  Keep
  // these as DAG operations so the selector preserves the comparison type.
  setOperationAction(ISD::SMIN, MVT::i32, Legal);
  setOperationAction(ISD::SMAX, MVT::i32, Legal);
  setOperationAction(ISD::UMIN, MVT::i32, Legal);
  setOperationAction(ISD::UMAX, MVT::i32, Legal);
  // Canonical absolute differences retain their two original sources. LLVM
  // supplies signed/unsigned magnitude semantics, including INT_MIN/MAX.
  setOperationAction(ISD::ABDS, MVT::i32, Legal);
  setOperationAction(ISD::ABDU, MVT::i32, Legal);
  // These bit operations have direct unary vector instructions.  LLVM's
  // zero-undef count form is selected intentionally: zero input is poison in
  // that IR shape, so we do not claim a hardware result for it here.
  setOperationAction(ISD::BITREVERSE, MVT::i32, Legal);
  setOperationAction(ISD::CTLZ_ZERO_UNDEF, MVT::i32, Legal);
  setOperationAction(ISD::CTTZ_ZERO_UNDEF, MVT::i32, Legal);
  setOperationAction(ISD::CTPOP, MVT::i32, Legal);
  setOperationAction(ISD::ABS, MVT::i32, Legal);

  // f32 ALU: legal
  setOperationAction(ISD::FADD, MVT::f32, Legal);
  setOperationAction(ISD::FSUB, MVT::f32, Legal);
  setOperationAction(ISD::FMUL, MVT::f32, Legal);
  setOperationAction(ISD::FMINNUM, MVT::f32, Legal);
  setOperationAction(ISD::FMAXNUM, MVT::f32, Legal);
  // ... but minnum/maxnum SUPPRESS a NaN and the rows propagate it, so they are
  // lowered by hand on top of the row.
  setOperationAction(ISD::FMINNUM, MVT::f32, Custom);
  setOperationAction(ISD::FMAXNUM, MVT::f32, Custom);
  // `v_min_f32`/`v_max_f32` PROPAGATE a NaN candidate and resolve
  // equal-magnitude zeros towards the negative zero, which is IEEE
  // `minimum`/`maximum` -- not `minnum`/`maxnum`, which suppress the NaN.  So
  // the exact rows belong to FMINIMUM/FMAXIMUM.  `llvm.minimum` used to expand
  // into an is_fpclass/select_cc sequence that this backend cannot select at
  // all.
  setOperationAction(ISD::FMINIMUM, MVT::f32, Legal);
  setOperationAction(ISD::FMAXIMUM, MVT::f32, Legal);
  setOperationAction(ISD::FMINIMUM, MVT::f64, Legal);
  setOperationAction(ISD::FMAXIMUM, MVT::f64, Legal);
  setOperationAction(ISD::FCOPYSIGN, MVT::f32, Legal);
  setOperationAction(ISD::FMA, MVT::f32, Legal);
  setOperationAction(ISD::FEXP2, MVT::f32, Legal);
  setOperationAction(ISD::FLOG2, MVT::f32, Legal);
  setOperationAction(ISD::FLDEXP, MVT::f32, Legal);
  // The f64 significand is a pair; the exponent remains an i32 scalar.
  setOperationAction(ISD::FLDEXP, MVT::f64, Legal);
  setOperationAction(ISD::FABS, MVT::f32, Legal);
  // Rounding and square root also use the same one-source vector encoding.
  // Keep each IR operation visible until instruction selection so it picks
  // the corresponding ISA row rather than a generic expansion sequence.
  setOperationAction(ISD::FCEIL, MVT::f32, Legal);
  setOperationAction(ISD::FFLOOR, MVT::f32, Legal);
  setOperationAction(ISD::FTRUNC, MVT::f32, Legal);
  // llvm.roundeven.f32 has the row's nearest-integral, ties-to-even rule.
  setOperationAction(ISD::FROUNDEVEN, MVT::f32, Legal);
  setOperationAction(ISD::FSQRT, MVT::f32, Legal);

  // Division / remainder: expand (no hardware div in phase 2 scope).
  setOperationAction(ISD::SDIV, MVT::i32, Expand);
  setOperationAction(ISD::UDIV, MVT::i32, Expand);
  setOperationAction(ISD::SREM, MVT::i32, Expand);
  setOperationAction(ISD::UREM, MVT::i32, Expand);
  // DAGCombine fuses a neighbouring div and rem of the same operands into one
  // SDIVREM/UDIVREM node.  Without an expansion action that fused node reached
  // selection unchanged and aborted ("Cannot select: t12: i32,i32 = sdivrem"),
  // which is what a 16-bit divide-plus-remainder widened into.  Expand splits
  // it back into the division and remainder this target does model.
  setOperationAction(ISD::SDIVREM, MVT::i32, Expand);
  setOperationAction(ISD::UDIVREM, MVT::i32, Expand);
  // Only explicitly permitted reciprocal forms are selected below.  All
  // other f32 divisions fail loudly in instruction selection.
  setOperationAction(ISD::FDIV, MVT::f32, Legal);
  setOperationAction(ISD::FREM, MVT::f32, Expand);

  // Comparisons: expand to select-based patterns for now.
  setOperationAction(ISD::SETCC, MVT::i32, Expand);
  setOperationAction(ISD::SETCC, MVT::f32, Expand);
  // Static local variables are addressed by a launcher-owned constant address.
  setOperationAction(ISD::GlobalAddress, MVT::i64, Custom);
  // Booleans are 0/1 values in 32-bit registers, which is what the mask
  // construction in LGGPUISelDAGToDAG.cpp
  // (`booleanMask`) already assumes.  Saying so here is not enough on its own
  // -- that needs the missing `trunc i64 -> i1` case -- but a target that
  // leaves this Undefined is asserting something its own selector contradicts.
  setBooleanContents(ZeroOrOneBooleanContent);
  setBooleanVectorContents(ZeroOrOneBooleanContent);
  setOperationAction(ISD::SELECT, MVT::i32, Expand);
  setOperationAction(ISD::SELECT, MVT::i64, Expand);
  setOperationAction(ISD::SELECT, MVT::f32, Expand);

  // `llvm.is.fpclass.f32` keeps its own node instead of being expanded into
  // integer bit tests in the DAG builder (that expansion needs a bitcast this
  // backend does not select).  The selector lowers it to `v_cmpclass_f32`.
  setOperationAction(ISD::IS_FPCLASS, MVT::f32, Legal);
  setOperationAction(ISD::IS_FPCLASS, MVT::f16, Legal);
  setOperationAction(ISD::IS_FPCLASS, MVT::f64, Legal);
  setOperationAction(ISD::ATOMIC_CMP_SWAP, MVT::i32, Legal);
  setOperationAction(ISD::ATOMIC_CMP_SWAP_WITH_SUCCESS, MVT::i32, Expand);
  setOperationAction(ISD::ATOMIC_LOAD_ADD, MVT::i32, Legal);
  setOperationAction(ISD::ATOMIC_LOAD_ADD, MVT::i64, Legal);
  setOperationAction(ISD::ATOMIC_LOAD_SUB, MVT::i32, Legal);
  setOperationAction(ISD::ATOMIC_LOAD_SUB, MVT::i64, Legal);
  setOperationAction(ISD::ATOMIC_LOAD_UINC_WRAP, MVT::i32, Legal);
  setOperationAction(ISD::ATOMIC_LOAD_UINC_WRAP, MVT::i64, Legal);
  setOperationAction(ISD::ATOMIC_LOAD_UDEC_WRAP, MVT::i32, Legal);
  setOperationAction(ISD::ATOMIC_LOAD_UDEC_WRAP, MVT::i64, Legal);
  setOperationAction(ISD::ATOMIC_LOAD_XOR, MVT::i32, Legal);
  setOperationAction(ISD::ATOMIC_LOAD_XOR, MVT::i64, Legal);
  setOperationAction(ISD::ATOMIC_LOAD_AND, MVT::i32, Legal);
  setOperationAction(ISD::ATOMIC_LOAD_AND, MVT::i64, Legal);
  setOperationAction(ISD::ATOMIC_LOAD_OR, MVT::i32, Legal);
  setOperationAction(ISD::ATOMIC_LOAD_OR, MVT::i64, Legal);
  setOperationAction(ISD::ATOMIC_SWAP, MVT::i32, Legal);
  setOperationAction(ISD::ATOMIC_SWAP, MVT::i64, Legal);
  setOperationAction(ISD::ATOMIC_CMP_SWAP, MVT::i64, Legal);
  setOperationAction(ISD::ATOMIC_LOAD_MIN, MVT::i32, Legal);
  setOperationAction(ISD::ATOMIC_LOAD_MIN, MVT::i64, Legal);
  setOperationAction(ISD::ATOMIC_LOAD_MAX, MVT::i32, Legal);
  setOperationAction(ISD::ATOMIC_LOAD_MAX, MVT::i64, Legal);
  setOperationAction(ISD::ATOMIC_LOAD_UMIN, MVT::i32, Legal);
  setOperationAction(ISD::ATOMIC_LOAD_UMIN, MVT::i64, Legal);
  setOperationAction(ISD::ATOMIC_LOAD_UMAX, MVT::i32, Legal);
  setOperationAction(ISD::ATOMIC_LOAD_UMAX, MVT::i64, Legal);
  // `llvm.frexp` builds an `ISD::FFREXP` node with two results (the mantissa
  // and the unbiased exponent).  Keeping it Legal stops the legalizer from
  // expanding it into a libcall this backend has no name for; the selector
  // emits the two single-word rows.
  setOperationAction(ISD::FFREXP, MVT::f32, Legal);
  setOperationAction(ISD::FFREXP, MVT::f64, Legal);
  // `llvm.fshr.i32` keeps its own node and is lowered to `v_bitalign_b32`,
  // whose semantics are exactly `((hi << 32) | lo) >> (n & 31)`.  `FSHL` is
  // deliberately left to the generic expansion: expressing it through the same
  // row needs `32 - s`, and building that subtraction during ISel would need an
  // arithmetic node the selector has already walked past (or two extra words
  // to materialise the constant).
  setOperationAction(ISD::FSHR, MVT::i32, Legal);

  // Extensions: expand.
  setOperationAction(ISD::SIGN_EXTEND, MVT::i32, Expand);
  setOperationAction(ISD::ZERO_EXTEND, MVT::i32, Expand);
  setOperationAction(ISD::ANY_EXTEND, MVT::i32, Expand);
  setOperationAction(ISD::TRUNCATE, MVT::i32, Expand);

  // These i32/f32 conversions have direct vector rows.  Source width is
  // checked in the selector; wider forms must not use a 32-bit instruction.
  setOperationAction(ISD::SINT_TO_FP, MVT::f32, Legal);
  // A 64-bit signed source needs its sign handled before the selector, which
  // only knows the unsigned wide conversion (see LowerOperation).
  setOperationAction(ISD::SINT_TO_FP, MVT::f32, Custom);
  setOperationAction(ISD::UINT_TO_FP, MVT::f32, Legal);
  setOperationAction(ISD::FP_TO_SINT, MVT::i32, Legal);
  setOperationAction(ISD::FP_TO_UINT, MVT::i32, Legal);

  // Memory: flat loads/stores are legal.
  setOperationAction(ISD::LOAD, MVT::v3i32, Legal);
  setOperationAction(ISD::STORE, MVT::v3i32, Legal);
  setOperationAction(ISD::LOAD, MVT::v4i32, Legal);
  setOperationAction(ISD::STORE, MVT::v4i32, Legal);
  // Four f32 lanes are the same 128-bit row as four i32 lanes: one
  // load_v_flat_b128 instead of four b32 loads plus their address adds.  The
  // type has to be legal for the *load* to survive: while it was unknown, the
  // legalizer split `load <4 x float>` into two v2f32 halves and then into
  // `build_pair` of two 32-bit extracts, which no row selects ("Cannot select:
  // build_pair").  Every per-lane arithmetic row is still scalar, so the
  // legalizer splits vector arithmetic into scalar operations and only the
  // memory access and the constant-index extraction stay wide.
  addRegisterClass(MVT::v2i32, &LGGPU::VGPR64RegClass);
  addRegisterClass(MVT::v2f32, &LGGPU::VGPR64RegClass);
  addRegisterClass(MVT::v4f32, &LGGPU::VGPR128RegClass);
  setOperationAction(ISD::LOAD, MVT::v2i32, Legal);
  setOperationAction(ISD::STORE, MVT::v2i32, Legal);
  setOperationAction(ISD::LOAD, MVT::v2f32, Legal);
  setOperationAction(ISD::STORE, MVT::v2f32, Legal);
  setOperationAction(ISD::LOAD, MVT::v4f32, Legal);
  setOperationAction(ISD::STORE, MVT::v4f32, Legal);
  setOperationAction(ISD::BITCAST, MVT::v2i32, Legal);
  setOperationAction(ISD::BITCAST, MVT::v2f32, Legal);
  setOperationAction(ISD::BITCAST, MVT::v4f32, Legal);
  setOperationAction(ISD::BITCAST, MVT::v4i32, Legal);
  // A four-word assembly stays a BUILD_VECTOR so the selector can put it in a
  // VGPR128 and the store can be one 128-bit row.  Left at the default the
  // legaliser expands the construction, and expanding it is what turns `store
  // <4 x float>` into four word stores for any kernel that computes its output.
  setOperationAction(ISD::BUILD_VECTOR, MVT::v2i32, Legal);
  setOperationAction(ISD::BUILD_VECTOR, MVT::v2f32, Legal);
  setOperationAction(ISD::BUILD_VECTOR, MVT::v4i32, Legal);
  setOperationAction(ISD::BUILD_VECTOR, MVT::v4f32, Legal);
  // A legal v2i64 was tried and reverted.  It does let the merge's two-long
  // store survive to instruction selection as one STORE_V_FLAT_B128 with no
  // packing arithmetic (five b128 rows, zero shifts), but the kernel then
  // measures 4928-5017 us against 1042-1081 us for the b64 form -- 4.7x slower
  // -- so on this backend and this machine the 128-bit store row is not a win,
  // and making a type legal for it changes codegen everywhere for no return.

  // The comment above says the legalizer splits vector arithmetic into scalar
  // operations -- but saying so does not make it happen: every operation on a
  // type with a register class defaults to Legal, so `mul v4i32` reached
  // instruction selection unchanged and aborted with "Cannot select: t86: v4i32
  // = mul nsw" as soon as anything upstream formed a vector.  Marking the
  // arithmetic Expand is what actually does the splitting, and it leaves the
  // wide loads and stores, which are declared Legal above, untouched.  Without
  // this, wide memory is unusable: any pass that vectorises the surrounding
  // arithmetic kills the compilation.
  for (MVT VT : {MVT::v2i32, MVT::v2f32, MVT::v3i32, MVT::v4i32, MVT::v4f32}) {
    for (unsigned Op :
         {ISD::ADD, ISD::SUB, ISD::MUL, ISD::SDIV, ISD::UDIV, ISD::SREM,
          ISD::UREM, ISD::AND, ISD::OR, ISD::XOR, ISD::SHL, ISD::SRL, ISD::SRA,
          ISD::FADD, ISD::FSUB, ISD::FMUL, ISD::FDIV, ISD::FREM}) {
      // Loads, stores and bitcasts are deliberately excluded: those are the
      // rows that exist wide.
      setOperationAction(Op, VT, Expand);
    }
  }

  // A three-element vector is a legal load width here (the b96 row) but there
  // is no BUILD_VECTOR row for it, and the legalizer will not invent one: once
  // anything upstream forms v3i32 the compilation stops at "Cannot select:
  // v3i32 = BUILD_VECTOR".  Expanding the construction keeps the b96 load
  // reachable from IR that asks for it explicitly while letting the legalizer
  // take apart a v3 that some pass formed on its own.
  setOperationAction(ISD::BUILD_VECTOR, MVT::v3i32, Expand);
  setOperationAction(ISD::CONCAT_VECTORS, MVT::v3i32, Expand);
  setOperationAction(ISD::LOAD, MVT::i32, Legal);
  setOperationAction(ISD::LOAD, MVT::f32, Legal);
  setOperationAction(ISD::STORE, MVT::i32, Legal);
  setOperationAction(ISD::STORE, MVT::f32, Legal);

  // No stack operations.
  setOperationAction(ISD::DYNAMIC_STACKALLOC, MVT::i32, Expand);
  setOperationAction(ISD::STACKSAVE, MVT::i32, Expand);
  setOperationAction(ISD::STACKRESTORE, MVT::i32, Expand);

  // BR_CC expands to the comparison paths below. DAGCombine only folds
  // `brcond(setcc)` into BR_CC when this action is legal *for the compared
  // type*, so the f32 row is not a formality: without it an f32 comparison
  // stayed a BR_CC node and reached instruction selection unhandled, instead
  // of taking the same mask idiom as i32.
  setOperationAction(ISD::BR_CC, MVT::i32, Expand);
  setOperationAction(ISD::BR_CC, MVT::f32, Expand);
  // Native scalar address pairs support a uniform 64-bit indirect target.
  setOperationAction(ISD::BRIND, MVT::i64, Legal);
  setOperationAction(ISD::BlockAddress, MVT::i64, Legal);

  // Constants.
  setOperationAction(ISD::ConstantFP, MVT::f32, Legal);
  // Same for the 64-bit form: without it the constant is materialised through a
  // constant pool as an i64 bitcast, which this backend has no relocations for
  // ("Cannot select: i64 = ConstantPool<...>").
  setOperationAction(ISD::ConstantFP, MVT::f64, Legal);
  // A half literal is materialised by the same `v_mov_imm_b32`: its 16-bit
  // pattern lands in the low half of the destination, which is where every
  // half row reads it.
  setOperationAction(ISD::ConstantFP, MVT::f16, Legal);
  setOperationAction(ISD::Constant, MVT::i32, Legal);

  // Calls / returns: not used in GPU kernel model.
  setOperationAction(ISD::CALLSEQ_START, MVT::Other, Expand);
  setOperationAction(ISD::CALLSEQ_END, MVT::Other, Expand);

  computeRegisterProperties(Subtarget.getRegisterInfo());
}

SDValue LGGPUTargetLowering::LowerFormalArguments(
    SDValue Chain, CallingConv::ID CallConv, bool IsVarArg,
    const SmallVectorImpl<ISD::InputArg> &Ins, const SDLoc &DL,
    SelectionDAG &DAG, SmallVectorImpl<SDValue> &InVals) const {
  MachineFunction &MF = DAG.getMachineFunction();
  MachineBasicBlock &EntryMBB = MF.front();

  // P0 is the lane gate the vector ALU ops name as their PJ2 operand.  The
  // vendor's codegen uses `p0` without defining it (see its add kernel:
  // `v_add.i32 p0, v0, v0, v1, s6`), i.e. it holds the initial active-lane
  // mask at function entry.  Declaring it live-in is what makes those uses
  // legal for the register allocator; without it the allocator aborts with
  // "Using an undefined physical register" as soon as it has to compute a
  // predicate's liveness.
  EntryMBB.addLiveIn(LGGPU::P0);
  // Flat memory names s20-s21 directly.  They are supplied by the execution
  // envelope, so the verifier must see both halves as entry live-ins.
  EntryMBB.addLiveIn(LGGPU::S20);
  EntryMBB.addLiveIn(LGGPU::S21);

  const Function &F = MF.getFunction();
  // ABI 6: s6-s7 hold the kernarg base the dispatch preloaded, and the geometry
  // record is addressed as an offset from that pair. Both halves are execution
  // inputs, so
  // the verifier has to see them as entry live-ins; getReservedRegs keeps the
  // allocator away from them in this mode.
  if (F.hasFnAttribute("lggpu-opencl-kernarg-dynamic")) {
    EntryMBB.addLiveIn(LGGPU::S6);
    EntryMBB.addLiveIn(LGGPU::S7);
  }
  if (F.hasFnAttribute("lggpu-opencl-kernarg-base")) {
    const bool Dynamic = F.hasFnAttribute("lggpu-opencl-kernarg-dynamic");
    uint64_t Base = 0;
    if (!Dynamic && F.getFnAttribute("lggpu-opencl-kernarg-base")
                        .getValueAsString()
                        .getAsInteger(10, Base))
      report_fatal_error("invalid native OpenCL argument-buffer address",
                         false);
    // Match Rusticl's naturally aligned public argument record. Offsets refer
    // to original IR arguments; PartOffset keeps legalization pieces tied to
    // their original value rather than treating each piece as a new argument.
    const DataLayout &Layout = DAG.getDataLayout();
    SmallVector<uint64_t, 16> Offsets;
    uint64_t Offset = 0;
    for (const Argument &Arg : F.args()) {
      Type *Ty = Arg.getType();
      // Every first-class scalar or vector type has a defined spir64 layout;
      // whether the backend can *load* it is checked per used argument below.
      if (!(Ty->isPointerTy() || Ty->isIntegerTy() || Ty->isFloatingPointTy() ||
            Ty->isVectorTy()))
        report_fatal_error("unsupported native buffer argument type", false);
      Offset = alignTo(Offset, Layout.getABITypeAlign(Ty));
      Offsets.push_back(Offset);
      Offset += Layout.getTypeAllocSize(Ty).getFixedValue();
    }
    for (const ISD::InputArg &Arg : Ins) {
      if (!Arg.Used) {
        InVals.push_back(DAG.getUNDEF(Arg.VT));
        continue;
      }
      // ABI 6 turns every used argument into a load through the dynamic base,
      // so a used argument arriving here means that rewrite did not happen and
      // a fixed address would be wrong on every slot but one. Refuse by name.
      if (Dynamic)
        report_fatal_error("LGGPU ABI 6 leaves a used argument for "
                           "LowerFormalArguments; the OpenCL lowering must "
                           "replace all of them",
                           false);
      if (Arg.OrigArgIndex >= Offsets.size())
        report_fatal_error("invalid native buffer argument index", false);
      // Private arguments of narrow integer or vector type are laid out by the
      // launcher and have their build-time reflection, but this backend only
      // loads 32/64-bit scalars and pointers. Refuse a *used* one loudly
      // instead of reading the wrong width; an unused argument never reaches
      // this loop with Used set.
      Type *OrigTy = F.getArg(Arg.OrigArgIndex)->getType();
      uint64_t Byte = Offsets[Arg.OrigArgIndex] + Arg.PartOffset;
      SDValue Address = DAG.getConstant(Base + Byte, DL, MVT::i64);
      // A narrow scalar (i8/i16/half) occupies the low half of a word in the
      // argument record. Load the word and narrow, respecting the argument's
      // zero/sign-extension attribute so the uses see the right value.
      if (OrigTy->isIntegerTy(8) || OrigTy->isIntegerTy(16) ||
          OrigTy->isHalfTy() ||
          (OrigTy->isVectorTy() && (Arg.VT == MVT::i8 || Arg.VT == MVT::i16))) {
        SDValue Word =
            DAG.getLoad(MVT::i32, DL, Chain, Address, MachinePointerInfo(1),
                        commonAlignment(Align(4), Byte));
        Chain = Word.getValue(1);
        unsigned Bits =
            OrigTy->isIntegerTy() ? OrigTy->getIntegerBitWidth() : 16;
        EVT NarrowVT = OrigTy->isHalfTy()
                           ? (EVT)MVT::i16
                           : EVT::getIntegerVT(*DAG.getContext(), Bits);
        SDValue Narrow = DAG.getNode(ISD::TRUNCATE, DL, NarrowVT, Word);
        SDValue Value = Narrow;
        if (OrigTy->isHalfTy()) {
          Value = DAG.getNode(ISD::BITCAST, DL, MVT::f16, Narrow);
        } else if (Arg.VT.getSizeInBits() > Bits) {
          Value = Arg.Flags.isSExt() ? DAG.getSExtOrTrunc(Narrow, DL, Arg.VT)
                                     : DAG.getZExtOrTrunc(Narrow, DL, Arg.VT);
        }
        InVals.push_back(Value);
        continue;
      }
      // Vector arguments arrive as per-part scalar loads; the part width is
      // what this loop sees, so a legal vector is handled by the scalar paths
      // above and below.
      if (!(OrigTy->isPointerTy() || OrigTy->isVectorTy() ||
            OrigTy->isIntegerTy(32) || OrigTy->isIntegerTy(64) ||
            OrigTy->isFloatTy() || OrigTy->isDoubleTy()))
        report_fatal_error(
            Twine("native OpenCL cannot load this argument type yet: ") +
                Twine(Arg.OrigArgIndex),
            false);
      SDValue Value =
          DAG.getLoad(Arg.VT, DL, Chain, Address, MachinePointerInfo(1),
                      commonAlignment(Align(8), Byte));
      InVals.push_back(Value);
      Chain = Value.getValue(1);
    }
    return Chain;
  }

  // Analyze arguments using the generated CC tables.
  SmallVector<CCValAssign, 16> ArgLocs;
  CCState CCInfo(CallConv, IsVarArg, DAG.getMachineFunction(), ArgLocs,
                 *DAG.getContext());
  CCInfo.AnalyzeFormalArguments(Ins, CC_LGGPU);

  // Capture every argument as a virtual live-in. A later definition of its
  // ABI register (including a return value) must not change the input value.
  // Keeping a physical CopyFromReg as the value allowed it to slide past a
  // return-register overwrite; the raw X2 no-read control exposed that bug.
  for (unsigned i = 0, e = ArgLocs.size(); i != e; ++i) {
    CCValAssign &VA = ArgLocs[i];
    if (VA.isRegLoc()) {
      EVT RegVT = VA.getLocVT();
      Register Reg = VA.getLocReg();
      if (RegVT == MVT::i64 || RegVT == MVT::f64) {
        // The CC assigns the even base of a pair (TableGen's RegisterTuples
        // names are not referenceable from a calling convention); the value
        // itself lives in the tuple register having that base as sub0.
        Register Pair = Subtarget.getRegisterInfo()->getMatchingSuperReg(
            Reg, sub0, &LGGPU::VGPR64RegClass);
        assert(Pair && "64-bit argument must land on an even VGPR base");
        Reg = Pair;
      }
      Register Input = MF.addLiveIn(Reg, getRegClassFor(RegVT.getSimpleVT()));
      SDValue Arg = DAG.getCopyFromReg(Chain, DL, Input, RegVT);
      InVals.push_back(Arg);
    } else {
      // Stack arguments are outside phase 2, but say *which* value type landed
      // there: CC_LGGPU has no rule for i1 (or any other type we have not
      // modelled), so an `i1` argument is silently assigned to the stack.
      //
      // This used to `emitError` and then `llvm_unreachable`, so the named line
      // was followed by a crash diagnostic and a stack dump; the reader could
      // not tell whether the compiler had refused the program or broken.  It is
      // also what the unmodelled-check header calls out as the failure mode it
      // exists to remove -- a diagnostic handler that records but does not stop
      // -- so report_fatal_error(..., GenCrashDiag=false) is the consistent
      // form.
      std::string Msg;
      raw_string_ostream OS(Msg);
      OS << "phase 2 has no stack argument: value type "
         << EVT(VA.getValVT()).getEVTString() << " (argument " << i
         << ") was assigned to the stack";
      OS.flush();
      report_fatal_error(StringRef(Msg), /*GenCrashDiag=*/false);
    }
  }
  return Chain;
}

SDValue
LGGPUTargetLowering::LowerReturn(SDValue Chain, CallingConv::ID CallConv,
                                 bool IsVarArg,
                                 const SmallVectorImpl<ISD::OutputArg> &Outs,
                                 const SmallVectorImpl<SDValue> &OutVals,
                                 const SDLoc &DL, SelectionDAG &DAG) const {
  // Analyze return values.
  SmallVector<CCValAssign, 16> RVLocs;
  CCState CCInfo(CallConv, IsVarArg, DAG.getMachineFunction(), RVLocs,
                 *DAG.getContext());
  CCInfo.AnalyzeReturn(Outs, RetCC_LGGPU);

  // Copy return values to registers.
  SmallVector<SDValue, 4> RetOps;
  RetOps.push_back(Chain);
  for (unsigned i = 0, e = RVLocs.size(); i != e; ++i) {
    CCValAssign &VA = RVLocs[i];
    assert(VA.isRegLoc() && "phase 2 only supports register returns");
    Register Reg = VA.getLocReg();
    if (VA.getLocVT() == MVT::i64 || VA.getLocVT() == MVT::f64) {
      Register Pair = Subtarget.getRegisterInfo()->getMatchingSuperReg(
          Reg, sub0, &LGGPU::VGPR64RegClass);
      assert(Pair && "64-bit return must land on an even VGPR base");
      Reg = Pair;
    }
    Chain = DAG.getCopyToReg(Chain, DL, Reg, OutVals[i], SDValue());
    RetOps.push_back(DAG.getRegister(Reg, VA.getLocVT()));
  }
  RetOps[0] = Chain;
  return DAG.getNode(LGGPUISD::RET_GLUE, DL, MVT::Other, RetOps);
}

// High 64 bits of an unsigned 64x64 product, computed from the four 32x32
// products. Write u = u1*2^32 + u0 and v = v1*2^32 + v0; then
//   t1 = u1*v0 + hi(u0*v0)        t2 = u0*v1 + lo(t1)
//   hi = u1*v1 + hi(t2 from t1) + hi(t2)
// Every intermediate fits in 64 bits, so the sums may wrap and still agree with
// the true 128-bit product's high word. The multiplies stay below 2^32 per
// operand, which keeps them exact in the existing 64-bit multiply selection.
SDValue LGGPUTargetLowering::LowerMulhuI64(SDValue Op,
                                           SelectionDAG &DAG) const {
  SDLoc DL(Op);
  EVT VT = MVT::i64;
  SDValue U = Op.getOperand(0);
  SDValue V = Op.getOperand(1);
  SDValue Mask = DAG.getConstant(0xffffffffULL, DL, VT);
  SDValue Shift = DAG.getConstant(32, DL, VT);
  auto Low = [&](SDValue X) { return DAG.getNode(ISD::AND, DL, VT, X, Mask); };
  auto High = [&](SDValue X) {
    return DAG.getNode(ISD::SRL, DL, VT, X, Shift);
  };
  auto Mul = [&](SDValue A, SDValue B) {
    return DAG.getNode(ISD::MUL, DL, VT, A, B);
  };
  auto Add = [&](SDValue A, SDValue B) {
    return DAG.getNode(ISD::ADD, DL, VT, A, B);
  };
  SDValue U0 = Low(U), U1 = High(U);
  SDValue V0 = Low(V), V1 = High(V);
  SDValue K = High(Mul(U0, V0));
  SDValue T1 = Add(Mul(U1, V0), K);
  SDValue W1 = Low(T1);
  SDValue W2 = High(T1);
  SDValue T2 = Add(Mul(U0, V1), W1);
  SDValue K2 = High(T2);
  return Add(Add(Mul(U1, V1), W2), K2);
}

/// Signed high half of a 64x64 multiply.  The unsigned sequence is already
/// here, and the signed product differs from it by exactly two correction
/// terms: for each operand that is negative, subtract the other operand.  A
/// 64-bit signed constant division lowers to exactly this node (a `mulhs` by
/// the magic multiplier), so without it any `sdiv i64` by a constant aborted
/// with "Cannot select: i64 = mulhs".
SDValue LGGPUTargetLowering::LowerMulhsI64(SDValue Op,
                                           SelectionDAG &DAG) const {
  SDLoc DL(Op);
  EVT VT = MVT::i64;
  SDValue A = Op.getOperand(0);
  SDValue B = Op.getOperand(1);
  SDValue Zero = DAG.getConstant(0, DL, VT);
  SDValue Unsigned = DAG.getNode(ISD::MULHU, DL, VT, A, B);
  auto SignBit = [&](SDValue X) {
    return DAG.getSetCC(DL, MVT::i32, X, Zero, ISD::SETLT);
  };
  SDValue ASet = SignBit(A);
  SDValue BSet = SignBit(B);
  SDValue SubA = DAG.getSelect(DL, VT, ASet, B, Zero);
  SDValue SubB = DAG.getSelect(DL, VT, BSet, A, Zero);
  return DAG.getNode(ISD::SUB, DL, VT,
                     DAG.getNode(ISD::SUB, DL, VT, Unsigned, SubA), SubB);
}

/// Signed 64-bit to f32 through the unsigned wide conversion: the hardware
/// converts 32-bit integers only and the selector builds the wide case from the
/// unsigned form, so take the sign out of the value (0 - A in unsigned
/// arithmetic is the magnitude, including INT64_MIN) and put it back on the
/// result.
SDValue LGGPUTargetLowering::LowerSintToFpI64(SDValue Op,
                                              SelectionDAG &DAG) const {
  SDLoc DL(Op);
  SDValue A = Op.getOperand(0);
  SDValue Zero = DAG.getConstant(0, DL, MVT::i64);
  SDValue Neg = DAG.getSetCC(DL, MVT::i1, A, Zero, ISD::SETLT);
  SDValue Mag = DAG.getNode(ISD::SUB, DL, MVT::i64, Zero, A);
  SDValue Abs = DAG.getSelect(DL, MVT::i64, Neg, Mag, A);
  SDValue MagF = DAG.getNode(ISD::UINT_TO_FP, DL, MVT::f32, Abs);
  SDValue NegF = DAG.getNode(ISD::FNEG, DL, MVT::f32, MagF);
  return DAG.getSelect(DL, MVT::f32, Neg, NegF, MagF);
}

/// The legalizer rebuilds a signed 64-bit to f32 conversion after operation
/// legalization, which is why the Custom action never sees it; a DAG combine
/// runs at the right moment instead.
SDValue LGGPUTargetLowering::PerformDAGCombine(SDNode *N,
                                               DAGCombinerInfo &DCI) const {
  SelectionDAG &DAG = DCI.DAG;
  // The shifted-bit test (`(and (srl w, i), 1) == 0` ->
  // s_bitcmp0_b32/s_bitcmp1_b32) is NOT handled here.  A 2026-11-08 attempt
  // rewrote that shape into the
  // `(and w, shl 1, i)` form this file's sibling selector matches, with and
  // without the isAfterLegalizeDAG guard and with ISD::SETCC registered through
  // setTargetDAGCombine; llc's output for test/Phase2/i32_scalar_bitcmp0.ll
  // never changed, so the shape is not present when this hook runs --
  // `-debug-only=isel` shows the S_SRL_B32/V_AND_IMM_B32 pair only as *machine*
  // nodes, i.e. it is built during selection.  Reaching the bit-test rows
  // therefore needs work inside the selection of that chain, not a
  // pre-selection combine.
  if (N->getOpcode() == ISD::SINT_TO_FP && N->getValueType(0) == MVT::f32 &&
      N->getOperand(0).getValueType() == MVT::i64)
    return LowerSintToFpI64(SDValue(N, 0), DAG);
  if (N->getOpcode() == ISD::OR && N->getValueType(0) == MVT::i64) {
    auto MatchLo = [](SDValue V, SDValue &Out) {
      if (V.getOpcode() == ISD::ZERO_EXTEND &&
          V.getOperand(0).getValueType() == MVT::i32) {
        Out = V.getOperand(0);
        return true;
      }
      return false;
    };
    auto MatchHi = [](SDValue V, SDValue &Out) {
      if (V.getOpcode() != ISD::SHL)
        return false;
      auto *Sh = dyn_cast<ConstantSDNode>(V.getOperand(1));
      if (!Sh || Sh->getZExtValue() != 32)
        return false;
      SDValue Src = V.getOperand(0);
      if ((Src.getOpcode() == ISD::ZERO_EXTEND ||
           Src.getOpcode() == ISD::ANY_EXTEND ||
           Src.getOpcode() == ISD::SIGN_EXTEND) &&
          Src.getOperand(0).getValueType() == MVT::i32) {
        Out = Src.getOperand(0);
        return true;
      }
      return false;
    };
    SDValue Lo, Hi;
    SDValue LHS = N->getOperand(0), RHS = N->getOperand(1);
    if ((MatchLo(LHS, Lo) && MatchHi(RHS, Hi)) ||
        (MatchLo(RHS, Lo) && MatchHi(LHS, Hi)))
      return DAG.getNode(LGGPUISD::PACK_I64, SDLoc(N), MVT::i64, Lo, Hi);
  }
  // A four-lane vector is four separate registers, so a dynamic element index
  // has no addressing mode: it becomes a comparison chain over the four
  // constant extracts.  Constant indices are selected directly and are left
  // alone.
  if (N->getOpcode() == ISD::EXTRACT_VECTOR_ELT &&
      N->getValueType(0) == MVT::i32 &&
      N->getOperand(0).getValueType() == MVT::v4i32 &&
      !isa<ConstantSDNode>(N->getOperand(1))) {
    SDLoc DL(N);
    SDValue Vec = N->getOperand(0);
    SDValue Index = N->getOperand(1);
    SDValue Result = DAG.getNode(ISD::EXTRACT_VECTOR_ELT, DL, MVT::i32, Vec,
                                 DAG.getConstant(3, DL, MVT::i32));
    for (int Lane = 2; Lane >= 0; --Lane) {
      SDValue Element = DAG.getNode(ISD::EXTRACT_VECTOR_ELT, DL, MVT::i32, Vec,
                                    DAG.getConstant(Lane, DL, MVT::i32));
      // The comparison constant has to carry the index's own type: the index
      // can arrive widened, and a SETCC with mismatched operand types asserts.
      SDValue IsLane = DAG.getSetCC(
          DL, MVT::i1, Index, DAG.getConstant(Lane, DL, Index.getValueType()),
          ISD::SETEQ);
      Result = DAG.getSelect(DL, MVT::i32, IsLane, Element, Result);
    }
    return Result;
  }
  // Dynamic insert, the mirror of the extract above: a vector is four
  // registers, so choosing which one to overwrite is a comparison chain over
  // four constant inserts.  Constant indices keep their direct selection. v4f32
  // and constant indices join for the same reason the variable-index case
  // exists: the alternative is generic expansion, which turns one vector value
  // into four word stores and makes STORE_V_FLAT_B128 unreachable for any
  // kernel that computes its output.  The float lanes go through i32 so the
  // vector stays in the integer domain, and the result is bitcast back.
  const bool IsF32 = N->getOpcode() == ISD::INSERT_VECTOR_ELT &&
                     N->getOperand(0).getValueType() == MVT::v4f32;
  if (N->getOpcode() == ISD::INSERT_VECTOR_ELT &&
      (N->getOperand(0).getValueType() == MVT::v4i32 || IsF32) &&
      (IsF32 || !isa<ConstantSDNode>(N->getOperand(2)))) {
    SDLoc DL(N);
    SDValue Vec = N->getOperand(0);
    SDValue Element = N->getOperand(1);
    SDValue Index = N->getOperand(2);
    if (IsF32) {
      Vec = DAG.getNode(ISD::BITCAST, DL, MVT::v4i32, Vec);
      Element = DAG.getNode(ISD::BITCAST, DL, MVT::i32, Element);
      if (auto *CI = dyn_cast<ConstantSDNode>(Index)) {
        SmallVector<SDValue, 4> Lanes;
        const unsigned At = CI->getZExtValue();
        for (unsigned Lane = 0; Lane < 4; ++Lane) {
          SDValue Old = DAG.getNode(ISD::EXTRACT_VECTOR_ELT, DL, MVT::i32, Vec,
                                    DAG.getConstant(Lane, DL, MVT::i32));
          Lanes.push_back(Lane == At ? Element : Old);
        }
        SDValue Built = DAG.getNode(ISD::BUILD_VECTOR, DL, MVT::v4i32, Lanes);
        return DAG.getNode(ISD::BITCAST, DL, MVT::v4f32, Built);
      }
    }
    // Word by word: each lane keeps its old value unless the index names it.  A
    // vector select would be the obvious form, but this backend has no vselect
    // row and a BUILD_VECTOR of four scalars is exactly how a vector already
    // arrives.
    SmallVector<SDValue, 4> Lanes;
    for (int Lane = 0; Lane < 4; ++Lane) {
      SDValue Old = DAG.getNode(ISD::EXTRACT_VECTOR_ELT, DL, MVT::i32, Vec,
                                DAG.getConstant(Lane, DL, MVT::i32));
      SDValue IsLane = DAG.getSetCC(
          DL, MVT::i1, Index, DAG.getConstant(Lane, DL, Index.getValueType()),
          ISD::SETEQ);
      Lanes.push_back(DAG.getSelect(DL, MVT::i32, IsLane, Element, Old));
    }
    return DAG.getNode(ISD::BUILD_VECTOR, DL, MVT::v4i32, Lanes);
  }
  return SDValue();
}

SDValue LGGPUTargetLowering::LowerOperation(SDValue Op,
                                            SelectionDAG &DAG) const {
  if (Op.getOpcode() == ISD::GlobalAddress) {
    auto *GA = cast<GlobalAddressSDNode>(Op);
    const GlobalValue *GV = GA->getGlobal();
    const MachineFunction &MF = DAG.getMachineFunction();
    // Module constants (addrspace(2)) share the work-group pool with static
    // locals; the pass writes their bytes at kernel entry.
    unsigned GVAS = GV->getType()->getAddressSpace();
    if ((GVAS != 3 && GVAS != 2) ||
        !MF.getFunction().hasFnAttribute("lggpu-opencl-local-base"))
      return SDValue();
    uint64_t Base = 0;
    if (MF.getFunction()
            .getFnAttribute("lggpu-opencl-local-base")
            .getValueAsString()
            .getAsInteger(10, Base))
      report_fatal_error("invalid native OpenCL local-pool address", false);
    // Same layout as the launcher: module order, spir64 allocation size and
    // ABI alignment for the addrspace(3) globals.
    const DataLayout &DL = DAG.getDataLayout();
    uint64_t Offset = 0;
    for (const GlobalVariable &V : GV->getParent()->globals()) {
      unsigned VAS = V.getType()->getAddressSpace();
      if (VAS != 3 && VAS != 2)
        continue;
      Offset = alignTo(Offset, DL.getABITypeAlign(V.getValueType()));
      if (&V == GV)
        return DAG.getConstant(Base + Offset + GA->getOffset(), SDLoc(Op),
                               MVT::i64);
      uint64_t Size = DL.getTypeAllocSize(V.getValueType());
      Offset += VAS == 2 ? alignTo(Size, 32) : Size;
    }
    report_fatal_error("native OpenCL local variable is not in the pool layout",
                       false);
  }
  // Signed 64-bit to f32: the hardware converts 32-bit integers only and the
  // selector builds the wide case from the unsigned form, so move the sign out
  // of the value and back into the result here.  This used to live only in the
  // OpenCL lowering pass, which meant a plain `sitofp i64` aborted the compiler
  // on an assertion in selectI64ToF32.
  if (Op.getOpcode() == ISD::SINT_TO_FP && Op.getValueType() == MVT::f32 &&
      Op.getOperand(0).getValueType() == MVT::i64)
    return LowerSintToFpI64(Op, DAG);
  if (Op.getOpcode() == ISD::MULHU && Op.getValueType() == MVT::i64)
    return LowerMulhuI64(Op, DAG);
  if (Op.getOpcode() == ISD::MULHS && Op.getValueType() == MVT::i64)
    return LowerMulhsI64(Op, DAG);
  // minnum/maxnum return the NON-NaN operand, while the rows return the NaN, so
  // the row alone is wrong whenever either side is a NaN.  Select it away: with
  // a NaN on either side the other operand answers, and only when neither is
  // NaN does the hardware row decide.  The fused form has no row of its own, so
  // this costs two compares and two selects on top of the min/max.
  if ((Op.getOpcode() == ISD::FMINNUM || Op.getOpcode() == ISD::FMAXNUM) &&
      Op.getValueType() == MVT::f32) {
    SDLoc DL(Op);
    SDValue A = Op.getOperand(0);
    SDValue B = Op.getOperand(1);
    // nnan+nsz makes the row itself correct: there is no NaN to suppress and
    // the sign of a zero result is unobservable, which is exactly what the row
    // (FMINIMUM/FMAXIMUM semantics) provides.  Without this fast path every
    // `llvm.maxnum(a, b)` written with those two flags -- the common shape, see
    // test/Phase2/f32_alu.ll's f32_max -- still paid the two compares and two
    // selects below, so the same function cost five instructions instead of one
    // and the coverage report's per-case slot bound could no longer find the
    // row.
    if (Op.getNode()->getFlags().hasNoNaNs() &&
        Op.getNode()->getFlags().hasNoSignedZeros())
      return DAG.getNode(Op.getOpcode() == ISD::FMINNUM ? ISD::FMINIMUM
                                                        : ISD::FMAXIMUM,
                         DL, MVT::f32, A, B, Op.getNode()->getFlags());
    SDValue Row = DAG.getNode(Op.getOpcode() == ISD::FMINNUM ? ISD::FMINIMUM
                                                             : ISD::FMAXIMUM,
                              DL, MVT::f32, A, B);
    SDValue ANaN = DAG.getSetCC(DL, MVT::i1, A, A, ISD::SETUO);
    SDValue BNaN = DAG.getSetCC(DL, MVT::i1, B, B, ISD::SETUO);
    SDValue NoB = DAG.getSelect(DL, MVT::f32, BNaN, A, Row);
    return DAG.getSelect(DL, MVT::f32, ANaN, B, NoB);
  }
  // bfloat16 <-> float.  A bf16 is the top half of the f32 bit pattern with the
  // low half zero, so widening is a shift and narrowing is a rounded shift.
  //
  // Rounding is round-to-nearest, ties-to-even, which is what `fptrunc float to
  // bfloat` asks for: add 0x7fff plus the surviving least significant bit, then
  // drop the low half.  A NaN keeps its quiet bit because adding the tie
  // constant cannot clear a set payload bit, and infinities stay infinities.
  if (Op.getOpcode() == ISD::BF16_TO_FP) {
    SDLoc DL(Op);
    SDValue Z = DAG.getNode(ISD::ZERO_EXTEND, DL, MVT::i32, Op.getOperand(0));
    SDValue S = DAG.getNode(ISD::SHL, DL, MVT::i32, Z,
                            DAG.getConstant(16, DL, MVT::i32));
    return DAG.getNode(ISD::BITCAST, DL, MVT::f32, S);
  }
  if (Op.getOpcode() == ISD::FP_TO_BF16) {
    SDLoc DL(Op);
    SDValue Bits = DAG.getNode(ISD::BITCAST, DL, MVT::i32, Op.getOperand(0));
    // Every step runs in 32 bits: a 16-bit shift has no row in this ISA, so the
    // sequence must not truncate before shifting (selection aborted on `srl
    // i16`).
    SDValue Lsb = DAG.getNode(ISD::AND, DL, MVT::i32,
                              DAG.getNode(ISD::SRL, DL, MVT::i32, Bits,
                                          DAG.getConstant(16, DL, MVT::i32)),
                              DAG.getConstant(1, DL, MVT::i32));
    SDValue Tie = DAG.getNode(ISD::ADD, DL, MVT::i32,
                              DAG.getConstant(0x7fff, DL, MVT::i32), Lsb);
    SDValue Rounded = DAG.getNode(ISD::ADD, DL, MVT::i32, Bits, Tie);
    SDValue Hi = DAG.getNode(ISD::SRL, DL, MVT::i32, Rounded,
                             DAG.getConstant(16, DL, MVT::i32));
    return DAG.getNode(ISD::TRUNCATE, DL, MVT::i16, Hi);
  }
  return SDValue();
}

MachineBasicBlock *
LGGPUTargetLowering::EmitInstrWithCustomInserter(MachineInstr &MI,
                                                 MachineBasicBlock *BB) const {
  llvm_unreachable("no custom inserter needed in phase 2");
}

// Inline assembly, first half: which constraint letters name a register class.
// Anything else falls through to the base class, which knows the generic
// letters ('i' immediate, 'm' memory, 'X' anything, ...).
TargetLowering::ConstraintType
LGGPUTargetLowering::getConstraintType(StringRef Constraint) const {
  if (Constraint.size() == 1) {
    switch (Constraint[0]) {
    case 'v': // vector file
    case 's': // scalar file
    case 'r': // synonym for 'v': kernel values live in the vector file
      return C_RegisterClass;
    default:
      break;
    }
  }
  return TargetLowering::getConstraintType(Constraint);
}

// Inline assembly, second half: which class a letter maps to for a given value
// type.  The width has to follow the type, because a 64-bit value must land in
// an even-aligned pair (VGPR64/SGPR64) and an int4 in a 128-bit group; picking
// the 32-bit class for those would either fail allocation or split the value.
std::pair<unsigned, const TargetRegisterClass *>
LGGPUTargetLowering::getRegForInlineAsmConstraint(const TargetRegisterInfo *TRI,
                                                  StringRef Constraint,
                                                  MVT VT) const {
  if (Constraint.size() == 1) {
    const bool scalar = Constraint[0] == 's';
    if (scalar || Constraint[0] == 'v' || Constraint[0] == 'r') {
      switch (VT.SimpleTy) {
      case MVT::i64:
      case MVT::f64:
      case MVT::v2i32:
      case MVT::v2f32:
        return {0, scalar ? &LGGPU::SGPR64RegClass : &LGGPU::VGPR64RegClass};
      case MVT::v3i32:
        return {0, &LGGPU::VGPR96RegClass};
      case MVT::v4i32:
      case MVT::v2i64:
        return {0, scalar ? &LGGPU::SGPR128RegClass : &LGGPU::VGPR128RegClass};
      default:
        return {0, scalar ? &LGGPU::SGPRRegClass : &LGGPU::VGPRRegClass};
      }
    }
  }
  return TargetLowering::getRegForInlineAsmConstraint(TRI, Constraint, VT);
}
