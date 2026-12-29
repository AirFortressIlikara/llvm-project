//===-- LGGPUISelDAGCommon.h - helpers shared by selector units --*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The selector is defined across several translation units (see
// LGGPUISelDAGToDAG.h for the layout).  Small predicates that more than one
// unit needs live here as inline definitions; before the file split they were
// file-scope statics in a 7400-line file, which by definition could not be
// shared once the rows moved apart.
//
// Only add a helper here when a second unit actually uses it: anything used by
// one unit belongs next to that unit.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_LGGPU_LGGPUISELDAGCOMMON_H
#define LLVM_LIB_TARGET_LGGPU_LGGPUISELDAGCOMMON_H

#include "LGGPU.h"
#include "llvm/CodeGen/SelectionDAGNodes.h"
#include "llvm/CodeGen/TargetOpcodes.h"
#include "llvm/IR/IntrinsicsLGGPU.h"

// The generated enums have no include guard of their own, so this header is the
// single place that defines them for the selector's translation units; every
// unit includes it and none of them includes the .inc directly.
#ifndef LLVM_LIB_TARGET_LGGPU_ISEL_ENUMS_DEFINED
#define LLVM_LIB_TARGET_LGGPU_ISEL_ENUMS_DEFINED
#define GET_INSTRINFO_ENUM
#include "LGGPUGenInstrInfo.inc"
#undef GET_INSTRINFO_ENUM
#define GET_REGINFO_ENUM
#include "LGGPUGenRegisterInfo.inc"
#undef GET_REGINFO_ENUM
#endif

namespace llvm {

inline bool isBufferDescriptorID(unsigned ID) {
  return ID == Intrinsic::lggpu_buffer_descriptor ||
         ID == Intrinsic::lggpu_buffer_descriptor16 ||
         ID == Intrinsic::lggpu_buffer_descriptor64 ||
         ID == Intrinsic::lggpu_buffer_descriptor_row ||
         ID == Intrinsic::lggpu_buffer_descriptor_f32;
}

// Which physical 32-word accumulator window an intrinsic accumulates into.
//
// The ISA takes the accumulator base from GA11, so this is the only place a
// window is chosen; everything downstream (fill, accumulate, readback) just
// uses the base returned here. The four bases are the 32-aligned ones measured
// as accumulating correctly; V64 is the historical fixed window and stays the
// default.
inline unsigned mmaWindowBase(Intrinsic::ID ID) {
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
inline bool isFirstLaneValue(SDValue Value) {
  if (Value.isMachineOpcode()) {
    switch (Value.getMachineOpcode()) {
    case TargetOpcode::EXTRACT_SUBREG:
      return isFirstLaneValue(Value.getOperand(0));
    case LGGPU::V_FIRSTV2S_B32:
    case LGGPU::LOAD_S_FLAT_W1:
    case LGGPU::LOAD_S_FLAT_W2:
    case LGGPU::LOAD_S_BUFF_W1:
    case LGGPU::LOAD_S_BUFF_W2:
    case LGGPU::S_MOV_IMM_B32:
    case LGGPU::S_MOV_B32:
    case LGGPU::S_ADD_U32:
    case LGGPU::S_ADD_I32:
    case LGGPU::S_ADD_IMM_U32:
    case LGGPU::S_ADD_IMM_I32:
    case LGGPU::S_SUB_U32:
    case LGGPU::S_SUB_I32:
    case LGGPU::S_SUB_IMM_U32:
    case LGGPU::S_SUB_IMM_I32:
    case LGGPU::S_MUL_U32:
    case LGGPU::S_MUL_I32:
    case LGGPU::S_MUL_IMM_U32:
    case LGGPU::S_MUL_IMM_I32:
    case LGGPU::S_MUL_HI_U32:
    case LGGPU::S_MUL_HI_I32:
    case LGGPU::S_OR_B32:
    case LGGPU::S_XOR_B32:
    case LGGPU::S_SLL_B32:
    case LGGPU::S_SRL_B32:
    case LGGPU::S_SRA_B32:
    case LGGPU::S_ROTR_B32:
    case LGGPU::S_MIN_I32:
    case LGGPU::S_MAX_I32:
    case LGGPU::S_MIN_U32:
    case LGGPU::S_MAX_U32:
      return true;
    default:
      return false;
    }
  }
  if (Value.getOpcode() != ISD::INTRINSIC_WO_CHAIN)
    return false;
  auto *ID = dyn_cast<ConstantSDNode>(Value.getOperand(0));
  return ID && ID->getZExtValue() == Intrinsic::lggpu_read_first_lane;
}

// The float comparison family's rows, one per source form.  Shared because the
// branch unit maps ISD conditions to rows and the convert unit reuses the same
// table for its f32 compares.
struct FcmpRows {
  unsigned F32;
  unsigned F32Imm;
  unsigned F64;
  unsigned F16;
  unsigned F16Imm;
};

} // namespace llvm

// The three command-line knobs.  Inline variables, so every unit shares the one
// instance the option parser sees.  The comments record what each knob was
// measured to do; they moved here with the definitions.
//
/// Which completion classes a control-transfer CHECK waits for
/// (INST_LO[3:0]): bit0=k, bit1=vm, bit2=vs, bit3=sm.  Every branch in this
/// backend drains all four classes before the wave transfers control, because
/// the scheduler here does not model per-class outstanding operations.  That
/// is one drain per group-loop iteration on top of the load fence, so the
/// classes it actually needs are worth measuring: 15 stays the default, and
/// the compile command passes -lggpu-completion-mask from the environment so a
/// sweep needs a rebuild of nothing.
inline llvm::cl::opt<unsigned> CompletionMask(
    "lggpu-completion-mask",
    llvm::cl::desc("Completion classes a control-transfer CHECK waits for"),
    llvm::cl::Hidden, llvm::cl::init(15));

// Carry-free 64-bit addressing (see selectI64AddSub).  Only meaningful when the
// host guarantees that a buffer plus its largest index stays inside one 4 GiB
// window, so the low-word addition can never wrap into the high word; then the
// carry row is unnecessary and the high half is passed through untouched.
// Default off: enabling it without that guarantee silently mis-addresses.
inline llvm::cl::opt<bool> LGGPUAssumeNoHighCarry(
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
// accumulator registers it needs (measured: 271 simultaneous live values),
// which is what pushes it past the 256-register file and
// keeps eight waves from ever being resident together.
//
// Opt-in, and only for kernels whose inputs are known not to be subnormal: the
// GEMM path uses it, and a kernel that needs denormal behaviour keeps the MAC.
inline llvm::cl::opt<bool> LGGPUNondestructiveFma(
    "lggpu-nondestructive-fma",
    llvm::cl::desc("Use the three-address FMA in IEEE denormal mode (loses "
                   "subnormal preservation, halves accumulator copies)"),
    llvm::cl::Hidden, llvm::cl::init(false));

// Helper tables that two units use.  They are defined once, in the convert unit
// (which is where the rows that need them are heaviest), and named here.
bool permitsLegacyF32(llvm::SelectionDAG *DAG, const llvm::SDNode *N);
unsigned binOpToOpcode(unsigned ISDOpcode);
bool packedDot4(llvm::SDValue V, llvm::SDValue &A, llvm::SDValue &B,
                llvm::SDValue &Acc, bool &ASigned, bool &BSigned);
llvm::SDValue saturatedInteger(llvm::SDValue Value, bool Signed, unsigned Bits);
llvm::SDValue packedRTZSource(llvm::SDValue Value, bool High);
llvm::SDValue normalized16Source(llvm::SDValue Value, bool Signed = false);
llvm::SDValue source24(llvm::SDValue Value, bool Signed);

// Shared comparison and completion helpers.  These are defined once in
// LGGPUISelDAGToDAG.cpp rather than inline here: they are tables, not
// one-liners, and one definition keeps a table from drifting between units.
// They stay at global scope because that is where the selector's helpers have
// always lived (the selector units open with `using namespace llvm`, so
// unqualified calls find them exactly as they did before the split).
unsigned completionMask();
unsigned cmpOpcodeForCC(llvm::ISD::CondCode CC);
unsigned cmpOpcodeForI64CC(llvm::ISD::CondCode CC);
llvm::FcmpRows fcmpRowsForCC(llvm::ISD::CondCode CC);
unsigned fcmpOpcodeForCC(llvm::ISD::CondCode CC);
unsigned fcmpImmOpcodeForCC(llvm::ISD::CondCode CC);

#endif // LLVM_LIB_TARGET_LGGPU_LGGPUISELDAGCOMMON_H
