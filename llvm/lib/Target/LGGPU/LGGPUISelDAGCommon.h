//===-- LGGPUISelDAGCommon.h - helpers shared by selector units --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The selector is defined across several translation units (see
// LGGPUISelDAGToDAG.h for the layout).  Small predicates that more than one unit
// needs live here as inline definitions; before the file split they were
// file-scope statics in a 7400-line file, which by definition could not be shared
// once the rows moved apart.
//
// Only add a helper here when a second unit actually uses it: anything used by one
// unit belongs next to that unit.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_LGGPU_LGGPUISELDAGCOMMON_H
#define LLVM_LIB_TARGET_LGGPU_LGGPUISELDAGCOMMON_H

#include "LGGPU.h"
#include "llvm/CodeGen/SelectionDAGNodes.h"
#include "llvm/IR/IntrinsicsLGGPU.h"

// The generated enums have no include guard of their own, so this header is the
// single place that defines them for the selector's translation units; every unit
// includes it and none of them includes the .inc directly.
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
  if (Value.isMachineOpcode())
    return Value.getMachineOpcode() == LGGPU::V_FIRSTV2S_B32;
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

// Shared comparison and completion helpers.  These are defined once in
// LGGPUISelDAGToDAG.cpp rather than inline here: they are tables, not one-liners,
// and one definition keeps a table from drifting between units.  They stay at
// global scope because that is where the selector's helpers have always lived
// (the selector units open with `using namespace llvm`, so unqualified calls find
// them exactly as they did before the split).
unsigned completionMask();
unsigned cmpOpcodeForCC(llvm::ISD::CondCode CC);
unsigned cmpOpcodeForI64CC(llvm::ISD::CondCode CC);
llvm::FcmpRows fcmpRowsForCC(llvm::ISD::CondCode CC);
unsigned fcmpOpcodeForCC(llvm::ISD::CondCode CC);
unsigned fcmpImmOpcodeForCC(llvm::ISD::CondCode CC);

#endif // LLVM_LIB_TARGET_LGGPU_LGGPUISELDAGCOMMON_H
