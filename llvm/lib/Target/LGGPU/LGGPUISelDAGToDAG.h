//===-- LGGPUISelDAGToDAG.h - DAG to DAG Instruction Selection --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The selector class lives here so the rows can be defined in several
// translation units, one per shape family: LGGPUISelDAGToDAG.cpp holds Select()
// and the dispatch, LGGPUISelDAGMem.cpp the memory and atomic rows, and so on.
// Before this split the whole selector was one 7400-line file, which is larger
// than any upstream target's and made the dispatch list hard to read.
//
// The generated selector include is tiny here (80 lines: this target has no
// .td patterns, every row is hand-written), so including it in each unit costs
// almost nothing.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_LGGPU_LGGPUISELDAGTODAG_H
#define LLVM_LIB_TARGET_LGGPU_LGGPUISELDAGTODAG_H

#include "LGGPUSelectionDAGInfo.h"
#include "LGGPUTargetMachine.h"
#include "llvm/CodeGen/SelectionDAGISel.h"
#include "llvm/CodeGen/SelectionDAGNodes.h"

namespace llvm {

class LGGPUDAGToDAGISel : public SelectionDAGISel {
public:
  LGGPUDAGToDAGISel() = delete;

  explicit LGGPUDAGToDAGISel(LGGPUTargetMachine &TM) : SelectionDAGISel(TM) {}

private:
  // No auto-generated selector: the .td declares no patterns, so selection is
  // entirely in LGGPUISelDAG*.cpp.  There is still a matcher entry point,
  // because a node the handwritten code declines has to produce the ordinary
  // "Cannot select" diagnostic rather than an abort.  See the definition of
  // SelectCodeCommon's table for how an empty matcher is spelled.
  void SelectCode(SDNode *N);

  void Select(SDNode *N) override;

  // Materialize an explicit first-lane comparison through SCC and select.
  // TrueValue names the requested integer representation (1 or 0xffff).
  bool selectScalarCompare(SDNode *N, SDValue LHS, SDValue RHS,
                           ISD::CondCode CC, uint32_t TrueValue);
  bool selectScalarBitCompare(SDNode *N, SDValue Word, SDValue Index,
                              bool Clear);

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
  void selectBFE(SDNode *N, unsigned Opcode, SDValue Value, SDValue Offset,
                 unsigned Width);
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
  // Defined in LGGPUISelDAGF64.cpp: the 64-bit float rows (FRACT, LDEXP and the
  // four arithmetic forms with their flags requirements).  Kept apart from
  // selectBinaryALU because the type and the instruction format differ, not the
  // dispatch: the caller decides when a node is an f64 node.
  bool selectF64BinaryALU(SDNode *N);
  // Defined in LGGPUISelDAGALU.cpp: bodies that used to sit inline in Select()
  // and belong with the rows they build.
  bool selectRotateLeft(SDNode *N);
  bool selectAbsoluteDifference(SDNode *N);
  // Defined in LGGPUISelDAGMem.cpp: word extraction from a wide load's register
  // group.
  bool selectExtractVectorElement(SDNode *N);
  bool selectBuildVector(SDNode *N);
  // Defined in LGGPUISelDAGBranch.cpp / LGGPUISelDAGConvert.cpp.
  bool selectReturnGlue(SDNode *N);
  bool selectConstantFP(SDNode *N);
  bool selectConstant(SDNode *N);
  bool selectBinaryALU(SDNode *N);
  bool selectUnaryAndConvert(SDNode *N);
};

class LGGPUDAGToDAGISelLegacy : public SelectionDAGISelLegacy {
public:
  static char ID;
  explicit LGGPUDAGToDAGISelLegacy(LGGPUTargetMachine &TM)
      : SelectionDAGISelLegacy(ID, std::make_unique<LGGPUDAGToDAGISel>(TM)) {}
};

} // namespace llvm

#endif // LLVM_LIB_TARGET_LGGPU_LGGPUISELDAGTODAG_H
