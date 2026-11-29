//===-- LGGPUISelDAGF64.cpp - 64-bit float instruction selection ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The f64 rows. They sat inline in selectBinaryALU, between the scalar 32-bit
// rows and the nibble-scaled float multiply, and they are the only place in
// that function where the value type changes: an f64 value occupies an
// even-based register pair, and the rows take five operands instead of four.
// Keeping them in the dispatch line made the 32-bit path read as if it also
// handled 64-bit floats, which it never did -- the block is entered only when
// the node's value type is f64.
//
// The class they define lives in LGGPUISelDAGToDAG.h.
//
//===----------------------------------------------------------------------===//

#include "LGGPU.h"
#include "LGGPUISelDAGCommon.h"
#include "LGGPUISelDAGToDAG.h"
#include "llvm/CodeGen/SelectionDAG.h"

using namespace llvm;

bool LGGPUDAGToDAGISel::selectF64BinaryALU(SDNode *N) {
  EVT VT = N->getValueType(0);
  if (VT != MVT::f64)
    return false;
  // FRACT flushes denormal input, so require the function's input FTZ
  // mode as well as nnan+nsz. Ordinary f64 subtraction remains refused.
  if (N->getOpcode() == ISD::FSUB && N->getFlags().hasNoNaNs() &&
      N->getFlags().hasNoSignedZeros() &&
      CurDAG->getDenormalMode(VT).inputsAreZero() &&
      N->getOperand(1).getOpcode() == ISD::FFLOOR &&
      N->getOperand(0) == N->getOperand(1).getOperand(0)) {
    SDLoc DL(N);
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(0),
                     CurDAG->getTargetConstant(0, DL, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32)};
    ReplaceNode(N,
                CurDAG->getMachineNode(LGGPU::V_FRACT_F64, DL, MVT::f64, Ops));
    return true;
  }
  // f64 value sources use even-based pairs; LDEXP keeps an i32 exponent.
  // The min/max rows are used only when IR explicitly waives NaN and signed
  // zero differences: the single instruction's corner-case semantics
  // have not been established by the finite-input KCD tests.
  unsigned Op64 = 0;
  switch (N->getOpcode()) {
  case ISD::FADD:
    Op64 = LGGPU::V_ADD_F64;
    break;
  case ISD::FMUL:
    Op64 = LGGPU::V_MUL_F64;
    break;
  case ISD::FLDEXP:
    Op64 = LGGPU::V_LDEXP_F64;
    break;
  case ISD::FMINNUM:
    Op64 = LGGPU::V_MIN_F64;
    break;
  case ISD::FMAXNUM:
    Op64 = LGGPU::V_MAX_F64;
    break;
  case ISD::FMINIMUM:
    Op64 = LGGPU::V_MIN_F64;
    break;
  case ISD::FMAXIMUM:
    Op64 = LGGPU::V_MAX_F64;
    break;
  default:
    break;
  }
  if (!Op64)
    return false;
  if ((N->getOpcode() == ISD::FMINNUM || N->getOpcode() == ISD::FMAXNUM) &&
      (!N->getFlags().hasNoNaNs() || !N->getFlags().hasNoSignedZeros()))
    return false;
  SDLoc DL64(N);
  SDValue P64 = CurDAG->getRegister(LGGPU::P0, MVT::i32);
  SDValue M64 = CurDAG->getTargetConstant(0, DL64, MVT::i32);
  SDValue C64 = CurDAG->getTargetConstant(0, DL64, MVT::i32);
  SDValue Ops64[] = {P64, N->getOperand(0), N->getOperand(1), M64, C64};
  ReplaceNode(N, CurDAG->getMachineNode(Op64, DL64, MVT::f64, Ops64));
  return true;
}
