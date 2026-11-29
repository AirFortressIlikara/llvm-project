//===-- LGGPUISelDAGMem.cpp - Memory and atomic instruction selection -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The rows that carry a chain: flat atomics, buffer/flat loads and stores, and
// the scalar flat load. They were the middle of a 7400-line file before the
// split; the class they define lives in LGGPUISelDAGToDAG.h.
//
//===----------------------------------------------------------------------===//

#include "LGGPUISelDAGToDAG.h"
#include "LGGPU.h"
#include "llvm/CodeGen/SelectionDAG.h"
#include "llvm/CodeGen/TargetOpcodes.h"

#define GET_INSTRINFO_ENUM
#include "LGGPUGenInstrInfo.inc"

#define GET_REGINFO_ENUM
#include "LGGPUGenRegisterInfo.inc"

using namespace llvm;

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
