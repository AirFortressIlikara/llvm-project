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

#include "LGGPU.h"
#include "LGGPUISelDAGCommon.h"
#include "LGGPUISelDAGToDAG.h"
#include "llvm/CodeGen/SelectionDAG.h"
#include "llvm/CodeGen/TargetOpcodes.h"
#include "llvm/IR/IntrinsicsLGGPU.h"

using namespace llvm;

bool LGGPUDAGToDAGISel::selectAtomic(SDNode *N) {
  switch (N->getOpcode()) {
  case ISD::ATOMIC_CMP_SWAP: {
    auto *Atomic = cast<AtomicSDNode>(N);
    SDLoc DL(N);
    EVT ValueType = N->getValueType(0);
    bool Wide = ValueType == MVT::i64;
    // Preserve compare then replacement as one allocated data tuple. For
    // b64 each input is already a pair; the tuple therefore contains four
    // words.
    SDValue SeqOps[] = {
        CurDAG->getTargetConstant(Wide ? LGGPU::VGPR128RegClassID
                                       : LGGPU::VGPR64RegClassID,
                                  DL, MVT::i32),
        N->getOperand(2),
        CurDAG->getTargetConstant(Wide ? sublo64 : sub0, DL, MVT::i32),
        N->getOperand(3),
        CurDAG->getTargetConstant(Wide ? subhi64 : sub1, DL, MVT::i32)};
    SDValue Pair(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                        Wide ? MVT::v4i32 : MVT::i64, SeqOps),
                 0);
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                     N->getOperand(1),
                     CurDAG->getRegister(LGGPU::S20, MVT::i32),
                     Pair,
                     CurDAG->getTargetConstant(1, DL, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32),
                     N->getOperand(0)};
    auto *Result = CurDAG->getMachineNode(
        Wide ? LGGPU::ATOMIC_V_FLAT_CMPSWAP_B64
             : LGGPU::ATOMIC_V_FLAT_CMPSWAP_B32,
        DL,
        CurDAG->getVTList(Wide ? EVT(MVT::v4i32) : EVT(MVT::i64), MVT::Other),
        Ops);
    CurDAG->setNodeMemRefs(Result, {Atomic->getMemOperand()});
    // The tied destination carries the whole compare/replacement tuple (the
    // hardware returns the old cell through the data operand), so only its low
    // word (b32) or low pair (b64) is the IR value.  Returning the tuple
    // directly is what needed a 64-bit def tied to a 128-bit operand before.
    SDValue Old = CurDAG->getTargetExtractSubreg(Wide ? sublo64 : sub0, DL,
                                                 ValueType, SDValue(Result, 0));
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
        !(ValueType == MVT::i64 &&
          (N->getOpcode() == ISD::ATOMIC_LOAD_ADD ||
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
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                     N->getOperand(1),
                     CurDAG->getRegister(LGGPU::S20, MVT::i32),
                     N->getOperand(2),
                     CurDAG->getTargetConstant(1, DL, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32),
                     N->getOperand(0)};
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
    default:
      llvm_unreachable("unexpected modelled atomic operation");
    }
    auto *Result = CurDAG->getMachineNode(
        Opcode, DL, CurDAG->getVTList(ValueType, MVT::Other), Ops);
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
    // value type.  An i8/i16 load is promoted to i32 by the type legalizer, so
    // a value-type check would accept `load i8` and then read four bytes (and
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
    case MVT::v2i32:
    case MVT::v2f32:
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
    SDVTList VTs =
        CurDAG->getVTList(ExtendPair ? EVT(MVT::i32) : VT, MVT::Other);
    MachineSDNode *Res = CurDAG->getMachineNode(Opcode, DL, VTs, Ops);
    CurDAG->setNodeMemRefs(Res, {Ld->getMemOperand()});
    if (ExtendPair) {
      SDValue Low(Res, 0);
      SDValue High;
      if (Ld->getExtensionType() == ISD::SEXTLOAD) {
        SDValue Count(CurDAG->getMachineNode(
                          LGGPU::V_MOV_IMM_B32, DL, MVT::i32,
                          {Pred, CurDAG->getTargetConstant(31, DL, MVT::i32)}),
                      0);
        High = SDValue(
            CurDAG->getMachineNode(
                LGGPU::V_SRA_B32, DL, MVT::i32,
                {Pred, Low, Count, CurDAG->getTargetConstant(0, DL, MVT::i32),
                 CurDAG->getTargetConstant(0, DL, MVT::i32)}),
            0);
      } else {
        High = SDValue(CurDAG->getMachineNode(
                           LGGPU::V_MOV_IMM_B32, DL, MVT::i32,
                           {Pred, CurDAG->getTargetConstant(0, DL, MVT::i32)}),
                       0);
      }
      SDValue PairOps[] = {
          CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32), Low,
          CurDAG->getTargetConstant(sub0, DL, MVT::i32), High,
          CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
      SDValue Pair(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                          MVT::i64, PairOps),
                   0);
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
    case MVT::v2i32:
    case MVT::v2f32:
      Opcode = LGGPU::STORE_V_FLAT_B64;
      break;
    case MVT::v3i32:
      Opcode = LGGPU::STORE_V_FLAT_B96;
      break;
    case MVT::v4i32:
    case MVT::v4f32:
    // A pair of 64-bit lanes is the same 16-byte row: the wide-store merge in
    // LGGPUWideLoad builds it when a kernel writes two longs per float4, and
    // without this case the row falls through the switch and the pair is stored
    // as two b64 rows (measured: store-only 3.2 GB/s at b32, 4.5 GB/s at b64,
    // so the full width is worth chasing).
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
    MachineSDNode *Res = CurDAG->getMachineNode(Opcode, DL, MVT::Other, Ops);
    CurDAG->setNodeMemRefs(Res, {St->getMemOperand()});
    if (St->getAddressSpace() == 3 ||
        (St->getAddressSpace() == 0 &&
         CurDAG->getMachineFunction().getFunction().hasFnAttribute(
             "lggpu-opencl-kernarg-base"))) {
      // Software local storage uses flat stores. Complete them before a
      // following local load can observe this group's writes; this is memory
      // ordering, not a work-group barrier or SIMT reconvergence operation.
      // Native OpenCL also stores through the per-work-item private pool
      // (address space 0 after the alloca rewrite), where the same flat-store
      // completion rule must hold before an aliasing load.
      SDValue CheckOps[] = {CurDAG->getTargetConstant(15, DL, MVT::i32),
                            SDValue(Res, 0)};
      SDNode *Check =
          CurDAG->getMachineNode(LGGPU::CHECK, DL, MVT::Other, CheckOps);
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
  default:
    break;
  }
  if (!Opcode)
    return false;
  SDLoc DL(N);
  SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                   N->getOperand(2),
                   N->getOperand(3),
                   CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
                   CurDAG->getTargetConstant(0, DL, MVT::i32),
                   CurDAG->getTargetConstant(0, DL, MVT::i32),
                   N->getOperand(0)};
  ReplaceNode(N,
              CurDAG->getMachineNode(
                  Opcode, DL, CurDAG->getVTList(MVT::v4i32, MVT::Other), Ops));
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
  case Intrinsic::lggpu_load_scalar_flat_w1:
    Opcode = LGGPU::LOAD_S_FLAT_W1;
    break;
  case Intrinsic::lggpu_load_scalar_flat_w2:
    Opcode = LGGPU::LOAD_S_FLAT_W2;
    break;
  case Intrinsic::lggpu_load_scalar_flat_w4:
    Opcode = LGGPU::LOAD_S_FLAT_W4;
    break;
  case Intrinsic::lggpu_load_scalar_flat_w8:
    Opcode = LGGPU::LOAD_S_FLAT_W8;
    break;
  case Intrinsic::lggpu_load_scalar_flat_w16:
    Opcode = LGGPU::LOAD_S_FLAT_W16;
    break;
  default:
    return false;
  }
  SDLoc DL(N);
  SDValue RawAddr = N->getOperand(2);
  uint32_t Offset = 0;
  // Fold `base + imm` (0 <= imm <= 0xfffff) into the instruction's UO20 field.
  if (RawAddr.getOpcode() == ISD::ADD) {
    for (int Side = 0; Side < 2; ++Side) {
      if (auto *C = dyn_cast<ConstantSDNode>(RawAddr.getOperand(Side))) {
        uint64_t Val = C->getZExtValue();
        if (Val <= 0xfffffu) {
          Offset = uint32_t(Val);
          RawAddr = RawAddr.getOperand(1 - Side);
          break;
        }
      }
    }
  }
  SDValue Address = readFirstLaneI64(RawAddr, DL);
  SDValue Ops[] = {Address, CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
                   CurDAG->getTargetConstant(Offset, DL, MVT::i32),
                   N->getOperand(0)};
  ReplaceNode(N, CurDAG->getMachineNode(
                     Opcode, DL,
                     CurDAG->getVTList(N->getValueType(0), MVT::Other), Ops));
  return true;
}

// Moved out of Select(): choosing one word of a wide load or of a register
// tuple.  It belongs with the memory rows because the wide scalar load is what
// defines the whole consecutive register group it reads.
bool LGGPUDAGToDAGISel::selectExtractVectorElement(SDNode *N) {
  // Wide scalar loads define the entire consecutive register group. A
  // constant extraction chooses one real word, without narrowing the load.
  if (N->getOperand(0).getValueType() == MVT::v8i32 ||
      N->getOperand(0).getValueType() == MVT::v16i32)
    if (auto *Index = dyn_cast<ConstantSDNode>(N->getOperand(1))) {
      unsigned I = unsigned(Index->getZExtValue());
      unsigned Width = N->getOperand(0).getValueType() == MVT::v8i32 ? 8 : 16;
      const unsigned Parts[] = {sub0,  sub1,  sub2,  sub3, sub4,  sub5,
                                sub6,  sub7,  sub8,  sub9, sub10, sub11,
                                sub12, sub13, sub14, sub15};
      if (I < Width) {
        SDValue Word = CurDAG->getTargetExtractSubreg(
            Parts[I], SDLoc(N), MVT::i32, N->getOperand(0));
        ReplaceNode(N, Word.getNode());
        return true;
      }
    }
  // VGPR96 has three direct word subregisters, unlike the nested pair
  // representation of VGPR128. Never widen this result to a fourth word.
  if (N->getOperand(0).getValueType() == MVT::v2i32 ||
      N->getOperand(0).getValueType() == MVT::v2f32)
    if (auto *Index = dyn_cast<ConstantSDNode>(N->getOperand(1))) {
      unsigned I = unsigned(Index->getZExtValue());
      if (I < 2) {
        SDValue Word = CurDAG->getTargetExtractSubreg(
            I ? sub1 : sub0, SDLoc(N), N->getValueType(0), N->getOperand(0));
        ReplaceNode(N, Word.getNode());
        return true;
      }
    }
  if (N->getOperand(0).getValueType() == MVT::v3i32)
    if (auto *Index = dyn_cast<ConstantSDNode>(N->getOperand(1))) {
      unsigned I = unsigned(Index->getZExtValue());
      if (I < 3) {
        unsigned Parts[] = {sub0, sub1, sub2};
        SDValue Word = CurDAG->getTargetExtractSubreg(
            Parts[I], SDLoc(N), MVT::i32, N->getOperand(0));
        ReplaceNode(N, Word.getNode());
        return true;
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
        SDValue Word = CurDAG->getTargetExtractSubreg(I & 1 ? sub1 : sub0, DL,
                                                      N->getValueType(0), Pair);
        ReplaceNode(N, Word.getNode());
        return true;
      }
    }
  return false;
}

// Moved out of Select(): the four-register window a <4 x i32> or <4 x f32>
// value is built from.  REG_SEQUENCE, not a splat: MMA reads consecutive words.
bool LGGPUDAGToDAGISel::selectBuildVector(SDNode *N) {
  // Construct a real four-register window, including repeated elements.
  // A splat cannot alias one physical word: MMA reads consecutive words.
  //
  // v4f32 takes the same route: the words go in bitcast so the REG_SEQUENCE
  // stays in the integer domain, and the quad is bitcast back on the way out
  // (BITCAST v4i32 <-> v4f32 is Legal).  Without this case a `store <4 x
  // float>` whose value is four computed scalars falls through, and the store
  // is split into four word stores during type legalisation -- which is why a
  // kernel that computes its output could never reach STORE_V_FLAT_B128 while a
  // pure copy could.
  if (N->getValueType(0) == MVT::v2i32 || N->getValueType(0) == MVT::v2f32) {
    SDLoc DL(N);
    SDValue Ops[] = {
        CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
        N->getOperand(0), CurDAG->getTargetConstant(sub0, DL, MVT::i32),
        N->getOperand(1), CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
    SDValue Pair(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                        N->getValueType(0), Ops),
                 0);
    ReplaceNode(N, Pair.getNode());
    return true;
  }
  const bool AsFloat = N->getValueType(0) == MVT::v4f32;
  if (N->getValueType(0) != MVT::v4i32 && !AsFloat)
    return false;
  SDLoc DL(N);
  // No bitcast on the way in: an f32 and an i32 are both one 32-bit word, and a
  // leftover `bitcast f32 -> i32` is not a node this backend selects (it aborts
  // in InstrEmitter with "This target-independent node should have been
  // selected!").
  auto Word = [&](unsigned I) -> SDValue { return N->getOperand(I); };
  SDValue Pairs[2];
  for (unsigned I = 0; I != 2; ++I) {
    SDValue Ops[] = {
        CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
        Word(2 * I), CurDAG->getTargetConstant(sub0, DL, MVT::i32),
        Word(2 * I + 1), CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
    Pairs[I] = SDValue(
        CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL, MVT::i64, Ops),
        0);
  }
  SDValue Ops[] = {
      CurDAG->getTargetConstant(LGGPU::VGPR128RegClassID, DL, MVT::i32),
      Pairs[0], CurDAG->getTargetConstant(sublo64, DL, MVT::i32), Pairs[1],
      CurDAG->getTargetConstant(subhi64, DL, MVT::i32)};
  // The quad is built directly in the destination type: a `bitcast <4 x i32> ->
  // <4 x f32>` left in the DAG is not a node this backend selects.
  EVT QuadTy = AsFloat ? EVT(MVT::v4f32) : EVT(MVT::v4i32);
  SDValue Quad(
      CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL, QuadTy, Ops), 0);
  ReplaceNode(N, Quad.getNode());
  return true;
}
