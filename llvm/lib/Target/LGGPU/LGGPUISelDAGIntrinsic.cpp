//===-- LGGPUISelDAGIntrinsic.cpp - Intrinsic instruction selection ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The target intrinsic rows.  These are the largest part of the selector: the
// matrix and dot-product intrinsics, the descriptor records, the geometry record,
// the scalar-pair extraction rows and the legacy probe intrinsics.  They were the
// middle of a 7400-line file before the split; the class they define lives in
// LGGPUISelDAGToDAG.h and the predicates they share in LGGPUISelDAGCommon.h.
//
//===----------------------------------------------------------------------===//

#include "LGGPUISelDAGToDAG.h"
#include "LGGPU.h"
#include "LGGPUISelDAGCommon.h"
#include "llvm/CodeGen/SelectionDAG.h"
#include "llvm/CodeGen/TargetOpcodes.h"
#include "llvm/IR/IntrinsicsLGGPU.h"

using namespace llvm;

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

