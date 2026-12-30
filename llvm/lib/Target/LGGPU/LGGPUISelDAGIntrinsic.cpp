//===-- LGGPUISelDAGIntrinsic.cpp - Intrinsic instruction selection ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The target intrinsic rows.  These are the largest part of the selector: the
// matrix and dot-product intrinsics, the descriptor records, the geometry
// record, the scalar-pair extraction rows and the legacy probe intrinsics. They
// were the middle of a 7400-line file before the split; the class they define
// lives in LGGPUISelDAGToDAG.h and the predicates they share in
// LGGPUISelDAGCommon.h.
//
//===----------------------------------------------------------------------===//

#include "LGGPU.h"
#include "LGGPUISelDAGCommon.h"
#include "llvm/Support/CommandLine.h"

using namespace llvm;

// Off by default: on LG200 hardware, load_s_flat_w1/w2 reads from the
// scalar/K-cache which is not coherent across back-to-back async-ring
// dispatches reusing the 0x700010800 kernarg slot (observed as unresolvable
// VRAM fault addr 0xd60d41f00 domain 8 in gemv_q4k_multi_batch and
// gemv_q6k_batch; also larger than load_v_flat_b64 when moved back to VGPRs).
static cl::opt<bool> ScalarKernarg(
    "lggpu-scalar-kernarg", cl::init(false), cl::Hidden,
    cl::desc("Load OpenCL kernarg entries with scalar flat loads "
             "(LOAD_S_FLAT_W1/W2) into SGPRs"));
#include "LGGPUISelDAGToDAG.h"
#include "llvm/CodeGen/SelectionDAG.h"
#include "llvm/CodeGen/TargetOpcodes.h"
#include "llvm/IR/IntrinsicsLGGPU.h"

using namespace llvm;

bool LGGPUDAGToDAGISel::selectIntrinsicWithChain(SDNode *N) {
  // Raw SM accesses carry a chain even though their address is an integer
  // byte offset. Keep store/load ordering; this does not assign SM to LDS.
  auto *ID = dyn_cast<ConstantSDNode>(N->getOperand(1));
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_set_exec_mask) {
    auto *Mask = dyn_cast<ConstantSDNode>(N->getOperand(2));
    if (!Mask)
      report_fatal_error("LGGPU execution mask must be a literal i32");
    SDValue Ops[] = {
        CurDAG->getTargetConstant(Mask->getZExtValue(), SDLoc(N), MVT::i32),
        N->getOperand(0)};
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::SET_EXEC_MASK, SDLoc(N),
                                          MVT::Other, Ops));
    return true;
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_workitem_id) {
    // v0 holds the lane the dispatch preloaded: 0..31, measured on hardware at
    // both a single-wave group width and 256 threads.  It is NOT a group-wide
    // work-item id, and no other register carries one either: the vendor's own
    // kernels have to claim a block from a kernel-argument table.  Anchoring
    // the copy at the entry node and marking v0 live-in is what keeps the
    // allocator from treating it as free before this point.
    MachineFunction &MF = CurDAG->getMachineFunction();
    // v0 is preloaded by the dispatch for the whole wave, so it is genuinely
    // available in every block -- and it has to be declared that way. Declaring
    // it live-in on the entry block alone is not enough: the COPY is a value
    // node anchored to the entry chain, and the scheduler may sink it into a
    // later block, where the verifier then rejects it as an undefined physical
    // register.  Observed with `for (i<256) acc += (int)(P[i] & 255u);`, which
    // failed with "%N:vgpr = COPY $v0" in the .exit block while the
    // float-accumulating version of the same loop compiled, because only the
    // integer form's copy got sunk.
    // LGGPURegisterInfo reserves v0 for exactly these functions, so the blanket
    // live-in is legal: the machine verifier rejects an *allocatable* live-in
    // on a non-entry block, and every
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
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                     N->getOperand(0)};
    ReplaceNode(N, CurDAG->getMachineNode(
                       LGGPU::V_THREADID_U32, SDLoc(N),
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
    ReplaceNode(N, CurDAG->getMachineNode(
                       LGGPU::READ_ENV_REG, DL,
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
    // The field is six bits wide -- the assembler encodes s40 and s63 without
    // complaint -- so the old s0-s31 limit was guessing, not encoding.  The
    // vendor's kernel reads s40-s43 before writing them, which is above that
    // limit and out of reach because of it.
    if (Sel->getZExtValue() > 63)
      report_fatal_error("LGGPU user SGPR read covers s0-s63 only");
    SDValue Ops[] = {
        CurDAG->getTargetConstant(uint32_t(Sel->getZExtValue()), DL, MVT::i32),
        N->getOperand(0)};
    ReplaceNode(N, CurDAG->getMachineNode(
                       LGGPU::READ_SGPR, DL,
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
    // while the measured layout (row = reg/8, col = (reg%8)/2, all 32 dwords
    // distinct, one MMA covers 32x32x16) means a kernel needs the other 31
    // words too. The index is a constant so the physical register is fixed at
    // selection time, and the call is side-effecting so its chain lands after
    // the MMA that wrote the window.
    const bool WordIsWin2 =
        ID->getZExtValue() == Intrinsic::lggpu_mma_323216_acc_win2_word;
    const bool WordIsWin3 =
        ID->getZExtValue() == Intrinsic::lggpu_mma_323216_acc_win3_word;
    const bool WordIsWin4 =
        ID->getZExtValue() == Intrinsic::lggpu_mma_323216_acc_win4_word;
    if (ID->getZExtValue() == Intrinsic::lggpu_mma_323216_acc_win_word ||
        WordIsWin2 || WordIsWin3 || WordIsWin4) {
      SDLoc DL(N);
      MachineFunction &MF = CurDAG->getMachineFunction();
      const unsigned WindowBase =
          WordIsWin4 ? LGGPU::V160
                     : (WordIsWin3 ? LGGPU::V128
                                   : (WordIsWin2 ? LGGPU::V96 : LGGPU::V64));
      if (N->getNumOperands() < 3 || !isa<ConstantSDNode>(N->getOperand(2)))
        report_fatal_error(
            "MMA323216 acc.win.word requires a constant window index", false);
      unsigned Index = cast<ConstantSDNode>(N->getOperand(2))->getZExtValue();
      if (Index > 31)
        report_fatal_error(
            "MMA323216 acc.win.word index outside the V64..V95 window", false);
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
    default:
      break;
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
        // -- the shape a wave-owned work item needs.
        // If conversion guards a load that feeds a row, so the quad arrives as
        // a select whose other arm is the placeholder for "guard false":
        // undef, or the staged zero. The tensor unit needs the load itself,
        // and the interpreter re-emits the row with one mask for the whole
        // wave, so the value is only meaningful where the guard held.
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
            // backend does not model at all.
            auto *LA = cast<LoadSDNode>(TrueArm.getNode());
            auto *LB = cast<LoadSDNode>(FalseArm.getNode());
            SDValue Ptr = CurDAG->getSelectCC(
                DL, Value.getOperand(0), Value.getOperand(1), LA->getBasePtr(),
                LB->getBasePtr(),
                cast<CondCodeSDNode>(Value.getOperand(4))->get());
            Value = CurDAG->getLoad(MVT::v4i32, DL, LA->getChain(), Ptr,
                                    LA->getMemOperand());
          } else
            break;
        }
        // The published form is a constant splat, materialised as one MOV per
        // word. A four-element BUILD_VECTOR is bound word by word instead,
        // which is what lets a kernel feed real matrix data through ordinary
        // loads. Anything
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
          // guards them sits immediately before the MMA: 17 instructions per
          // MMA, 8 of them loads.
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
          Pairs[I] = SDValue(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE,
                                                    DL, MVT::i64, Words),
                             0);
        }
        SDValue Quad[] = {
            CurDAG->getTargetConstant(LGGPU::VGPR128RegClassID, DL, MVT::i32),
            Pairs[0], CurDAG->getTargetConstant(sublo64, DL, MVT::i32),
            Pairs[1], CurDAG->getTargetConstant(subhi64, DL, MVT::i32)};
        return SDValue(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                              MVT::v4i32, Quad),
                       0);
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
      SDNode *MMA = CurDAG->getMachineNode(WinOpcode, DL,
                                           CurDAG->getVTList(MVT::Other), Ops);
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
      // unknown and no fake drain is emitted here.
      SDValue Word =
          CurDAG->getCopyFromReg(SDValue(MMA, 0), DL, WindowBase, MVT::i32);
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
    default:
      break;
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
          for (MCRegAliasIterator Alias(Reg, TRI, true); Alias.isValid();
               ++Alias) {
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
            SDValue Words[] = {CurDAG->getTargetConstant(
                                   LGGPU::VGPR64RegClassID, DL, MVT::i32),
                               Self(Self, Value.getOperand(2 * I)),
                               CurDAG->getTargetConstant(sub0, DL, MVT::i32),
                               Self(Self, Value.getOperand(2 * I + 1)),
                               CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
            Pairs[I] =
                SDValue(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                               MVT::i64, Words),
                        0);
          }
          SDValue Quad[] = {
              CurDAG->getTargetConstant(LGGPU::VGPR128RegClassID, DL, MVT::i32),
              Pairs[0], CurDAG->getTargetConstant(sublo64, DL, MVT::i32),
              Pairs[1], CurDAG->getTargetConstant(subhi64, DL, MVT::i32)};
          Result = SDValue(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE,
                                                  DL, MVT::v4i32, Quad),
                           0);
        } else if (Value.isMachineOpcode() &&
                   Value.getMachineOpcode() == TargetOpcode::REG_SEQUENCE) {
          SmallVector<SDValue, 9> Operands(Value->op_begin(), Value->op_end());
          for (unsigned I = 1; I < Operands.size(); I += 2)
            Operands[I] = Self(Self, Operands[I]);
          Result =
              SDValue(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                             Value.getValueType(), Operands),
                      0);
        } else {
          SDValue Literal = Value;
          if (Value.isMachineOpcode() &&
              Value.getMachineOpcode() == LGGPU::V_MOV_IMM_B32)
            Literal = Value.getOperand(1);
          auto *Bits = dyn_cast<ConstantSDNode>(Literal);
          if (!Bits)
            report_fatal_error("MMA323216 constant window was not selected");
          SDValue MoveOps[] = {
              CurDAG->getRegister(LGGPU::P0, MVT::i32),
              CurDAG->getTargetConstant(Bits->getZExtValue(), DL, MVT::i32),
              Chain};
          SDNode *Move = CurDAG->getMachineNode(
              LGGPU::V_MOV_IMM_B32, DL, CurDAG->getVTList(MVT::i32, MVT::Other),
              MoveOps);
          Result = SDValue(Move, 0);
          Chain = SDValue(Move, 1);
        }
        Staged[Value] = Result;
        return Result;
      };
      SDValue B = Stage(Stage, N->getOperand(3));
      SDValue A = Stage(Stage, N->getOperand(2));
      SDValue C = Stage(Stage, N->getOperand(4));
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                       A,
                       B,
                       C,
                       CurDAG->getRegisterMask(Mask),
                       Chain};
      // InstrEmitter maps this value to the descriptor's implicit V64
      // definition and keeps it live. No guessed vector result width is
      // exposed; the register mask kills all other vector state.
      ReplaceNode(
          N, CurDAG->getMachineNode(
                 Opcode, DL, CurDAG->getVTList(MVT::i32, MVT::Other), Ops));
      return true;
    }
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_opencl_barrier) {
    if (!CurDAG->getMachineFunction().getFunction().hasFnAttribute(
            "lggpu-opencl-kernarg-base"))
      report_fatal_error("OpenCL barrier requires the native single-wave ABI",
                         false);
    // All work-items of this group execute this instruction together: native
    // groups are at most one wave, with no divergent control admitted. CHECK
    // finishes earlier flat/global/local accesses before the next phase.
    SDValue Ops[] = {CurDAG->getTargetConstant(15, SDLoc(N), MVT::i32),
                     N->getOperand(0)};
    ReplaceNode(
        N, CurDAG->getMachineNode(LGGPU::CHECK, SDLoc(N), MVT::Other, Ops));
    return true;
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_barrier) {
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::BARRIER, SDLoc(N), MVT::Other,
                                          N->getOperand(0)));
    return true;
  }

  if (ID && (ID->getZExtValue() == Intrinsic::lggpu_perm_sm_i32 ||
             ID->getZExtValue() == Intrinsic::lggpu_bperm_sm_i32)) {
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(2),
                     N->getOperand(3), N->getOperand(0)};
    unsigned Opcode = ID->getZExtValue() == Intrinsic::lggpu_perm_sm_i32
                          ? LGGPU::V_PERM_SM_B32
                          : LGGPU::V_BPERM_SM_B32;
    ReplaceNode(
        N, CurDAG->getMachineNode(
               Opcode, SDLoc(N), CurDAG->getVTList(MVT::i32, MVT::Other), Ops));
    return true;
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_getpc) {
    // A real scalar pair is defined, including the high word. The chain
    // prevents commoning two observations at different code positions.
    ReplaceNode(N,
                CurDAG->getMachineNode(LGGPU::GETPC, SDLoc(N),
                                       CurDAG->getVTList(MVT::i64, MVT::Other),
                                       N->getOperand(0)));
    return true;
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_nop) {
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::NOP, SDLoc(N), MVT::Other,
                                          N->getOperand(0)));
    return true;
  }
  if (selectScalarFlatLoad(N, ID))
    return true;
  unsigned BufferOpcode = 0;
  // True for the *_off intrinsics: their operand 1 is the immediate byte offset
  // that belongs in the instruction's $uo12 field.
  bool OffsetFromOperand = false;
  // True for the *_off_idx intrinsics: operand 2 is a per-lane byte index that
  // the instruction adds with idxen set.  This is what a kernel whose operand
  // base differs per lane needs: the descriptor itself is an SGPR quad and
  // therefore wave-uniform, so a lane-varying base cannot live in it at all --
  // selecting one anyway is what made the fp32 GEMM take a VM protection fault
  // on hardware.  Flat loads have no such split; the buffer form does, and the
  // ISA defines the address as descriptor base + constant offset (offen) +
  // per-lane index (idxen).
  bool IndexFromOperand = false;
  if (ID) {
    switch (ID->getZExtValue()) {
    case Intrinsic::lggpu_load_scalar_buffer_w8:
      BufferOpcode = LGGPU::LOAD_S_BUFF_W8;
      break;
    case Intrinsic::lggpu_load_scalar_buffer_w16:
      BufferOpcode = LGGPU::LOAD_S_BUFF_W16;
      break;
    case Intrinsic::lggpu_load_scalar_buffer_w4:
      BufferOpcode = LGGPU::LOAD_S_BUFF_W4;
      break;
    case Intrinsic::lggpu_load_scalar_buffer_w1:
      BufferOpcode = LGGPU::LOAD_S_BUFF_W1;
      break;
    case Intrinsic::lggpu_load_scalar_buffer_w2:
      BufferOpcode = LGGPU::LOAD_S_BUFF_W2;
      break;
    case Intrinsic::lggpu_store_buffer_b8:
      BufferOpcode = LGGPU::STORE_V_BUFF_B8;
      break;
    case Intrinsic::lggpu_store_buffer_b16:
      BufferOpcode = LGGPU::STORE_V_BUFF_B16;
      break;
    case Intrinsic::lggpu_atomic_buffer_add_i64:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_ADD_I64;
      break;
    case Intrinsic::lggpu_atomic_buffer_inc_i64:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_INC_U64;
      break;
    case Intrinsic::lggpu_atomic_buffer_dec_i64:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_DEC_U64;
      break;
    case Intrinsic::lggpu_atomic_buffer_sub_i64:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_SUB_I64;
      break;
    case Intrinsic::lggpu_atomic_buffer_smin_i64:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_MIN_I64;
      break;
    case Intrinsic::lggpu_atomic_buffer_smax_i64:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_MAX_I64;
      break;
    case Intrinsic::lggpu_atomic_buffer_umin_i64:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_MIN_U64;
      break;
    case Intrinsic::lggpu_atomic_buffer_umax_i64:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_MAX_U64;
      break;
    case Intrinsic::lggpu_atomic_buffer_swap_i64:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_SWAP_B64;
      break;
    case Intrinsic::lggpu_atomic_buffer_and_i64:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_AND_B64;
      break;
    case Intrinsic::lggpu_atomic_buffer_or_i64:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_OR_B64;
      break;
    case Intrinsic::lggpu_atomic_buffer_xor_i64:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_XOR_B64;
      break;
    case Intrinsic::lggpu_atomic_buffer_cmpswap_i64:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_CMPSWAP_B64;
      break;
    case Intrinsic::lggpu_atomic_buffer_cmpswap_i32:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_CMPSWAP_B32;
      break;
    case Intrinsic::lggpu_atomic_buffer_add_i32:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_ADD_I32;
      break;
    case Intrinsic::lggpu_atomic_buffer_inc_i32:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_INC_U32;
      break;
    case Intrinsic::lggpu_atomic_buffer_dec_i32:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_DEC_U32;
      break;
    case Intrinsic::lggpu_atomic_buffer_sub_i32:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_SUB_I32;
      break;
    case Intrinsic::lggpu_atomic_buffer_smin_i32:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_MIN_I32;
      break;
    case Intrinsic::lggpu_atomic_buffer_smax_i32:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_MAX_I32;
      break;
    case Intrinsic::lggpu_atomic_buffer_umin_i32:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_MIN_U32;
      break;
    case Intrinsic::lggpu_atomic_buffer_umax_i32:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_MAX_U32;
      break;
    case Intrinsic::lggpu_atomic_buffer_swap_i32:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_SWAP_B32;
      break;
    case Intrinsic::lggpu_atomic_buffer_and_i32:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_AND_B32;
      break;
    case Intrinsic::lggpu_atomic_buffer_or_i32:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_OR_B32;
      break;
    case Intrinsic::lggpu_atomic_buffer_xor_i32:
      BufferOpcode = LGGPU::ATOMIC_V_BUFF_XOR_B32;
      break;
    case Intrinsic::lggpu_store_buffer_fmtdesc_c1:
      BufferOpcode = LGGPU::STORE_V_BUFF_FMTDESC_C1;
      break;
    case Intrinsic::lggpu_store_buffer_fmtdesc_c2:
      BufferOpcode = LGGPU::STORE_V_BUFF_FMTDESC_C2;
      break;
    case Intrinsic::lggpu_store_buffer_fmtdesc_c3:
      BufferOpcode = LGGPU::STORE_V_BUFF_FMTDESC_C3;
      break;
    case Intrinsic::lggpu_store_buffer_fmtdesc_c4:
      BufferOpcode = LGGPU::STORE_V_BUFF_FMTDESC_C4;
      break;
    case Intrinsic::lggpu_store_buffer_b128:
      BufferOpcode = LGGPU::STORE_V_BUFF_B128;
      break;
    case Intrinsic::lggpu_store_buffer_b96:
      BufferOpcode = LGGPU::STORE_V_BUFF_B96;
      break;
    case Intrinsic::lggpu_store_buffer_b64:
      BufferOpcode = LGGPU::STORE_V_BUFF_B64;
      break;
    case Intrinsic::lggpu_store_buffer_b32:
      BufferOpcode = LGGPU::STORE_V_BUFF_B32;
      break;
    case Intrinsic::lggpu_load_buffer_b96:
      BufferOpcode = LGGPU::LOAD_V_BUFF_B96;
      break;
    case Intrinsic::lggpu_load_buffer_b128:
      BufferOpcode = LGGPU::LOAD_V_BUFF_B128;
      break;
    case Intrinsic::lggpu_load_buffer_b64:
      BufferOpcode = LGGPU::LOAD_V_BUFF_B64;
      break;
    case Intrinsic::lggpu_load_buffer_b32:
      BufferOpcode = LGGPU::LOAD_V_BUFF_B32;
      break;
    // The *_off forms carry an immediate byte offset that the instruction
    // writes into $uo12, so a lane's operands need no address arithmetic.
    // OffsetZeroStays is false for them, which is what makes the
    // selection below read the offset from operand 1 instead of hardcoding 0.
    case Intrinsic::lggpu_load_buffer_b128_off_idx:
      BufferOpcode = LGGPU::LOAD_V_BUFF_B128;
      OffsetFromOperand = true;
      IndexFromOperand = true;
      break;
    case Intrinsic::lggpu_load_buffer_b128_off:
      BufferOpcode = LGGPU::LOAD_V_BUFF_B128;
      OffsetFromOperand = true;
      break;
    case Intrinsic::lggpu_load_buffer_b64_off:
      BufferOpcode = LGGPU::LOAD_V_BUFF_B64;
      OffsetFromOperand = true;
      break;
    case Intrinsic::lggpu_load_buffer_b32_off:
      BufferOpcode = LGGPU::LOAD_V_BUFF_B32;
      OffsetFromOperand = true;
      break;
    case Intrinsic::lggpu_load_buffer_fmtdesc_c2:
      BufferOpcode = LGGPU::LOAD_V_BUFF_FMTDESC_C2;
      break;
    case Intrinsic::lggpu_load_buffer_fmtdesc_c3:
      BufferOpcode = LGGPU::LOAD_V_BUFF_FMTDESC_C3;
      break;
    case Intrinsic::lggpu_load_buffer_fmtdesc_c4:
      BufferOpcode = LGGPU::LOAD_V_BUFF_FMTDESC_C4;
      break;
    case Intrinsic::lggpu_load_buffer_fmtdesc_c1:
      BufferOpcode = LGGPU::LOAD_V_BUFF_FMTDESC_C1;
      break;
    case Intrinsic::lggpu_load_buffer_u8:
      BufferOpcode = LGGPU::LOAD_V_BUFF_U8;
      break;
    case Intrinsic::lggpu_load_buffer_i8:
      BufferOpcode = LGGPU::LOAD_V_BUFF_I8;
      break;
    case Intrinsic::lggpu_load_buffer_u16:
      BufferOpcode = LGGPU::LOAD_V_BUFF_U16;
      break;
    case Intrinsic::lggpu_load_buffer_i16:
      BufferOpcode = LGGPU::LOAD_V_BUFF_I16;
      break;
    default:
      break;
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
    const bool Atomic = AtomicCmp32 || AtomicNoBl2 || Atomic64 ||
                        BufferOpcode == LGGPU::ATOMIC_V_BUFF_ADD_I32 ||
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
    const bool FormattedStore =
        BufferOpcode == LGGPU::STORE_V_BUFF_FMTDESC_C1 ||
        BufferOpcode == LGGPU::STORE_V_BUFF_FMTDESC_C2 ||
        BufferOpcode == LGGPU::STORE_V_BUFF_FMTDESC_C3 ||
        BufferOpcode == LGGPU::STORE_V_BUFF_FMTDESC_C4;
    const bool Store = FormattedStore ||
                       BufferOpcode == LGGPU::STORE_V_BUFF_B128 ||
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
      // A descriptor that was legalised before selection no longer arrives as
      // the descriptor intrinsic: the three-operand form measured descop=52
      // with two operands, i.e. the 128-bit value was split and
      // re-concatenated.  Any 128-bit vector in this operand position is the
      // descriptor -- nothing else is passed there -- so accept it and let the
      // register class check decide whether it can be materialised.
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
        ReplaceNode(N, CurDAG->getMachineNode(
                           BufferOpcode, DL,
                           CurDAG->getVTList(N->getValueType(0), MVT::Other),
                           Ops));
        return true;
      }
      if (BufferOpcode == LGGPU::ATOMIC_V_BUFF_CMPSWAP_B64) {
        // This opcode has no VQ operand. The tied destination quad holds
        // compare in its low pair and replacement in its high pair.
        SDValue SeqOps[] = {
            CurDAG->getTargetConstant(LGGPU::VGPR128RegClassID, DL, MVT::i32),
            N->getOperand(3), CurDAG->getTargetConstant(sublo64, DL, MVT::i32),
            N->getOperand(4), CurDAG->getTargetConstant(subhi64, DL, MVT::i32)};
        SDValue Data(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                            MVT::v4i32, SeqOps),
                     0);
        SDValue CmpOps[] = {
            CurDAG->getRegister(LGGPU::P0, MVT::i32),
            Descriptor,
            CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
            CurDAG->getTargetConstant(0, DL, MVT::i32), // offset
            CurDAG->getTargetConstant(0, DL, MVT::i32), // offen
            CurDAG->getTargetConstant(0, DL, MVT::i32), // idxen
            CurDAG->getTargetConstant(1, DL, MVT::i32), // bl1
            CurDAG->getTargetConstant(0, DL, MVT::i32), // bl2
            Data,
            N->getOperand(0)};
        SDNode *Quad = CurDAG->getMachineNode(
            BufferOpcode, DL, CurDAG->getVTList(MVT::v4i32, MVT::Other),
            CmpOps);
        // Only the old 64-bit cell is defined by our IR contract.
        SDValue Old = CurDAG->getTargetExtractSubreg(sublo64, DL, MVT::i64,
                                                     SDValue(Quad, 0));
        CurDAG->ReplaceAllUsesOfValueWith(SDValue(N, 0), Old);
        CurDAG->ReplaceAllUsesOfValueWith(SDValue(N, 1), SDValue(Quad, 1));
        CurDAG->RemoveDeadNode(N);
        return true;
      }
      SmallVector<SDValue, 10> Ops = {CurDAG->getRegister(LGGPU::P0, MVT::i32)};
      if (BufferOpcode == LGGPU::STORE_V_BUFF_B128 ||
          BufferOpcode == LGGPU::STORE_V_BUFF_FMTDESC_C4) {
        // VGPR128 consists of two whole pairs. Keep all four data words
        // live through allocation; no ignored or fabricated fourth word.
        SDValue SeqOps[] = {
            CurDAG->getTargetConstant(LGGPU::VGPR128RegClassID, DL, MVT::i32),
            N->getOperand(3), CurDAG->getTargetConstant(sublo64, DL, MVT::i32),
            N->getOperand(4), CurDAG->getTargetConstant(subhi64, DL, MVT::i32)};
        Ops.push_back(SDValue(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE,
                                                     DL, MVT::v4i32, SeqOps),
                              0));
      } else if (BufferOpcode == LGGPU::STORE_V_BUFF_B96 ||
                 BufferOpcode == LGGPU::STORE_V_BUFF_FMTDESC_C3) {
        // B96 consumes exactly three live vector words. Split the caller's
        // low pair into the VGPR96 direct subregisters, then append word 2.
        SDValue Low = N->getOperand(3);
        SDValue SeqOps[] = {
            CurDAG->getTargetConstant(LGGPU::VGPR96RegClassID, DL, MVT::i32),
            CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32, Low),
            CurDAG->getTargetConstant(sub0, DL, MVT::i32),
            CurDAG->getTargetExtractSubreg(sub1, DL, MVT::i32, Low),
            CurDAG->getTargetConstant(sub1, DL, MVT::i32),
            N->getOperand(4),
            CurDAG->getTargetConstant(sub2, DL, MVT::i32)};
        Ops.push_back(SDValue(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE,
                                                     DL, MVT::v3i32, SeqOps),
                              0));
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
        // Byte and wide formatted-descriptor forms have no VQ operand. Their
        // public assembly template selects the tested bit27-set mode; do not
        // invent a vector address. vq8 is the per-lane vector address the
        // hardware adds when idxen is set.  The plain forms leave it
        // IMPLICIT_DEF; the *_off_idx form supplies the lane's own byte offset
        // here, which is the only place a lane-varying value can go.
        Ops.push_back(IndexFromOperand ? N->getOperand(4)
                                       : SDValue(CurDAG->getMachineNode(
                                                     TargetOpcode::IMPLICIT_DEF,
                                                     DL, MVT::i32),
                                                 0));
      // $uo12 is the byte offset the instruction adds to the descriptor base.
      // The offset-zero forms keep the 0 this backend has always emitted; the
      // *_off forms take it from their immediate operand, which is what lets an
      // inner loop address its operands without building a 64-bit address.
      // The offset operand has to reach the encoder as a target constant: $uo12
      // is an immediate field, and handing it a generic i32 value asserts
      // later. The intrinsic marks it ImmArg, so a non-constant here is a
      // caller bug and is reported as one.
      SDValue ByteOffset = CurDAG->getTargetConstant(0, DL, MVT::i32);
      if (OffsetFromOperand) {
        // Operand layout of a chained intrinsic node: 0 = chain, 1 = intrinsic
        // id, 2 = descriptor, 3 = the immediate offset.  Reading operand 1 here
        // would take the id.
        auto *Off = dyn_cast<ConstantSDNode>(N->getOperand(3));
        if (!Off)
          report_fatal_error(
              "lggpu load_buffer_*_off requires a constant offset");
        ByteOffset =
            CurDAG->getTargetConstant(Off->getZExtValue(), DL, MVT::i32);
      }
      // rk8 is the per-lane index the hardware adds when idxen is set.  The
      // plain forms keep it as ZERO with idxen clear, which is why a
      // lane-varying base could not be expressed. The field only accepts a
      // vector register: an index that arrives in another class has to be
      // copied, which the encoder otherwise rejects with "register class not
      // allowed in offset source". rk8 is a SCALAR offset field (the encoder
      // accepts only s0..s255 there), so it stays ZERO; the per-lane index is
      // the vector address operand vq8, which the plain forms fill with
      // IMPLICIT_DEF further down.
      SDValue IndexReg = CurDAG->getRegister(LGGPU::ZERO, MVT::i32);
      Ops.append(
          {Descriptor, IndexReg, ByteOffset,
           // offen: the vendor's own buffer rows all carry it set, and with
           // it clear the hardware may ignore the immediate offset entirely
           // (wrong results with offen(0)).
           CurDAG->getTargetConstant(OffsetFromOperand ? 1 : 0, DL, MVT::i32),
           // idxen stays clear on purpose.  The vendor's own rows never set it:
           // their vq8 holds the same VGPR in every row and their rk8 is
           // sometimes an SGPR, so the vector operand is added unconditionally
           // and idxen names a different index source.  Setting it here made
           // the per-lane index have no effect at all, which is what the unit
           // probe measured.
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
        SDNode *Pair = CurDAG->getMachineNode(
            BufferOpcode, DL, CurDAG->getVTList(MVT::i64, MVT::Other), Ops);
        SDValue Old = CurDAG->getTargetExtractSubreg(sub0, DL, MVT::i32,
                                                     SDValue(Pair, 0));
        CurDAG->ReplaceAllUsesOfValueWith(SDValue(N, 0), Old);
        CurDAG->ReplaceAllUsesOfValueWith(SDValue(N, 1), SDValue(Pair, 1));
        CurDAG->RemoveDeadNode(N);
        return true;
      }
      if (Store)
        ReplaceNode(N,
                    CurDAG->getMachineNode(BufferOpcode, DL, MVT::Other, Ops));
      else
        ReplaceNode(N, CurDAG->getMachineNode(
                           BufferOpcode, DL,
                           CurDAG->getVTList(N->getValueType(0), MVT::Other),
                           Ops));
      return true;
    }
  }
  if (ID && (ID->getZExtValue() == Intrinsic::lggpu_atomic_sm_cmpswap_i32 ||
             ID->getZExtValue() == Intrinsic::lggpu_atomic_sm_cmpswap_i64)) {
    // Wire order is compare, byte offset, replacement, old-value result.
    // The result is supplied by the machine output, not a tied input.
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(3),
                     N->getOperand(2), N->getOperand(4), N->getOperand(0)};
    unsigned Opcode = N->getValueType(0) == MVT::i64
                          ? LGGPU::ATOMIC_SM_CMPSWAP_EQ_U64
                          : LGGPU::ATOMIC_SM_CMPSWAP_EQ_U32;
    ReplaceNode(N, CurDAG->getMachineNode(
                       Opcode, SDLoc(N),
                       CurDAG->getVTList(N->getValueType(0), MVT::Other), Ops));
    return true;
  }
  unsigned LoadOpcode = 0, StoreOpcode = 0, AtomicOpcode = 0;
  if (ID) {
    switch (ID->getZExtValue()) {
    case Intrinsic::lggpu_load_sm_i64:
      LoadOpcode = LGGPU::LOAD_SM_B64;
      break;
    case Intrinsic::lggpu_load_sm_swizzle_i64:
      LoadOpcode = LGGPU::LOAD_SM_SWIZZLE_B64;
      break;
    case Intrinsic::lggpu_store_sm_swizzle_i64:
      StoreOpcode = LGGPU::STORE_SM_SWIZZLE_B64;
      break;
    case Intrinsic::lggpu_copy_sm_from_global:
    case Intrinsic::lggpu_copy_sm_to_global: {
      auto *Imm = dyn_cast<ConstantSDNode>(N->getOperand(3));
      if (!Imm || Imm->getZExtValue() > 0xffu)
        report_fatal_error(
            "copy_sm imm8 offset must be an integer constant in [0, 255]",
            false);
      SDLoc DL(N);
      unsigned Opc =
          ID->getZExtValue() == Intrinsic::lggpu_copy_sm_from_global
              ? LGGPU::COPY_SM_FROM_GLOBAL
              : LGGPU::COPY_SM_TO_GLOBAL;
      SDValue Ops[] = {
          CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(2),
          CurDAG->getTargetConstant(Imm->getZExtValue(), DL, MVT::i32),
          N->getOperand(0)};
      ReplaceNode(N, CurDAG->getMachineNode(Opc, DL, MVT::Other, Ops));
      return true;
    }
    case Intrinsic::lggpu_store_sm_i64:
      StoreOpcode = LGGPU::STORE_SM_B64;
      break;
    case Intrinsic::lggpu_load_sm_i32:
      LoadOpcode = LGGPU::LOAD_SM_B32;
      break;
    case Intrinsic::lggpu_load_sm_matrix_x2:
      // Two native result words, not a conventional 64-bit memory load.
      // The shared path preserves the address word, predicate and chain.
      LoadOpcode = LGGPU::LOAD_SM_MATRIX_X2;
      break;
    case Intrinsic::lggpu_load_sm_matrix_x4: {
      // Four consecutive planes into one 128-bit tuple with an 8-bit swizzle
      // immediate in INST_HI[7:0] (verified on LG200 KCD direct: 0x00/0x80
      // unswizzled, 0x01/0x02/0x04 cyclic 16 B-chunk shift with P = 2*imm8).
      auto *Imm = dyn_cast<ConstantSDNode>(N->getOperand(3));
      if (!Imm || Imm->getZExtValue() > 0xffu)
        return false;
      SDValue Ops[] = {
          CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(2),
          CurDAG->getTargetConstant(Imm->getZExtValue(), SDLoc(N), MVT::i32),
          N->getOperand(0)};
      ReplaceNode(N, CurDAG->getMachineNode(
                         LGGPU::LOAD_SM_MATRIX_X4, SDLoc(N),
                         CurDAG->getVTList(N->getValueType(0), MVT::Other),
                         Ops));
      return true;
    }
    case Intrinsic::lggpu_load_sm_matrix_x1:
      // Native address word, not an LLVM pointer. Keep the incoming memory
      // chain and predicate; the completion pass waits before consumers.
      LoadOpcode = LGGPU::LOAD_SM_MATRIX_X1;
      break;
    case Intrinsic::lggpu_load_sm_u8:
      LoadOpcode = LGGPU::LOAD_SM_U8;
      break;
    case Intrinsic::lggpu_load_sm_i8:
      LoadOpcode = LGGPU::LOAD_SM_I8;
      break;
    case Intrinsic::lggpu_load_sm_u16:
      LoadOpcode = LGGPU::LOAD_SM_U16;
      break;
    case Intrinsic::lggpu_load_sm_i16:
      LoadOpcode = LGGPU::LOAD_SM_I16;
      break;
    case Intrinsic::lggpu_store_sm_i32:
      StoreOpcode = LGGPU::STORE_SM_B32;
      break;
    case Intrinsic::lggpu_store_sm_i8:
      StoreOpcode = LGGPU::STORE_SM_B8;
      break;
    case Intrinsic::lggpu_store_sm_i16:
      StoreOpcode = LGGPU::STORE_SM_B16;
      break;
    case Intrinsic::lggpu_atomic_sm_and_i64:
      AtomicOpcode = LGGPU::ATOMIC_SM_AND_B64;
      break;
    case Intrinsic::lggpu_atomic_sm_or_i64:
      AtomicOpcode = LGGPU::ATOMIC_SM_OR_B64;
      break;
    case Intrinsic::lggpu_atomic_sm_xor_i64:
      AtomicOpcode = LGGPU::ATOMIC_SM_XOR_B64;
      break;
    case Intrinsic::lggpu_atomic_sm_swap_i64:
      AtomicOpcode = LGGPU::ATOMIC_SM_SWAP_B64;
      break;
    case Intrinsic::lggpu_atomic_sm_smin_i64:
      AtomicOpcode = LGGPU::ATOMIC_SM_MIN_I64;
      break;
    case Intrinsic::lggpu_atomic_sm_smax_i64:
      AtomicOpcode = LGGPU::ATOMIC_SM_MAX_I64;
      break;
    case Intrinsic::lggpu_atomic_sm_umin_i64:
      AtomicOpcode = LGGPU::ATOMIC_SM_MIN_U64;
      break;
    case Intrinsic::lggpu_atomic_sm_umax_i64:
      AtomicOpcode = LGGPU::ATOMIC_SM_MAX_U64;
      break;
    case Intrinsic::lggpu_atomic_sm_inc_i64:
      AtomicOpcode = LGGPU::ATOMIC_SM_INC_U64;
      break;
    case Intrinsic::lggpu_atomic_sm_dec_i64:
      AtomicOpcode = LGGPU::ATOMIC_SM_DEC_U64;
      break;
    case Intrinsic::lggpu_atomic_sm_sub_i64:
      AtomicOpcode = LGGPU::ATOMIC_SM_SUB_U64;
      break;
    case Intrinsic::lggpu_atomic_sm_add_i64:
      AtomicOpcode = LGGPU::ATOMIC_SM_ADD_U64;
      break;
    case Intrinsic::lggpu_atomic_sm_add_i32:
      AtomicOpcode = LGGPU::ATOMIC_SM_ADD_U32;
      break;
    case Intrinsic::lggpu_atomic_sm_and_i32:
      AtomicOpcode = LGGPU::ATOMIC_SM_AND_B32;
      break;
    case Intrinsic::lggpu_atomic_sm_or_i32:
      AtomicOpcode = LGGPU::ATOMIC_SM_OR_B32;
      break;
    case Intrinsic::lggpu_atomic_sm_xor_i32:
      AtomicOpcode = LGGPU::ATOMIC_SM_XOR_B32;
      break;
    case Intrinsic::lggpu_atomic_sm_swap_i32:
      AtomicOpcode = LGGPU::ATOMIC_SM_SWAP_B32;
      break;
    case Intrinsic::lggpu_atomic_sm_smin_i32:
      AtomicOpcode = LGGPU::ATOMIC_SM_MIN_I32;
      break;
    case Intrinsic::lggpu_atomic_sm_smax_i32:
      AtomicOpcode = LGGPU::ATOMIC_SM_MAX_I32;
      break;
    case Intrinsic::lggpu_atomic_sm_umin_i32:
      AtomicOpcode = LGGPU::ATOMIC_SM_MIN_U32;
      break;
    case Intrinsic::lggpu_atomic_sm_umax_i32:
      AtomicOpcode = LGGPU::ATOMIC_SM_MAX_U32;
      break;
    case Intrinsic::lggpu_atomic_sm_inc_i32:
      AtomicOpcode = LGGPU::ATOMIC_SM_INC_U32;
      break;
    case Intrinsic::lggpu_atomic_sm_dec_i32:
      AtomicOpcode = LGGPU::ATOMIC_SM_DEC_U32;
      break;
    case Intrinsic::lggpu_atomic_sm_sub_i32:
      AtomicOpcode = LGGPU::ATOMIC_SM_SUB_U32;
      break;
    default:
      break;
    }
  }
  if (AtomicOpcode) {
    // Native SM atomic operands are address, data, then the old-value
    // destination. The machine result supplies that last register.
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(2),
                     N->getOperand(3), N->getOperand(0)};
    ReplaceNode(N, CurDAG->getMachineNode(
                       AtomicOpcode, SDLoc(N),
                       CurDAG->getVTList(N->getValueType(0), MVT::Other), Ops));
    return true;
  }
  if (LoadOpcode) {
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(2),
                     N->getOperand(0)};
    ReplaceNode(N, CurDAG->getMachineNode(
                       LoadOpcode, SDLoc(N),
                       CurDAG->getVTList(N->getValueType(0), MVT::Other), Ops));
    return true;
  }
  if (StoreOpcode) {
    // ISA operand order is data, address; intrinsic order is offset, data.
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(3),
                     N->getOperand(2), N->getOperand(0)};
    ReplaceNode(N,
                CurDAG->getMachineNode(StoreOpcode, SDLoc(N), MVT::Other, Ops));
    return true;
  }
  return false;
}

bool LGGPUDAGToDAGISel::selectIntrinsicWithoutChain(SDNode *N) {
  // Target intrinsics retain explicit hardware semantics instead of
  // pretending to be ordinary arithmetic or a software function call.
  auto *ID = dyn_cast<ConstantSDNode>(N->getOperand(0));
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_dp4a) {
    // Emitted by LGGPUDot4.  This is a WO_CHAIN node, so the arguments start at
    // operand 1: <wordA, wordB, signednessPair>.  GA11 is the zero register
    // because the instruction table documents dp4a as a pure product sum, and
    // LO[23:16] is left selecting s0 by the caller.
    auto *Kind = dyn_cast<ConstantSDNode>(N->getOperand(3));
    unsigned Row = LGGPU::V_DP4A_I8_U8_I32;
    if (Kind)
      switch (Kind->getZExtValue()) {
      case 0:
        Row = LGGPU::V_DP4A_U8_U8_I32;
        break;
      case 1:
        Row = LGGPU::V_DP4A_U8_I8_I32;
        break;
      case 2:
        Row = LGGPU::V_DP4A_I8_U8_I32;
        break;
      default:
        Row = LGGPU::V_DP4A_I8_I8_I32;
        break;
      }
    SDLoc DL(N);
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                     N->getOperand(1),
                     N->getOperand(2),
                     CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(Row, DL, MVT::i32, Ops));
    return true;
  }
  // No case for lggpu_cvt_f16_i16 / u16 on purpose.  Their intrinsic
  // declarations exist, but the ISA table records for v_fcvt_f16_i16 that on
  // this silicon the destination register is NOT written ("A pre-loaded
  // 0xa5a5a5a5 survives every vector of this row on both pipes"), so a native
  // row for them would expose an instruction measured to do nothing.  Generic
  // casts keep using the f32 expansion, and
  // test/Phase2/unsupported/native_half_{i16,u16}.ll pin the refusal.  I wired
  // these two up on 2026-11-08 without reading that row and had to revert it
  // the same day; the reservation is in the ISA row, not the .td.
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
          0,  4,  8,  12, 16, 20, // global offsets x/y/z
          24, 32, 40,             // group offsets x/y/z
          48, 52, 56, 60, 64, 68, // global sizes x/y/z
          72, 76, 80,             // number of groups x/y/z
          84,                     // work_dim (low byte) + chunk
          88, 92, 96,             // local sizes x/y/z
          84};                    // packed work_dim/chunk word
      SDLoc DL(N);
      uint64_t TargetAddress = Address + Words[Slot->getZExtValue()];
      SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
      SDValue Addr;
      if (F.hasFnAttribute("lggpu-opencl-kernarg-dynamic")) {
        // ABI 6: the record is at s6:s7 + the offset the attribute carries.
        // Measured on hardware: 0x00010000:0x00000007 for slot 0,
        // 0x00080000:0x00000007 for slot 1. The flat row's address operand is a
        // VGPR pair, so copy the
        // two scalar halves in and add the offset there. The kernel never
        // writes s6/s7 and both are reserved in this mode, so the copies read
        // the dispatch's own values.
        auto MoveReg = [&](unsigned Reg) {
          SDValue Ops[] = {Pred, CurDAG->getRegister(Reg, MVT::i32),
                           CurDAG->getTargetConstant(0, DL, MVT::i32),
                           CurDAG->getTargetConstant(0, DL, MVT::i32)};
          return SDValue(
              CurDAG->getMachineNode(LGGPU::V_MOV_B32, DL, MVT::i32, Ops), 0);
        };
        auto MoveImm = [&](uint32_t Word) {
          SDValue Ops[] = {Pred, CurDAG->getTargetConstant(Word, DL, MVT::i32)};
          return SDValue(
              CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, MVT::i32, Ops),
              0);
        };
        SDValue Mod2 = CurDAG->getTargetConstant(0, DL, MVT::i32);
        SDValue Clmp1 = CurDAG->getTargetConstant(0, DL, MVT::i32);
        SDValue LowOps[] = {Pred, MoveReg(LGGPU::S6),
                            MoveImm(uint32_t(TargetAddress)), Mod2, Clmp1};
        SDNode *LowAdd = CurDAG->getMachineNode(
            LGGPU::V_ADD_U32, DL, CurDAG->getVTList(MVT::i32, MVT::i32),
            LowOps);
        SDValue Carry(LowAdd, 1);
        SDValue HighOps[] = {Pred,
                             MoveReg(LGGPU::S7),
                             MoveImm(uint32_t(TargetAddress >> 32)),
                             Carry,
                             Mod2,
                             Clmp1};
        SDNode *HighAdd =
            CurDAG->getMachineNode(LGGPU::V_ADDC_U32, DL, MVT::i32, HighOps);
        SDValue PairOps[] = {
            CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
            SDValue(LowAdd, 0), CurDAG->getTargetConstant(sub0, DL, MVT::i32),
            SDValue(HighAdd, 0), CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
        Addr = SDValue(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                              MVT::i64, PairOps),
                       0);
      } else {
        // The address is a compile-time constant; materialize its two words
        // explicitly, exactly as type legalization does for an argument load.
        auto Move = [&](uint32_t Word) {
          SDValue Ops[] = {Pred, CurDAG->getTargetConstant(Word, DL, MVT::i32)};
          return SDValue(
              CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, MVT::i32, Ops),
              0);
        };
        SDValue PairOps[] = {
            CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
            Move(uint32_t(TargetAddress)),
            CurDAG->getTargetConstant(sub0, DL, MVT::i32),
            Move(uint32_t(TargetAddress >> 32)),
            CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
        Addr = SDValue(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                              MVT::i64, PairOps),
                       0);
      }
      SDValue Scalar = CurDAG->getRegister(LGGPU::S20, MVT::i32);
      SDValue Ops[] = {Pred,
                       Addr,
                       Scalar,
                       CurDAG->getTargetConstant(1, DL, MVT::i32),
                       CurDAG->getTargetConstant(0, DL, MVT::i32),
                       CurDAG->getEntryNode()};
      MachineSDNode *Res =
          CurDAG->getMachineNode(LGGPU::LOAD_V_FLAT_B32, DL,
                                 CurDAG->getVTList(MVT::i32, MVT::Other), Ops);
      ReplaceNode(N, Res);
      return true;
    }
    if (!F.hasFnAttribute("lggpu-opencl-geometry") || !Slot ||
        Slot->getZExtValue() >= 7)
      report_fatal_error("LGGPU geometry requires the native OpenCL v3 ABI",
                         false);
    static const unsigned Registers[] = {LGGPU::V120, LGGPU::V121, LGGPU::V122,
                                         LGGPU::V123, LGGPU::V124, LGGPU::V125,
                                         LGGPU::V126};
    unsigned Reg = Registers[Slot->getZExtValue()];
    if (!MF.front().isLiveIn(Reg))
      MF.front().addLiveIn(Reg);
    SDValue Value =
        CurDAG->getCopyFromReg(CurDAG->getEntryNode(), SDLoc(N), Reg, MVT::i32);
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
    // ordinary loads, and that shape is not correct on this board yet.
    auto emitKernargLoad = [&](SDLoc DL, SDValue Pred, SDValue Addr,
                               uint64_t ByteOff,
                               bool AddrIsScalar = false,
                               uint32_t ImmOff = 0) -> MachineSDNode * {
      if (ScalarKernarg) {
        SDValue SAddr = AddrIsScalar ? Addr : readFirstLaneI64(Addr, DL);
        SDValue SOps[] = {SAddr, CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
                          CurDAG->getTargetConstant(ImmOff, DL, MVT::i32),
                          CurDAG->getEntryNode()};
        if ((ByteOff & 7u) == 0u)
          return CurDAG->getMachineNode(
              LGGPU::LOAD_S_FLAT_W2, DL,
              CurDAG->getVTList(MVT::i64, MVT::Other), SOps);
        MachineSDNode *Lo = CurDAG->getMachineNode(
            LGGPU::LOAD_S_FLAT_W1, DL, CurDAG->getVTList(MVT::i32, MVT::Other),
            SOps);
        SDValue Zero = SDValue(
            CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL, MVT::i32,
                                   CurDAG->getTargetConstant(0, DL, MVT::i32)),
            0);
        SDValue PairOps[] = {
            CurDAG->getTargetConstant(LGGPU::SGPR64RegClassID, DL, MVT::i32),
            SDValue(Lo, 0), CurDAG->getTargetConstant(sub0, DL, MVT::i32), Zero,
            CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
        return CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL, MVT::i64,
                                      PairOps);
      }
      SDValue Scalar = CurDAG->getRegister(LGGPU::S20, MVT::i32);
      SDValue Ops[] = {Pred,
                       Addr,
                       Scalar,
                       CurDAG->getTargetConstant(1, DL, MVT::i32),
                       CurDAG->getTargetConstant(0, DL, MVT::i32),
                       CurDAG->getEntryNode()};
      // A 64-bit load covers pointers and 8-byte-aligned scalars directly,
      // while 4-byte-aligned scalars (e.g. a second consecutive float/int arg)
      // must use LOAD_V_FLAT_B32 to avoid an unaligned b64 flat load.
      if ((ByteOff & 7u) == 0u) {
        return CurDAG->getMachineNode(LGGPU::LOAD_V_FLAT_B64, DL,
                                      CurDAG->getVTList(MVT::i64, MVT::Other),
                                      Ops);
      }
      MachineSDNode *Lo = CurDAG->getMachineNode(
          LGGPU::LOAD_V_FLAT_B32, DL, CurDAG->getVTList(MVT::i32, MVT::Other),
          Ops);
      SDValue ZeroOps[] = {Pred, CurDAG->getTargetConstant(0, DL, MVT::i32)};
      SDValue Zero = SDValue(
          CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, MVT::i32, ZeroOps),
          0);
      SDValue PairOps[] = {
          CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
          SDValue(Lo, 0),
          CurDAG->getTargetConstant(sub0, DL, MVT::i32),
          Zero,
          CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
      return CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL, MVT::i64,
                                    PairOps);
    };
    if (F.hasFnAttribute("lggpu-opencl-kernarg-dynamic")) {
      uint64_t KernargOffset = 0;
      const Attribute OffAttr = F.getFnAttribute("lggpu-opencl-kernarg-offset");
      if (!Offset || !OffAttr.isValid() ||
          OffAttr.getValueAsString().getAsInteger(10, KernargOffset))
        report_fatal_error("ABI 6 kernarg read requires the kernarg offset",
                           false);
      const uint64_t TargetOffset = KernargOffset + Offset->getZExtValue();
      if (TargetOffset != uint32_t(TargetOffset))
        report_fatal_error("ABI 6 kernarg offset does not fit one word", false);
      SDLoc DL(N);
      SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
      SDValue Addr = dynamicFlatAddress(TargetOffset, DL);
      MachineSDNode *Res = emitKernargLoad(DL, Pred, Addr, TargetOffset);
      ReplaceNode(N, Res);
      return true;
    }
    Attribute Base = F.getFnAttribute("lggpu-opencl-kernarg-base");
    if (!Offset || !Base.isValid() || Base.getValueAsString().empty())
      report_fatal_error("LGGPU kernarg read requires the native OpenCL ABI",
                         false);
    uint64_t Address = 0;
    if (Base.getValueAsString().getAsInteger(10, Address))
      report_fatal_error("invalid native OpenCL argument-buffer address",
                         false);
    // The record is host-written and read-only while the kernel runs, so the
    // read is invariant and the work-group loop may hoist it.
    SDLoc DL(N);
    uint64_t TargetAddress = Address + Offset->getZExtValue();
    SDValue Pred = CurDAG->getRegister(LGGPU::P0, MVT::i32);
    if (ScalarKernarg) {
      auto SMove = [&](uint32_t Word) {
        return SDValue(
            CurDAG->getMachineNode(
                LGGPU::S_MOV_IMM_B32, DL, MVT::i32,
                CurDAG->getTargetConstant(Word, DL, MVT::i32)),
            0);
      };
      // Fold small aligned byte offsets into LOAD_S_FLAT_W1/W2's 20-bit UO20
      // field so all kernarg loads share one base address pair.
      const uint64_t ArgOff = Offset->getZExtValue();
      const uint64_t Align = ((TargetAddress & 7u) == 0u) ? 8u : 4u;
      const bool FoldImm = ArgOff < (1u << 20) && (ArgOff % Align) == 0u &&
                           ((Address & 7u) == 0u || (Align == 4u && (Address & 3u) == 0u));
      const uint64_t BaseAddr = FoldImm ? Address : TargetAddress;
      const uint32_t ImmOff = FoldImm ? uint32_t(ArgOff) : 0u;
      SDValue PairOps[] = {
          CurDAG->getTargetConstant(LGGPU::SGPR64RegClassID, DL, MVT::i32),
          SMove(uint32_t(BaseAddr)),
          CurDAG->getTargetConstant(sub0, DL, MVT::i32),
          SMove(uint32_t(BaseAddr >> 32)),
          CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
      SDValue SAddr(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                           MVT::i64, PairOps),
                    0);
      MachineSDNode *Res = emitKernargLoad(DL, Pred, SAddr, TargetAddress,
                                           /*AddrIsScalar=*/true, ImmOff);
      ReplaceNode(N, Res);
      return true;
    }
    auto Move = [&](uint32_t Word) {
      SDValue Ops[] = {Pred, CurDAG->getTargetConstant(Word, DL, MVT::i32)};
      return SDValue(
          CurDAG->getMachineNode(LGGPU::V_MOV_IMM_B32, DL, MVT::i32, Ops), 0);
    };
    SDValue PairOps[] = {
        CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
        Move(uint32_t(TargetAddress)),
        CurDAG->getTargetConstant(sub0, DL, MVT::i32),
        Move(uint32_t(TargetAddress >> 32)),
        CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
    SDValue Addr = SDValue(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE,
                                                  DL, MVT::i64, PairOps),
                           0);
    MachineSDNode *Res = emitKernargLoad(DL, Pred, Addr, TargetAddress);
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
      SDNode *Stage = CurDAG->getMachineNode(
          LGGPU::S_MOV_B32, DL, CurDAG->getVTList(MVT::i32, MVT::Glue), Borrow);
      unsigned Opcode = ID->getZExtValue() == Intrinsic::lggpu_subb_imm_i32
                            ? LGGPU::S_SUBB_IMM_U32
                            : LGGPU::S_SUBBREV_IMM_U32;
      SDValue Ops[] = {
          Data,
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
    // The bound is what the hardware masks an access against.  64 bytes covers
    // a lane's whole operand row (16 A rows x 4 B, or 8 B columns x 4 B); with
    // the offset enable set this bound was measured to be correct: a 512^3 GEMM
    // came back bad=0 with 64 and with 4096, so the bound was never the defect
    // -- offen was. descriptor_row: one A row at KMAX=1024 is exactly 4096
    // bytes, which is also the largest span the instruction's 12-bit immediate
    // offset can name, so a row descriptor plus immediate offsets replaces the
    // per-access 64-bit address computation.
    unsigned Extent =
        ID->getZExtValue() == Intrinsic::lggpu_buffer_descriptor_row ? 4096
        : ID->getZExtValue() == Intrinsic::lggpu_buffer_descriptor64 ? 64
        : ID->getZExtValue() == Intrinsic::lggpu_buffer_descriptor16 ? 16
                                                                     : 8;
    unsigned ControlBits = 0x27fac;
    if (ID->getZExtValue() == Intrinsic::lggpu_buffer_descriptor_f32) {
      auto *Channels = dyn_cast<ConstantSDNode>(N->getOperand(2));
      if (!Channels || Channels->getZExtValue() < 1 ||
          Channels->getZExtValue() > 4)
        report_fatal_error(
            "LGGPU float descriptor requires constant channels 1..4");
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
    SDValue Size(
        CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL, MVT::i32,
                               CurDAG->getTargetConstant(Extent, DL, MVT::i32)),
        0);
    SDValue Control(CurDAG->getMachineNode(
                        LGGPU::S_MOV_IMM_B32, DL, MVT::i32,
                        CurDAG->getTargetConstant(ControlBits, DL, MVT::i32)),
                    0);
    SDValue MetaOps[] = {
        CurDAG->getTargetConstant(LGGPU::SGPR64RegClassID, DL, MVT::i32), Size,
        CurDAG->getTargetConstant(sub0, DL, MVT::i32), Control,
        CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
    SDValue Metadata(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                            MVT::i64, MetaOps),
                     0);
    // Two scalar pairs form one aligned quad; all four words are live.
    SDValue Ops[] = {
        CurDAG->getTargetConstant(LGGPU::SGPR128RegClassID, DL, MVT::i32),
        Address, CurDAG->getTargetConstant(sublo64, DL, MVT::i32), Metadata,
        CurDAG->getTargetConstant(subhi64, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                          MVT::v4i32, Ops));
    return true;
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_extract_sgpr_word) {
    SDLoc DL(N);
    auto *Literal = dyn_cast<ConstantSDNode>(N->getOperand(1));
    SDValue Index = N->getOperand(2);
    if (!Literal || !isFirstLaneValue(Index))
      report_fatal_error("LGGPU SGPR word extraction requires a literal pair "
                         "and first-lane index");
    uint64_t Bits = Literal->getZExtValue();
    SDValue Words[2];
    for (unsigned I = 0; I != 2; ++I)
      Words[I] = SDValue(
          CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL, MVT::i32,
                                 CurDAG->getTargetConstant(
                                     uint32_t(Bits >> (32 * I)), DL, MVT::i32)),
          0);
    SDValue PairOps[] = {
        CurDAG->getTargetConstant(LGGPU::SGPR64RegClassID, DL, MVT::i32),
        Words[0], CurDAG->getTargetConstant(sub0, DL, MVT::i32), Words[1],
        CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
    SDValue Pair(CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                        MVT::i64, PairOps),
                 0);
    Index = SDValue(
        CurDAG->getMachineNode(LGGPU::S_AND_IMM_B32, DL, MVT::i32, Index,
                               CurDAG->getTargetConstant(1, DL, MVT::i32)),
        0);
    // Bound the physical register lookup to the two live tuple words.
    // Stage the verified zero-valued RA and SCC=0 last. Glue prevents a
    // scalar producer from changing SCC between this stage and the read.
    SDNode *Zero = CurDAG->getMachineNode(
        LGGPU::S_MOV_IMM_B32, DL, CurDAG->getVTList(MVT::i32, MVT::Glue),
        CurDAG->getTargetConstant(0, DL, MVT::i32));
    SDValue Ops[] = {Pair, Index, SDValue(Zero, 0), SDValue(Zero, 1)};
    ReplaceNode(
        N, CurDAG->getMachineNode(LGGPU::EXTRACT_SGPR_WORD, DL, MVT::i32, Ops));
    return true;
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_legacy_eq_imm_i32) {
    SDLoc DL(N);
    SDValue Data = N->getOperand(1);
    auto *Literal = dyn_cast<ConstantSDNode>(N->getOperand(2));
    if (!isFirstLaneValue(Data) || !Literal)
      report_fatal_error("LGGPU legacy immediate equality requires first-lane "
                         "data and a literal");
    SDValue One(
        CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL, MVT::i32,
                               CurDAG->getTargetConstant(1, DL, MVT::i32)),
        0);
    SDValue CompareOps[] = {
        Data, CurDAG->getTargetConstant(uint32_t(Literal->getZExtValue()), DL,
                                        MVT::i32)};
    SDValue Condition(
        CurDAG->getMachineNode(LGGPU::S_CMP_IMM, DL, MVT::Glue, CompareOps), 0);
    // Scalar literal moves also write SCC. Glue keeps compare/select
    // adjacent, forcing the value 1 to be staged before the comparison.
    SDValue SelectOps[] = {One, CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
                           CurDAG->getRegister(LGGPU::SCC, MVT::i32),
                           Condition};
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_SELECT_B32, DL, MVT::i32,
                                          SelectOps));
    return true;
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_legacy_ne_i32) {
    SDLoc DL(N);
    SDValue LHS = N->getOperand(1), RHS = N->getOperand(2);
    if (!isFirstLaneValue(LHS) || !isFirstLaneValue(RHS))
      report_fatal_error(
          "LGGPU legacy inequality requires first-lane operands");
    SDValue One(
        CurDAG->getMachineNode(LGGPU::S_MOV_IMM_B32, DL, MVT::i32,
                               CurDAG->getTargetConstant(1, DL, MVT::i32)),
        0);
    SDValue CompareOps[] = {LHS, RHS};
    SDValue Condition(
        CurDAG->getMachineNode(LGGPU::LEGACY_NE_SCC, DL, MVT::Glue, CompareOps),
        0);
    // Materialize truth without assuming the full SCC bit pattern. Glue
    // also keeps the SCC-writing constant stage before compare/select.
    SDValue SelectOps[] = {One, CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
                           CurDAG->getRegister(LGGPU::SCC, MVT::i32),
                           Condition};
    ReplaceNode(N, CurDAG->getMachineNode(LGGPU::S_SELECT_B32, DL, MVT::i32,
                                          SelectOps));
    return true;
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_read_first_lane) {
    SDLoc DL(N);
    // The machine descriptor gives this value an SGPR destination. A
    // following vector operation may consume that scalar through AnyReg;
    // do not replace the lane read with a vector copy of the IR argument.
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(1),
                     CurDAG->getTargetConstant(0, DL, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32)};
    ReplaceNode(
        N, CurDAG->getMachineNode(LGGPU::V_FIRSTV2S_B32, DL, MVT::i32, Ops));
    return true;
  }
  if (ID && (ID->getZExtValue() == Intrinsic::lggpu_read_lane_zero ||
             ID->getZExtValue() == Intrinsic::lggpu_broadcast_zero)) {
    const bool Broadcast =
        ID->getZExtValue() == Intrinsic::lggpu_broadcast_zero;
    SDValue Data = N->getOperand(1);
    // A varying vector word must never masquerade as a scalar broadcast.
    // The explicit first-lane producer gives Data a scalar register class.
    if (!Broadcast || isFirstLaneValue(Data)) {
      SDLoc DL(N);
      SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), Data,
                       CurDAG->getRegister(LGGPU::ZERO, MVT::i32),
                       CurDAG->getTargetConstant(0, DL, MVT::i32),
                       CurDAG->getTargetConstant(0, DL, MVT::i32)};
      ReplaceNode(N, CurDAG->getMachineNode(Broadcast ? LGGPU::V_S2V_B32
                                                      : LGGPU::V_V2S_B32,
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
      {Intrinsic::lggpu_cmp_constant_i16, LGGPU::V_CMP_F_I16,
       LGGPU::V_CMP_TRU_I16, false},
      {Intrinsic::lggpu_cmp_constant_u16, LGGPU::V_CMP_F_U16,
       LGGPU::V_CMP_TRU_U16, false},
      {Intrinsic::lggpu_cmp_constant_i32, LGGPU::V_CMP_F_I32,
       LGGPU::V_CMP_TRU_I32, false},
      {Intrinsic::lggpu_cmp_constant_u32, LGGPU::V_CMP_F_U32,
       LGGPU::V_CMP_TRU_U32, false},
      {Intrinsic::lggpu_cmp_constant_i64, LGGPU::V_CMP_F_I64,
       LGGPU::V_CMP_TRU_I64, false},
      {Intrinsic::lggpu_cmp_constant_u64, LGGPU::V_CMP_F_U64,
       LGGPU::V_CMP_TRU_U64, false},
      {Intrinsic::lggpu_cmp_constant_f16, LGGPU::V_CMP_F_F16,
       LGGPU::V_CMP_TRU_F16, false},
      {Intrinsic::lggpu_cmp_constant_f32, LGGPU::V_CMP_F_F32,
       LGGPU::V_CMP_TRU_F32, false},
      {Intrinsic::lggpu_cmp_constant_f64, LGGPU::V_CMP_F_F64,
       LGGPU::V_CMP_TRU_F64, false},
      {Intrinsic::lggpu_cmp_constant_imm_i16, LGGPU::V_CMP_IMM_F_I16,
       LGGPU::V_CMP_IMM_TRU_I16, true},
      {Intrinsic::lggpu_cmp_constant_imm_u16, LGGPU::V_CMP_IMM_F_U16,
       LGGPU::V_CMP_IMM_TRU_U16, true},
      {Intrinsic::lggpu_cmp_constant_imm_i32, LGGPU::V_CMP_IMM_F_I32,
       LGGPU::V_CMP_IMM_TRU_I32, true},
      {Intrinsic::lggpu_cmp_constant_imm_u32, LGGPU::V_CMP_IMM_F_U32,
       LGGPU::V_CMP_IMM_TRU_U32, true},
      {Intrinsic::lggpu_cmp_constant_imm_f16, LGGPU::V_CMP_IMM_F_F16,
       LGGPU::V_CMP_IMM_TRU_F16, true},
      {Intrinsic::lggpu_cmp_constant_imm_f32, LGGPU::V_CMP_IMM_F_F32,
       LGGPU::V_CMP_IMM_TRU_F32, true},
  };
  for (const auto &Compare : ConstantCompares) {
    if (!ID || ID->getZExtValue() != Compare.ID)
      continue;
    SDLoc DL(N);
    auto *Truth = dyn_cast<ConstantSDNode>(N->getOperand(3));
    if (!Truth || Truth->getZExtValue() > 1)
      report_fatal_error(
          "LGGPU constant compare requires literal predicate 0 or 1");
    unsigned Opcode =
        Truth->isZero() ? Compare.FalseOpcode : Compare.TrueOpcode;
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
        report_fatal_error(
            "LGGPU immediate constant compare requires literal RHS");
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
    ReplaceNode(N,
                CurDAG->getMachineNode(LGGPU::S_AND_B32, DL, MVT::i32, AndOps));
    return true;
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_pack_i64) {
    SDLoc DL(N);
    SDValue Ops[] = {
        CurDAG->getTargetConstant(LGGPU::VGPR64RegClassID, DL, MVT::i32),
        N->getOperand(1), CurDAG->getTargetConstant(sub0, DL, MVT::i32),
        N->getOperand(2), CurDAG->getTargetConstant(sub1, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(TargetOpcode::REG_SEQUENCE, DL,
                                          MVT::i64, Ops));
    return true;
  }
  if (ID && (ID->getZExtValue() == Intrinsic::lggpu_quadmask_i32 ||
             ID->getZExtValue() == Intrinsic::lggpu_wqm_i32)) {
    // Keep scalar provenance explicit. The result is a numeric mask;
    // neither instruction changes the active-lane predicate here.
    SDValue Source = N->getOperand(1);
    if (!isFirstLaneValue(Source))
      report_fatal_error(
          "LGGPU scalar mask intrinsic requires read.first.lane input");
    unsigned Opcode = ID->getZExtValue() == Intrinsic::lggpu_quadmask_i32
                          ? LGGPU::S_QUADMASK_B32
                          : LGGPU::S_WQM_B32;
    ReplaceNode(N, CurDAG->getMachineNode(Opcode, SDLoc(N), MVT::i32, Source));
    return true;
  }
  if (ID && (ID->getZExtValue() == Intrinsic::lggpu_sin_turns_f32 ||
             ID->getZExtValue() == Intrinsic::lggpu_cos_turns_f32)) {
    SDLoc DL(N);
    // This explicit native interface already uses turns. Do not route
    // generic radian-valued FSIN/FCOS here without range/accuracy handling.
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(1),
                     CurDAG->getTargetConstant(0, DL, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32)};
    unsigned Opcode = ID->getZExtValue() == Intrinsic::lggpu_sin_turns_f32
                          ? LGGPU::V_SIN_F32
                          : LGGPU::V_COS_F32;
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
    // from a maxnum chain would change results on denormals; a caller that
    // wants the row must ask for it.
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32),
                     N->getOperand(1),
                     N->getOperand(2),
                     N->getOperand(3),
                     CurDAG->getTargetConstant(0, DL, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32)};
    const uint64_t IDv = ID->getZExtValue();
    unsigned Opcode = IDv == Intrinsic::lggpu_max3_f32   ? LGGPU::V_MAX3_F32
                      : IDv == Intrinsic::lggpu_min3_f32 ? LGGPU::V_MIN3_F32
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
                     N->getOperand(1),
                     N->getOperand(2),
                     N->getOperand(3),
                     CurDAG->getTargetConstant(0, DL, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32)};
    ReplaceNode(N, CurDAG->getMachineNode(CubeOpcode, DL, MVT::f32, Ops));
    return true;
  }
  if (ID && ID->getZExtValue() == Intrinsic::lggpu_mbcnt) {
    SDLoc DL(N);
    SDValue Ops[] = {CurDAG->getRegister(LGGPU::P0, MVT::i32), N->getOperand(1),
                     N->getOperand(2),
                     CurDAG->getTargetConstant(0, DL, MVT::i32),
                     CurDAG->getTargetConstant(0, DL, MVT::i32)};
    ReplaceNode(N,
                CurDAG->getMachineNode(LGGPU::V_MBCNT_U32, DL, MVT::i32, Ops));
    return true;
  }
  return false;
}
