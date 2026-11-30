//===-- LGGPUMCInstLower.cpp - Lower MachineInstr to MCInst ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// MachineInstr still carries compiler dependencies (implicit register uses,
// tied accumulator reads and full tuple identities). MCInst contains only
// encoded fields and expressions. Lowering removes bookkeeping operands,
// collapses tuples to their encoded base and preserves MBB labels as fixups.
// Pseudos that expand to several native words belong to the AsmPrinter.
//
#include "LGGPUMCInstLower.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCInst.h"

#define GET_INSTRINFO_ENUM
#include "LGGPUGenInstrInfo.inc"

#define GET_REGINFO_ENUM
#include "LGGPUGenRegisterInfo.inc"

using namespace llvm;

static MCOperand lowerMachineOperand(const MachineInstr *MI,
                                     const MachineOperand &MO, MCContext &Ctx,
                                     const TargetRegisterInfo *TRI) {
  switch (MO.getType()) {
  case MachineOperand::MO_Register: {
    Register Reg = MO.getReg();
    // A sub-register operand names one half of a pair (the 64-bit copies in
    // copyPhysReg use these).  The MC layer numbers registers the same way
    // LLVM does, so resolving the sub-register here is what keeps the encoded
    // field pointing at v0/v1 instead of at the pair's own register number.
    if (MO.getSubReg()) {
      Reg = TRI->getSubReg(Reg, MO.getSubReg());
    } else if (Register::isPhysicalRegister(Reg) &&
               TRI->getSubReg(Reg, sub0) != 0) {
      // A whole-pair operand (the flat address) encodes only its base
      // register, so collapse the pair to sub0 here.  Without this the MC
      // layer receives the pair's own register number and encodes that.
      // Both vector and scalar RegisterTuples carry sub0 in this target, and
      // asking for it is safe for every register (unlike
      // getMinimalPhysRegClass, which asserts on ZERO/SCC since they belong to
      // no class).
      Reg = TRI->getSubReg(Reg, sub0);
    }
    return MCOperand::createReg(Reg);
  }
  case MachineOperand::MO_Immediate:
    return MCOperand::createImm(MO.getImm());
  case MachineOperand::MO_FPImmediate: {
    // Convert FP immediate to its bit representation.
    APFloat Val = MO.getFPImm()->getValueAPF();
    uint32_t Bits = Val.bitcastToAPInt().getZExtValue();
    return MCOperand::createImm(Bits);
  }
  case MachineOperand::MO_MachineBasicBlock:
    // Branch target.  Handing the AsmPrinter an expression is what lets the
    // code emitter record a fixup instead of a wrong literal offset; the
    // printer prints the symbol directly.
    return MCOperand::createExpr(
        MCSymbolRefExpr::create(MO.getMBB()->getSymbol(), Ctx));
  default:
    MI->print(errs());
    llvm_unreachable("unsupported operand type in phase 2");
  }
}

void LGGPUMCInstLower::lower(const MachineInstr *MI, MCInst &OutMI) const {
  unsigned MMA = 0;
  switch (MI->getOpcode()) {
  case LGGPU::MMA323216_I8_I8_ACC:
    MMA = LGGPU::V_MMA_323216_I8_I8_I32;
    break;
  case LGGPU::MMA323216_I8_U8_ACC:
    MMA = LGGPU::V_MMA_323216_I8_U8_I32;
    break;
  case LGGPU::MMA323216_U8_I8_ACC:
    MMA = LGGPU::V_MMA_323216_U8_I8_I32;
    break;
  case LGGPU::MMA323216_U8_U8_ACC:
    MMA = LGGPU::V_MMA_323216_U8_U8_I32;
    break;
  case LGGPU::MMA323216_I8_I8_ACC_WIN:
    MMA = LGGPU::V_MMA_323216_I8_I8_I32;
    break;
  case LGGPU::MMA323216_I8_U8_ACC_WIN:
    MMA = LGGPU::V_MMA_323216_I8_U8_I32;
    break;
  case LGGPU::MMA323216_U8_I8_ACC_WIN:
    MMA = LGGPU::V_MMA_323216_U8_I8_I32;
    break;
  case LGGPU::MMA323216_U8_U8_ACC_WIN:
    MMA = LGGPU::V_MMA_323216_U8_U8_I32;
    break;
  case LGGPU::MMA323216_I8_I8_ACC_WIN2:
    MMA = LGGPU::V_MMA_323216_I8_I8_I32;
    break;
  case LGGPU::MMA323216_I8_U8_ACC_WIN2:
    MMA = LGGPU::V_MMA_323216_I8_U8_I32;
    break;
  case LGGPU::MMA323216_U8_I8_ACC_WIN2:
    MMA = LGGPU::V_MMA_323216_U8_I8_I32;
    break;
  case LGGPU::MMA323216_U8_U8_ACC_WIN2:
    MMA = LGGPU::V_MMA_323216_U8_U8_I32;
    break;
  case LGGPU::MMA323216_I8_I8_ACC_WIN3:
    MMA = LGGPU::V_MMA_323216_I8_I8_I32;
    break;
  case LGGPU::MMA323216_U8_U8_ACC_WIN3:
    MMA = LGGPU::V_MMA_323216_U8_U8_I32;
    break;
  case LGGPU::MMA323216_I8_I8_ACC_WIN4:
    MMA = LGGPU::V_MMA_323216_I8_I8_I32;
    break;
  case LGGPU::MMA323216_U8_U8_ACC_WIN4:
    MMA = LGGPU::V_MMA_323216_U8_U8_I32;
    break;
  default:
    break;
  }
  const bool IsWin2 = MI->getOpcode() == LGGPU::MMA323216_I8_I8_ACC_WIN2 ||
                      MI->getOpcode() == LGGPU::MMA323216_I8_U8_ACC_WIN2 ||
                      MI->getOpcode() == LGGPU::MMA323216_U8_I8_ACC_WIN2 ||
                      MI->getOpcode() == LGGPU::MMA323216_U8_U8_ACC_WIN2;
  const bool IsWin3 = MI->getOpcode() == LGGPU::MMA323216_I8_I8_ACC_WIN3 ||
                      MI->getOpcode() == LGGPU::MMA323216_U8_U8_ACC_WIN3;
  const bool IsWin4 = MI->getOpcode() == LGGPU::MMA323216_I8_I8_ACC_WIN4 ||
                      MI->getOpcode() == LGGPU::MMA323216_U8_U8_ACC_WIN4;
  if (MMA && (MI->getOpcode() == LGGPU::MMA323216_I8_I8_ACC_WIN ||
              MI->getOpcode() == LGGPU::MMA323216_I8_U8_ACC_WIN ||
              MI->getOpcode() == LGGPU::MMA323216_U8_I8_ACC_WIN ||
              MI->getOpcode() == LGGPU::MMA323216_U8_U8_ACC_WIN || IsWin2 ||
              IsWin3 || IsWin4)) {
    // In-place form: the accumulator window and the destination are both one
    // 32-word window, in the vendor operand order
    // (dst, A, B, C) = (v[acc:acc+31], v[A], v[B], v[acc:acc+31]).
    // Getting this order wrong is measurable, not cosmetic: with the
    // accumulator in the A slot the instruction computes
    // C + 4*dot4(acc, A) instead of acc + 4*dot4(A, B), which on the probe
    // kernel returns exactly the C window's first word and then adds
    // 4*dot4(previous window, A) per step.
    //
    // The base register is the only difference between the two windows, and the
    // ISA takes it from GA11: the same instruction with v96 in that slot
    // encodes 0x0060 where v64 encodes 0x0040. Everything else stays identical.
    const unsigned WindowBase =
        IsWin4 ? LGGPU::V160
               : (IsWin3 ? LGGPU::V128 : (IsWin2 ? LGGPU::V96 : LGGPU::V64));
    OutMI.setOpcode(MMA);
    OutMI.addOperand(MCOperand::createReg(WindowBase));
    OutMI.addOperand(lowerMachineOperand(MI, MI->getOperand(0), Ctx, TRI));
    OutMI.addOperand(lowerMachineOperand(MI, MI->getOperand(1), Ctx, TRI));
    OutMI.addOperand(lowerMachineOperand(MI, MI->getOperand(2), Ctx, TRI));
    OutMI.addOperand(MCOperand::createReg(WindowBase));
    OutMI.addOperand(MCOperand::createImm(0));
    OutMI.addOperand(MCOperand::createImm(0));
    return;
  }
  if (MMA) {
    OutMI.setOpcode(MMA);
    OutMI.addOperand(MCOperand::createReg(LGGPU::V64));
    for (unsigned I = 0; I != 4; ++I)
      OutMI.addOperand(lowerMachineOperand(MI, MI->getOperand(I), Ctx, TRI));
    OutMI.addOperand(MCOperand::createImm(0));
    OutMI.addOperand(MCOperand::createImm(0));
    return;
  }
  OutMI.setOpcode(MI->getOpcode());
  if (MI->getOpcode() == LGGPU::SET_EXEC_MASK) {
    OutMI.setOpcode(LGGPU::S_MOV_IMM_B32);
    OutMI.addOperand(MCOperand::createReg(LGGPU::P0));
  }
  unsigned ScalarCompare = 0;
  switch (MI->getOpcode()) {
  case LGGPU::SCALAR_BITCMPREV0_IMM_B32:
    ScalarCompare = LGGPU::S_BITCMPREV0_IMM_B32;
    break;
  case LGGPU::SCALAR_BITCMPREV1_IMM_B32:
    ScalarCompare = LGGPU::S_BITCMPREV1_IMM_B32;
    break;
  case LGGPU::SCALAR_BITCMP0_B32:
    ScalarCompare = LGGPU::S_BITCMP0_B32;
    break;
  case LGGPU::SCALAR_BITCMP1_B32:
    ScalarCompare = LGGPU::S_BITCMP1_B32;
    break;
  case LGGPU::SCALAR_CMP_EQ_U32:
    ScalarCompare = LGGPU::S_CMP_EQ_U32;
    break;
  case LGGPU::SCALAR_CMP_NE_U32:
    ScalarCompare = LGGPU::S_CMP_NE_U32;
    break;
  case LGGPU::SCALAR_CMP_EQ_I32:
    ScalarCompare = LGGPU::S_CMP_EQ_I32;
    break;
  case LGGPU::SCALAR_CMP_NE_I32:
    ScalarCompare = LGGPU::S_CMP_NE_I32;
    break;
  case LGGPU::SCALAR_CMP_LT_I32:
    ScalarCompare = LGGPU::S_CMP_LT_I32;
    break;
  case LGGPU::SCALAR_CMP_LE_I32:
    ScalarCompare = LGGPU::S_CMP_LE_I32;
    break;
  case LGGPU::SCALAR_CMP_GT_I32:
    ScalarCompare = LGGPU::S_CMP_GT_I32;
    break;
  case LGGPU::SCALAR_CMP_GE_I32:
    ScalarCompare = LGGPU::S_CMP_GE_I32;
    break;
  case LGGPU::SCALAR_CMP_LT_U32:
    ScalarCompare = LGGPU::S_CMP_LT_U32;
    break;
  case LGGPU::SCALAR_CMP_LE_U32:
    ScalarCompare = LGGPU::S_CMP_LE_U32;
    break;
  case LGGPU::SCALAR_CMP_GT_U32:
    ScalarCompare = LGGPU::S_CMP_GT_U32;
    break;
  case LGGPU::SCALAR_CMP_GE_U32:
    ScalarCompare = LGGPU::S_CMP_GE_U32;
    break;
  default:
    break;
  }
  if (ScalarCompare) {
    OutMI.setOpcode(ScalarCompare);
    // Bit-test RD8 is scalar-only; its pseudo already supplies a dead SGPR
    // destination. Ordinary compare pseudos encode physical SCC instead.
    if (MI->getOpcode() != LGGPU::SCALAR_BITCMP0_B32 &&
        MI->getOpcode() != LGGPU::SCALAR_BITCMP1_B32 &&
        MI->getOpcode() != LGGPU::SCALAR_BITCMPREV0_IMM_B32 &&
        MI->getOpcode() != LGGPU::SCALAR_BITCMPREV1_IMM_B32)
      OutMI.addOperand(MCOperand::createReg(LGGPU::SCC));
  }

  for (unsigned i = 0, e = MI->getNumOperands(); i != e; ++i) {
    const MachineOperand &MO = MI->getOperand(i);
    // Implicit SCC uses/defs describe dependencies, never encoded fields.
    // Explicit SCC operands (e.g. select conditions) still pass through.
    if (MO.isReg() && MO.isImplicit())
      continue;
    // Native two-address rows append one compiler-only read tied to def0.
    // TableGen needs it for liveness/allocation; the wire format contains only
    // the destination field. Use the declared operand count, not the total MI
    // count: implicit SCC/P0 operands may follow the explicit tied use.
    //
    // This is a target convention, not a general property of LLVM ties.
    // check_mc_tied_operands.py independently checks the native field counts
    // against the public codec rules. EXTRACT_SGPR_WORD has a non-final tie
    // and is expanded separately by the AsmPrinter.
    const MCInstrDesc &Desc = MI->getDesc();
    if (i + 1 == Desc.getNumOperands() &&
        Desc.getOperandConstraint(i, MCOI::TIED_TO) == 0) {
      assert(MO.isReg() && MI->getOperand(0).getReg() == MO.getReg() &&
             "compiler-only tied read must use its physical destination");
      continue;
    }
    // NOTE: MO_MachineBasicBlock must NOT be skipped here.  Skipping it
    // silently drops the branch target (the instruction then encodes an
    // offset of 0 / prints without a label).
    if (!MO.isReg() && !MO.isImm() && !MO.isFPImm() && !MO.isMBB())
      continue; // skip other non-lowerable operands (e.g., implicit defs)
    OutMI.addOperand(lowerMachineOperand(MI, MO, Ctx, TRI));
  }
}
