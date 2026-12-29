//===-- LGGPUAsmPrinter.cpp - LGGPU Asm Printer --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "LGGPUAsmPrinter.h"
#include "LGGPUMachineFunctionInfo.h"
#include "TargetInfo/LGGPUTargetInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCInstBuilder.h"
#include "llvm/MC/MCStreamer.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Target/TargetMachine.h"

#define GET_INSTRINFO_ENUM
#include "LGGPUGenInstrInfo.inc"

#define GET_REGINFO_ENUM
#include "LGGPUGenRegisterInfo.inc"

using namespace llvm;

char LGGPUAsmPrinter::ID = 0;

// The default bound is the two-wave occupancy budget (256 VGPRs per SIMD /
// 2 waves = 128), not an unconditional image limit: `lggpu_native_valid`
// accepts image[7] in 127..256, and -lggpu-occupancy=1 raises the budget to
// 256.  A kernel that needs more than its budget compiles fine and is then
// refused at submit time, with nothing in the build to say why -- so the
// refusal is moved here, to the only place that sees the allocation.  The flag
// still overrides the derived budget so the gate itself can be tested on a
// kernel small enough to read.
static cl::opt<unsigned> MaxVGPRs(
    "lggpu-max-vgprs", cl::init(0), cl::Hidden,
    cl::desc("Refuse a function whose allocation needs more VGPRs than this "
             "(0 = use the current occupancy's per-wave VGPR budget)"));

// Highest VGPR word any instruction reads or writes, plus one: the count the
// image header reports.  A pair or quad is counted through its word aliases,
// which the alias iterator visits, so V4_V5 reports word 6, not register 4.
static unsigned highestVGPR(const MachineFunction &MF) {
  const TargetRegisterInfo *TRI = MF.getSubtarget().getRegisterInfo();
  const TargetRegisterClass *VGPRs = TRI->getRegClass(LGGPU::VGPRRegClassID);
  unsigned Highest = 0;
  for (const MachineBasicBlock &MBB : MF)
    for (const MachineInstr &MI : MBB)
      for (const MachineOperand &MO : MI.operands()) {
        if (!MO.isReg() || !MO.getReg().isValid())
          continue;
        Register R = MO.getReg();
        if (R.isVirtual())
          continue;
        // Position in the class, not the encoding value: reading the
        // encodings back gave a count of one for a kernel that uses eight
        // words, so the class order is what this walks.
        for (unsigned I = 0, E = VGPRs->getNumRegs(); I != E; ++I)
          if (VGPRs->getRegister(I) == R.id() ||
              TRI->isSuperRegisterEq(R, VGPRs->getRegister(I))) {
            if (I + 1 > Highest)
              Highest = I + 1;
          }
      }
  return Highest;
}

// The vendor opens every function with `check k|vm|vs|sm(15)` (encoded
// 0x4032000f): the execution-domain guard that waits on the pending-operation
// classes named by the 4-bit scope mask.  The matching pre-return guard is
// emitted from ISel (RET_GLUE -> CHECK + EXIT).
void LGGPUAsmPrinter::emitFunctionBodyStart() {
  const unsigned Needed = highestVGPR(*MF);
  unsigned Limit = MaxVGPRs;
  if (Limit == 0u) {
    const auto *MFI = MF->getInfo<LGGPUMachineFunctionInfo>();
    Limit = MFI ? MFI->getVGPRBudget() : 128u;
  }
  if (Limit > 256u)
    Limit = 256u;
  if (Needed > Limit)
    report_fatal_error(
        Twine("LGGPU: ") + MF->getName() + " needs " + Twine(Needed) +
            " VGPRs, the occupancy budget allows " + Twine(Limit) +
            " (reduce the live values or split the kernel)",
        false);
  MCInst Guard;
  Guard.setOpcode(LGGPU::CHECK);
  Guard.addOperand(MCOperand::createImm(15));
  EmitToStreamer(*OutStreamer, Guard);
}

void LGGPUAsmPrinter::emitInstruction(const MachineInstr *MI) {
  const auto *TRI = MF->getSubtarget().getRegisterInfo();
  if (MI->getOpcode() == LGGPU::READ_ENV_REG) {
    // The row writes a scalar destination; S0 is the pseudo's declared def.
    EmitToStreamer(*OutStreamer, MCInstBuilder(LGGPU::GETREG)
                                     .addReg(LGGPU::S0)
                                     .addImm(MI->getOperand(1).getImm()));
    EmitToStreamer(*OutStreamer, MCInstBuilder(LGGPU::V_MOV_B32)
                                     .addReg(MI->getOperand(0).getReg())
                                     .addReg(LGGPU::P0)
                                     .addReg(LGGPU::S0)
                                     .addImm(0)
                                     .addImm(0));
    return;
  }
  if (MI->getOpcode() == LGGPU::READ_SGPR) {
    // One instruction: the dispatch packet wrote this scalar before the shader
    // started, so reading it is a plain register move, not a memory access.
    // s0-s63: the field is six bits wide, and the vendor's kernel reads s40-s43
    // before writing them, so stopping at s31 put the values it uses out of
    // reach.
    static const MCRegister kUserSGPR[64] = {
        LGGPU::S0,  LGGPU::S1,  LGGPU::S2,  LGGPU::S3,  LGGPU::S4,  LGGPU::S5,
        LGGPU::S6,  LGGPU::S7,  LGGPU::S8,  LGGPU::S9,  LGGPU::S10, LGGPU::S11,
        LGGPU::S12, LGGPU::S13, LGGPU::S14, LGGPU::S15, LGGPU::S16, LGGPU::S17,
        LGGPU::S18, LGGPU::S19, LGGPU::S20, LGGPU::S21, LGGPU::S22, LGGPU::S23,
        LGGPU::S24, LGGPU::S25, LGGPU::S26, LGGPU::S27, LGGPU::S28, LGGPU::S29,
        LGGPU::S30, LGGPU::S31, LGGPU::S32, LGGPU::S33, LGGPU::S34, LGGPU::S35,
        LGGPU::S36, LGGPU::S37, LGGPU::S38, LGGPU::S39, LGGPU::S40, LGGPU::S41,
        LGGPU::S42, LGGPU::S43, LGGPU::S44, LGGPU::S45, LGGPU::S46, LGGPU::S47,
        LGGPU::S48, LGGPU::S49, LGGPU::S50, LGGPU::S51, LGGPU::S52, LGGPU::S53,
        LGGPU::S54, LGGPU::S55, LGGPU::S56, LGGPU::S57, LGGPU::S58, LGGPU::S59,
        LGGPU::S60, LGGPU::S61, LGGPU::S62, LGGPU::S63};
    unsigned Idx = MI->getOperand(1).getImm();
    assert(Idx < 64 && "index range checked during selection");
    EmitToStreamer(*OutStreamer, MCInstBuilder(LGGPU::V_MOV_B32)
                                     .addReg(MI->getOperand(0).getReg())
                                     .addReg(LGGPU::P0)
                                     .addReg(kUserSGPR[Idx])
                                     .addImm(0)
                                     .addImm(0));
    return;
  }
  if (MI->getOpcode() == LGGPU::LEGACY_NE_SCC) {
    // RD8=0x80 names SCC. A normal RD8 must not be advertised as a value:
    // KCD counterexamples show that the ordinary scalar word is not written.
    EmitToStreamer(*OutStreamer, MCInstBuilder(LGGPU::S_CMP)
                                     .addReg(LGGPU::SCC)
                                     .addReg(MI->getOperand(0).getReg())
                                     .addReg(MI->getOperand(1).getReg()));
    return;
  }

  if (MI->getOpcode() == LGGPU::EXTRACT_SGPR_WORD) {
    assert(MI->getOperand(0).getReg() == LGGPU::S0 &&
           MI->getOperand(2).getReg() == LGGPU::S0);
    Register Base = TRI->getSubReg(MI->getOperand(1).getReg(), sub0);
    EmitToStreamer(*OutStreamer, MCInstBuilder(LGGPU::S_MOVINDEX_B32)
                                     .addReg(LGGPU::S0)
                                     .addReg(Base)
                                     .addReg(LGGPU::S0)
                                     .addReg(MI->getOperand(3).getReg()));
    // Do not emit this as an independent machine branch: R30 establishes
    // the exact adjacent partner. Zero displacement cannot leave the pair.
    EmitToStreamer(*OutStreamer,
                   MCInstBuilder(LGGPU::CZB).addReg(LGGPU::S0).addImm(0));
    EmitToStreamer(*OutStreamer, MCInstBuilder(LGGPU::CHECK).addImm(15));
    return;
  }

  if (MI->getOpcode() == LGGPU::BLOCK_ADDRESS) {
    Register Pair = MI->getOperand(0).getReg();
    Register Lo = TRI->getSubReg(Pair, sub0), Hi = TRI->getSubReg(Pair, sub1);
    const auto *BA = MI->getOperand(1).getBlockAddress();
    if (BA->getFunction() != &MF->getFunction())
      report_fatal_error("LGGPU blockaddress must name the current function");
    const MCExpr *Target =
        MCSymbolRefExpr::create(GetBlockAddressSymbol(BA), OutContext);
    if (MI->getOperand(1).getOffset())
      Target = MCBinaryExpr::createAdd(
          Target,
          MCConstantExpr::create(MI->getOperand(1).getOffset(), OutContext),
          OutContext);
    MCSymbol *Here = OutContext.createTempSymbol("blockaddr_pc");
    const MCExpr *Delta = MCBinaryExpr::createSub(
        Target, MCSymbolRefExpr::create(Here, OutContext), OutContext);
    // Hardware calibration establishes GETPC == this instruction's byte VA.
    // Keeping the label on GETPC makes both halves independent of code BO VA.
    OutStreamer->emitLabel(Here);
    EmitToStreamer(*OutStreamer, MCInstBuilder(LGGPU::GETPC).addReg(Lo));
    EmitToStreamer(*OutStreamer, MCInstBuilder(LGGPU::S_ADD_IMM_U32)
                                     .addReg(Lo)
                                     .addReg(Lo)
                                     .addExpr(Delta));
    const MCExpr *High = MCBinaryExpr::createAShr(
        Delta, MCConstantExpr::create(32, OutContext), OutContext);
    EmitToStreamer(*OutStreamer, MCInstBuilder(LGGPU::S_ADDC_IMM_U32)
                                     .addReg(Hi)
                                     .addReg(Hi)
                                     .addExpr(High));
    return;
  }
  if (MI->getOpcode() == LGGPU::JIRL_NOLINK) {
    Register Base = TRI->getSubReg(MI->getOperand(0).getReg(), sub0);
    EmitToStreamer(
        *OutStreamer,
        MCInstBuilder(LGGPU::JIRL).addReg(LGGPU::ZERO).addReg(Base).addImm(0));
    return;
  }
  MCInstLowering.setRegisterInfo(MF->getSubtarget().getRegisterInfo());
  MCInst TmpInst;
  MCInstLowering.lower(MI, TmpInst);
  EmitToStreamer(*OutStreamer, TmpInst);
}

extern "C" LLVM_ABI LLVM_EXTERNAL_VISIBILITY void
LLVMInitializeLGGPUAsmPrinter() {
  RegisterAsmPrinter<LGGPUAsmPrinter> X(getTheLGGPUTarget());
}

bool LGGPUAsmPrinter::PrintAsmOperand(const MachineInstr *MI, unsigned OpNo,
                                      const char *ExtraCode, raw_ostream &O) {
  // No modifier support: a `$0:mod` form would print a wrong operand, so it is
  // reported as invalid instead of silently printing the bare register.
  if (ExtraCode && ExtraCode[0])
    return true;
  const MachineOperand &MO = MI->getOperand(OpNo);
  if (MO.isReg()) {
    Register R = MO.getReg();
    if (!R)
      return true;
    StringRef Name = TM.getMCRegisterInfo()->getName(R.asMCReg());
    // The vector-buffer rows spell a 128-bit operand as a *range* (`v0-v3`),
    // and the same holds for the four-scalar descriptor quads (`s8-s11`).
    // TableGen builds those super-registers from RegisterTuples, so their MC
    // name is the underscore-joined list of the components
    // (`VGPR0_VGPR1_VGPR2_VGPR3`); the range is therefore the first and last
    // component.  A plain single register keeps the old path and prints its own
    // name.
    if (Name.contains('_')) {
      StringRef First = Name.take_front(Name.find('_'));
      StringRef Last = Name.take_back(Name.size() - Name.rfind('_') - 1);
      O << First.lower() << '-' << Last.lower();
      return false;
    }
    O << Name.lower();
    return false;
  }
  if (MO.isImm()) {
    O << MO.getImm();
    return false;
  }
  return true;
}
