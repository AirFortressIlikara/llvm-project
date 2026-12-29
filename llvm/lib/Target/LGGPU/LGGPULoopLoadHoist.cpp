//===-- LGGPULoopLoadHoist.cpp - move invariant loads out of a group loop
//--===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The work-group loop (LGGPUNativeGroupLoop) makes one dispatch visit many
// work-groups, so anything left inside it is paid once per group.  Geometry
// reads are already hoisted to the preheader by that pass, but the *kernel
// argument* loads are not: they are created during instruction selection and
// happen to be scheduled inside the loop body, where each one costs a flat
// load plus the completion CHECK that LGGPUFlatLoadFence puts after it.
//
// This pass moves a load - and the CHECK that immediately fences it - into the
// loop preheader when every register it reads is defined outside the loop.  The
// argument buffer and the geometry record are at fixed addresses for a whole
// dispatch, so they qualify; a load whose address depends on the group index
// does not.
//
// Hoisting the CHECK with the load is what makes this a throughput change and
// not just a code-size change: the preheader wait covers the load once, and the
// in-loop consumer reads a register that is already known complete, so the loop
// no longer needs a fence for it at all.
//
// STATUS (2026-12-03): the constant materialisations move (11 `v_mov_imm_b32`
// per iteration on a three-pointer kernel) but the loads themselves do not yet,
// so the fence count is unchanged.  The blocker is structural: the argument
// loads reuse one address pair (`v4_v5`) for several addresses and one of the
// loads writes that same pair, so `v4_v5` stays loop-defined and every load
// looks variant.  Machine sinking was ruled out as the cause
// (`-disable-machine-sink` changes nothing).  The durable fix is to lower
// kernel arguments through an intrinsic cached at function entry, exactly like
// `llvm.lggpu.opencl.geometry`, so LGGPUNativeGroupLoop can hoist the calls the
// same way it already hoists the geometry reads.
//
// Off by default (-enable-lggpu-loop-load-hoist): it changes where a completion
// wait happens, which matters on real hardware and cannot be checked without
// it.  The switch is prefixed "enable-" rather than taking the pass's own name
// because that name is the INITIALIZE_PASS argument below, and `opt` registers
// every legacy pass argument as a command-line option: one name twice aborts
// the tool at startup.
//
//===----------------------------------------------------------------------===//

#include "LGGPU.h"
#include "LGGPUSubtarget.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/MachineDominators.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/InitializePasses.h"
#include "llvm/Support/CommandLine.h"

#define GET_REGINFO_ENUM
#include "LGGPUGenRegisterInfo.inc"
#define GET_INSTRINFO_ENUM
#include "LGGPUGenInstrInfo.inc"

using namespace llvm;

#define DEBUG_TYPE "lggpu-loop-load-hoist"
#include "llvm/Support/Debug.h"

namespace {

static cl::opt<bool> LoopLoadHoist(
    "enable-lggpu-loop-load-hoist",
    cl::desc(
        "Hoist loop-invariant flat loads (and their completion fence) into "
        "the work-group loop preheader"),
    cl::Hidden, cl::init(false));

class LGGPULoopLoadHoist final : public MachineFunctionPass {
public:
  static char ID;
  LGGPULoopLoadHoist() : MachineFunctionPass(ID) {}

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<MachineLoopInfoWrapperPass>();
    AU.addPreserved<MachineLoopInfoWrapperPass>();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  /// Collect every register the loop writes.  A load that reads none of them
  /// sees the same value on every iteration.
  static void collectLoopDefs(const MachineLoop &L,
                              SmallSet<Register, 32> &Defs) {
    for (const MachineBasicBlock *MBB : L.blocks())
      for (const MachineInstr &MI : *MBB)
        for (const MachineOperand &MO : MI.explicit_operands())
          if (MO.isReg() && MO.isDef() && MO.getReg().isValid())
            Defs.insert(MO.getReg());
  }

  /// Every register read by \p MI is defined outside the loop.
  static bool isInvariant(const MachineInstr &MI,
                          const SmallSet<Register, 32> &Defs,
                          const TargetRegisterInfo *TRI) {
    for (const MachineOperand &MO : MI.explicit_operands()) {
      if (!MO.isReg() || !MO.isUse() || !MO.getReg().isValid())
        continue;
      // The leading predicate is this backend's execution mask: every
      // instruction rewrites it, so counting it as a loop definition would
      // make every load look variant.  Hoisting assumes the wave reaches the
      // loop with the full mask, which the group loop does.
      if (MO.getReg() == LGGPU::P0)
        continue;
      // Overlap, not equality: an instruction can read the pair `v4_v5` while
      // the loop defines the single `v4`.  Comparing exact registers hid that
      // dependency (the same mistake the fence pass made).
      for (Register D : Defs)
        if (TRI->regsOverlap(D, MO.getReg())) {
          LLVM_DEBUG(dbgs() << "hoist:   " << MO.getReg()
                            << " overlaps loop def " << D << "\n");
          return false;
        }
    }
    return true;
  }

  /// A load this pass may move: reads memory, writes none, no side effects.
  static bool isHoistable(const MachineInstr &MI) {
    if (!MI.mayLoad() || MI.mayStore())
      return false;
    if (MI.isCall() || MI.isTerminator() || MI.isBarrier())
      return false;
    if (MI.getOpcode() == LGGPU::CHECK)
      return false;
    switch (MI.getOpcode()) {
    case LGGPU::MMA323216_I8_I8_ACC:
    case LGGPU::MMA323216_I8_U8_ACC:
    case LGGPU::MMA323216_U8_I8_ACC:
    case LGGPU::MMA323216_U8_U8_ACC:
    case LGGPU::V_MMA_8816_I8_I8_I32:
    case LGGPU::V_MMA_8816_I8_U8_I32:
    case LGGPU::V_MMA_8816_U8_I8_I32:
    case LGGPU::V_MMA_8816_U8_U8_I32:
      return false;
    default:
      return true;
    }
  }

  /// True if some hoistable load inside the loop reads \p Reg.
  ///
  /// A constant materialisation is a pure function of its immediate, so moving
  /// it out of the loop is always semantically safe; the question is only
  /// whether it is worth extending its live range.  The answer is yes when it
  /// is the address of a load that is about to leave the loop, because then the
  /// load becomes loop invariant too.
  static bool hasHoistableUse(const MachineLoop &L, Register Reg,
                              const TargetRegisterInfo *TRI) {
    for (const MachineBasicBlock *MBB : L.blocks())
      for (const MachineInstr &MI : *MBB) {
        if (!isHoistable(MI))
          continue;
        for (const MachineOperand &MO : MI.explicit_operands())
          if (MO.isReg() && MO.isUse() && MO.getReg().isValid() &&
              TRI->regsOverlap(MO.getReg(), Reg))
            return true;
      }
    return false;
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (!LoopLoadHoist)
      return false;
    auto &MLI = getAnalysis<MachineLoopInfoWrapperPass>().getLI();

    bool Changed = false;
    // Innermost first: hoisting out of an inner loop can then hoist the same
    // instruction out of the outer one on a later iteration.
    for (MachineLoop *L : MLI) {
      MachineBasicBlock *Preheader = L->getLoopPreheader();
      LLVM_DEBUG(dbgs() << "hoist: loop with " << L->getNumBlocks()
                        << " blocks, preheader=" << (Preheader ? "yes" : "no")
                        << "\n");
      if (!Preheader || Preheader->empty())
        continue;
      const TargetRegisterInfo *TRI = MF.getSubtarget().getRegisterInfo();
      bool LocalChange = true;
      while (LocalChange) {
        LocalChange = false;
        // Recompute per round: a register whose only loop definition was just
        // hoisted is invariant on the next round, and that is what lets the
        // load the hoisted constant addresses come up.
        SmallSet<Register, 32> Defs;
        collectLoopDefs(*L, Defs);
        for (MachineBasicBlock *MBB : L->blocks()) {
          for (auto It = MBB->begin(); It != MBB->end(); ++It) {
            MachineInstr &MI = *It;
            if (!isHoistable(MI))
              continue;
            if (!isInvariant(MI, Defs, TRI)) {
              LLVM_DEBUG(dbgs() << "hoist: skip variant " << MI);
              continue;
            }
            // Take the fence that follows this load, if it is the next
            // instruction: the pair moves as a unit.
            SmallVector<MachineInstr *, 2> Move{&MI};
            auto Next = std::next(It);
            if (Next != MBB->end() && Next->getOpcode() == LGGPU::CHECK)
              Move.push_back(&*Next);
            auto InsertAt = Preheader->getFirstTerminator();
            for (MachineInstr *M : Move) {
              M->removeFromParent();
              Preheader->insert(InsertAt, M);
            }
            LocalChange = true;
            Changed = true;
            break;
          }
          if (LocalChange)
            break;
          // The address of an argument load is materialised by a constant
          // move inside the loop (`v_mov_imm_b32 v6, 0x10800`).  That move is
          // invariant too, and while it stays the load's address registers look
          // loop-defined, so nothing can be hoisted.  Move such moves first and
          // let the next iteration take the loads they feed.
          for (MachineBasicBlock *MBB : L->blocks()) {
            for (auto It = MBB->begin(); It != MBB->end(); ++It) {
              MachineInstr &MI = *It;
              if (MI.getOpcode() != LGGPU::V_MOV_IMM_B32 &&
                  MI.getOpcode() != LGGPU::S_MOV_IMM_B32)
                continue;
              if (!isInvariant(MI, Defs, TRI))
                continue;
              bool FeedsHoistable = false;
              for (const MachineOperand &MO : MI.explicit_operands())
                if (MO.isReg() && MO.isDef() && MO.getReg().isValid() &&
                    hasHoistableUse(*L, MO.getReg(), TRI)) {
                  FeedsHoistable = true;
                  break;
                }
              LLVM_DEBUG(dbgs() << "hoist: const-move candidate " << MI
                                << " invariant=" << isInvariant(MI, Defs, TRI)
                                << " feeds=" << FeedsHoistable << "\n");
              if (!FeedsHoistable)
                continue;
              MI.removeFromParent();
              Preheader->insert(Preheader->getFirstTerminator(), &MI);
              LocalChange = true;
              Changed = true;
              break;
            }
            if (LocalChange)
              break;
          }
          if (LocalChange)
            break;
        }
      }
    }
    return Changed;
  }
};
} // namespace

char LGGPULoopLoadHoist::ID = 0;
INITIALIZE_PASS(LGGPULoopLoadHoist, DEBUG_TYPE,
                "Hoist loop-invariant flat loads", false, false)

FunctionPass *llvm::createLGGPULoopLoadHoistPass() {
  return new LGGPULoopLoadHoist();
}

namespace {

static cl::opt<bool> PromoteConstToSGPR(
    "lggpu-promote-const-to-sgpr",
    cl::desc("Promote V_MOV_IMM_B32 constants used only in AnyRegOp VALU "
             "operands into SGPRs (or ZERO for V_ADDC_U32)"),
    cl::Hidden, cl::init(true));

static cl::opt<bool> NarrowSllB64(
    "lggpu-narrow-sll-b64",
    cl::desc("Narrow V_SLL_B64 with shift count < 32 and only sub0 uses to "
             "V_SLL_B32"),
    cl::Hidden, cl::init(true));

class LGGPUPromoteConstToSGPR final : public MachineFunctionPass {
public:
  static char ID;
  LGGPUPromoteConstToSGPR() : MachineFunctionPass(ID) {}

  bool isScalarOrZero(const MachineRegisterInfo &MRI,
                      const MachineOperand &MO) const {
    if (!MO.isReg() || !MO.getReg())
      return false;
    Register R = MO.getReg();
    if (R == LGGPU::ZERO)
      return true;
    if (R.isVirtual()) {
      const TargetRegisterClass *RC = MRI.getRegClass(R);
      return LGGPU::SGPRRegClass.hasSubClassEq(RC) ||
             LGGPU::SGPR64RegClass.hasSubClassEq(RC) ||
             LGGPU::PREDRegClass.hasSubClassEq(RC);
    }
    return LGGPU::SGPRRegClass.contains(R) ||
           LGGPU::SGPR64RegClass.contains(R) || LGGPU::PREDRegClass.contains(R);
  }

  bool isSafeUse(const MachineRegisterInfo &MRI, const MachineOperand &MO,
                 Register Reg, bool &IsAddcZeroSlot) const {
    if (!MO.isUse() || MO.getSubReg())
      return false;
    const MachineInstr *MI = MO.getParent();
    unsigned OpIdx = MI->getOperandNo(&MO);
    unsigned Opc = MI->getOpcode();
    IsAddcZeroSlot = false;
    switch (Opc) {
    case LGGPU::V_ADDC_U32:
      if (OpIdx != 2 && OpIdx != 3)
        return false;
      if (OpIdx == 3)
        IsAddcZeroSlot = true;
      return !isScalarOrZero(MRI, MI->getOperand(OpIdx == 2 ? 3 : 2));
    case LGGPU::V_ADD_U32:
    case LGGPU::V_SUB_U32:
      // Out: (vd8, rd8), In: (pj2, gj11, gk11, mod2, clmp1)
      if (OpIdx != 3 && OpIdx != 4)
        return false;
      return !isScalarOrZero(MRI, MI->getOperand(OpIdx == 3 ? 4 : 3));
    case LGGPU::V_ADD_I32:
    case LGGPU::V_SUB_I32:
    case LGGPU::V_AND_B32:
    case LGGPU::V_OR_B32:
    case LGGPU::V_XOR_B32:
    case LGGPU::V_MUL_I32:
    case LGGPU::V_MUL_U32:
      // Out: (vd8), In: (pj2, gj11, gk11, ...)
      if (OpIdx != 2 && OpIdx != 3)
        return false;
      return !isScalarOrZero(MRI, MI->getOperand(OpIdx == 2 ? 3 : 2));
    case LGGPU::V_MAD_I32:
    case LGGPU::V_MAD_U32:
      // Out: (vd8), In: (pj2, gj11, gk11, ga11, mod2, clmp1)
      if (OpIdx != 2 && OpIdx != 3 && OpIdx != 4)
        return false;
      for (unsigned Other : {2u, 3u, 4u}) {
        if (Other != OpIdx && isScalarOrZero(MRI, MI->getOperand(Other)))
          return false;
      }
      return true;
    case LGGPU::V_SLL_B32:
    case LGGPU::V_SRL_B32:
    case LGGPU::V_SRA_B32:
    case LGGPU::V_SLL_B64:
    case LGGPU::V_SRL_B64:
    case LGGPU::V_SRA_B64:
      return OpIdx == 3;
    case LGGPU::V_MOV_B32:
      return OpIdx == 2;
    default:
      return false;
    }
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (!PromoteConstToSGPR && !NarrowSllB64)
      return false;
    MachineRegisterInfo &MRI = MF.getRegInfo();
    const TargetInstrInfo *TII = MF.getSubtarget().getInstrInfo();
    bool Changed = false;

    if (NarrowSllB64) {
      auto resolveConstImm = [&](Register R) -> std::optional<int64_t> {
        for (unsigned Depth = 0; Depth < 4; ++Depth) {
          if (!R.isVirtual() || !MRI.hasOneDef(R))
            return std::nullopt;
          const MachineInstr *Def = MRI.getVRegDef(R);
          if (!Def)
            return std::nullopt;
          if (Def->getOpcode() == LGGPU::V_MOV_IMM_B32 &&
              Def->getNumOperands() >= 3 && Def->getOperand(2).isImm())
            return Def->getOperand(2).getImm();
          if (Def->getOpcode() == LGGPU::S_MOV_IMM_B32 &&
              Def->getNumOperands() >= 2 && Def->getOperand(1).isImm())
            return Def->getOperand(1).getImm();
          if (Def->isCopy() && Def->getOperand(1).isReg() &&
              Def->getOperand(1).getSubReg() == 0) {
            R = Def->getOperand(1).getReg();
            continue;
          }
          return std::nullopt;
        }
        return std::nullopt;
      };

      SmallVector<MachineInstr *, 16> SllCandidates;
      for (MachineBasicBlock &MBB : MF) {
        for (MachineInstr &MI : MBB) {
          if (MI.getOpcode() != LGGPU::V_SLL_B64 || MI.getNumOperands() < 6)
            continue;
          if (!MI.getOperand(0).isReg() || !MI.getOperand(0).getReg().isVirtual())
            continue;
          if (!MI.getOperand(1).isReg() ||
              MI.getOperand(1).getReg() != LGGPU::P0)
            continue;
          if (!MI.getOperand(2).isReg() ||
              !MI.getOperand(2).getReg().isVirtual() ||
              MI.getOperand(2).getSubReg() != 0)
            continue;
          if (!MI.getOperand(3).isReg() || MI.getOperand(3).getSubReg() != 0)
            continue;
          if (!MI.getOperand(4).isImm() || !MI.getOperand(5).isImm())
            continue;
          Register Dst = MI.getOperand(0).getReg();
          if (!MRI.hasOneDef(Dst) || MRI.use_nodbg_empty(Dst))
            continue;
          auto Cnt = resolveConstImm(MI.getOperand(3).getReg());
          if (!Cnt || *Cnt < 0 || *Cnt >= 32)
            continue;
          bool OnlySub0 = true;
          for (const MachineOperand &UseMO : MRI.use_nodbg_operands(Dst)) {
            if (!UseMO.isReg() || UseMO.getSubReg() != llvm::sub0) {
              OnlySub0 = false;
              break;
            }
          }
          if (OnlySub0)
            SllCandidates.push_back(&MI);
        }
      }

      for (MachineInstr *MI : SllCandidates) {
        Register Dst = MI->getOperand(0).getReg();
        Register SrcPair = MI->getOperand(2).getReg();
        Register CntReg = MI->getOperand(3).getReg();
        Register SrcLo = MRI.createVirtualRegister(&LGGPU::VGPRRegClass);
        Register DirectLo;
        unsigned DirectLoSub = 0;
        MachineInstr *SrcDef =
            SrcPair.isVirtual() && MRI.hasOneDef(SrcPair)
                ? MRI.getVRegDef(SrcPair)
                : nullptr;
        if (SrcDef && SrcDef->isRegSequence()) {
          // Look straight through REG_SEQUENCE(lo, sub0, hi, sub1) so SrcPair
          // loses its last use and the dead high-word zero copy can be deleted.
          for (unsigned I = 1; I + 1 < SrcDef->getNumOperands(); I += 2) {
            if (SrcDef->getOperand(I + 1).isImm() &&
                SrcDef->getOperand(I + 1).getImm() == llvm::sub0 &&
                SrcDef->getOperand(I).isReg()) {
              DirectLo = SrcDef->getOperand(I).getReg();
              DirectLoSub = SrcDef->getOperand(I).getSubReg();
              break;
            }
          }
        }
        if (DirectLo.isValid()) {
          MRI.clearKillFlags(DirectLo);
          BuildMI(*MI->getParent(), MI, MI->getDebugLoc(),
                  TII->get(TargetOpcode::COPY), SrcLo)
              .addReg(DirectLo, 0, DirectLoSub);
        } else {
          BuildMI(*MI->getParent(), MI, MI->getDebugLoc(),
                  TII->get(TargetOpcode::COPY), SrcLo)
              .addReg(SrcPair, 0, llvm::sub0);
        }
        Register DstLo = MRI.createVirtualRegister(&LGGPU::VGPRRegClass);
        BuildMI(*MI->getParent(), MI, MI->getDebugLoc(),
                TII->get(LGGPU::V_SLL_B32), DstLo)
            .addReg(MI->getOperand(1).getReg())
            .addReg(SrcLo)
            .addReg(CntReg)
            .addImm(MI->getOperand(4).getImm())
            .addImm(MI->getOperand(5).getImm());
        SmallVector<MachineOperand *, 8> Uses;
        for (MachineOperand &UseMO : MRI.use_nodbg_operands(Dst))
          Uses.push_back(&UseMO);
        for (MachineOperand *UseMO : Uses) {
          UseMO->setReg(DstLo);
          UseMO->setSubReg(0);
        }
        MI->eraseFromParent();
        if (SrcDef && SrcDef->isRegSequence() && MRI.use_nodbg_empty(SrcPair))
          SrcDef->eraseFromParent();
        Changed = true;
      }

      // Fold V_SLL_B32(V_SLL_B32(x, c1), c2) -> V_SLL_B32(x, c1 + c2) when
      // 0 <= c1, c2 and c1 + c2 < 32 (cleans up chains left by narrowing).
      auto peelCopy = [&](Register R) -> Register {
        for (unsigned Depth = 0; Depth < 4; ++Depth) {
          if (!R.isVirtual() || !MRI.hasOneDef(R))
            return R;
          const MachineInstr *Def = MRI.getVRegDef(R);
          if (Def && Def->isCopy() && Def->getOperand(1).isReg() &&
              Def->getOperand(1).getSubReg() == 0) {
            R = Def->getOperand(1).getReg();
            continue;
          }
          return R;
        }
        return R;
      };
      for (MachineBasicBlock &MBB : MF) {
        for (MachineInstr &MI : llvm::make_early_inc_range(MBB)) {
          if (MI.getOpcode() != LGGPU::V_SLL_B32 || MI.getNumOperands() < 6)
            continue;
          if (!MI.getOperand(1).isReg() ||
              MI.getOperand(1).getReg() != LGGPU::P0)
            continue;
          if (!MI.getOperand(2).isReg() || MI.getOperand(2).getSubReg() != 0)
            continue;
          if (!MI.getOperand(3).isReg() || MI.getOperand(3).getSubReg() != 0)
            continue;
          auto C2 = resolveConstImm(MI.getOperand(3).getReg());
          if (!C2 || *C2 < 0 || *C2 >= 32)
            continue;
          Register In1 = peelCopy(MI.getOperand(2).getReg());
          if (!In1.isVirtual() || !MRI.hasOneDef(In1))
            continue;
          MachineInstr *Def1 = MRI.getVRegDef(In1);
          if (!Def1 || Def1->getOpcode() != LGGPU::V_SLL_B32 ||
              Def1->getNumOperands() < 6)
            continue;
          if (!Def1->getOperand(1).isReg() ||
              Def1->getOperand(1).getReg() != LGGPU::P0)
            continue;
          if (!Def1->getOperand(2).isReg() ||
              Def1->getOperand(2).getSubReg() != 0)
            continue;
          if (!Def1->getOperand(3).isReg() ||
              Def1->getOperand(3).getSubReg() != 0)
            continue;
          auto C1 = resolveConstImm(Def1->getOperand(3).getReg());
          if (!C1 || *C1 < 0 || *C1 >= 32 || *C1 + *C2 >= 32)
            continue;
          // Ensure Def1 dominates MI: simplest safe check is same MBB and Def1
          // appears before MI.
          if (Def1->getParent() != &MBB)
            continue;
          Register NewCnt = MRI.createVirtualRegister(&LGGPU::SGPRRegClass);
          BuildMI(MBB, MI, MI.getDebugLoc(), TII->get(LGGPU::S_MOV_IMM_B32),
                  NewCnt)
              .addImm(*C1 + *C2);
          Register OrigSrc = Def1->getOperand(2).getReg();
          MRI.clearKillFlags(OrigSrc);
          Register OrigVal = MRI.createVirtualRegister(&LGGPU::VGPRRegClass);
          BuildMI(MBB, MI, MI.getDebugLoc(), TII->get(TargetOpcode::COPY),
                  OrigVal)
              .addReg(OrigSrc);
          MI.getOperand(2).setReg(OrigVal);
          MI.getOperand(3).setReg(NewCnt);
          Changed = true;
        }
      }
    }

    if (!PromoteConstToSGPR)
      return Changed;

    SmallVector<MachineInstr *, 16> Candidates;
    for (MachineBasicBlock &MBB : MF) {
      for (MachineInstr &MI : MBB) {
        if (MI.getOpcode() != LGGPU::V_MOV_IMM_B32 || MI.getNumOperands() < 3)
          continue;
        if (!MI.getOperand(0).isReg() || !MI.getOperand(0).getReg().isVirtual())
          continue;
        if (!MI.getOperand(1).isReg() ||
            MI.getOperand(1).getReg() != LGGPU::P0 ||
            !MI.getOperand(2).isImm())
          continue;
        Register Dst = MI.getOperand(0).getReg();
        if (!MRI.hasOneDef(Dst) ||
            MRI.getRegClass(Dst) != &LGGPU::VGPRRegClass ||
            MRI.use_nodbg_empty(Dst))
          continue;
        bool AllSafe = true;
        bool AllAddcZero = (MI.getOperand(2).getImm() == 0);
        for (const MachineOperand &UseMO : MRI.use_nodbg_operands(Dst)) {
          bool AddcSlot = false;
          if (!isSafeUse(MRI, UseMO, Dst, AddcSlot)) {
            AllSafe = false;
            break;
          }
          if (!AddcSlot)
            AllAddcZero = false;
        }
        if (AllSafe)
          Candidates.push_back(&MI);
        (void)AllAddcZero;
      }
    }

    for (MachineInstr *MI : Candidates) {
      Register Dst = MI->getOperand(0).getReg();
      int64_t Imm = MI->getOperand(2).getImm();
      // Re-verify no earlier rewrite placed a second SGPR on a shared user.
      bool AllSafe = true;
      bool AllAddcZero = (Imm == 0);
      for (const MachineOperand &UseMO : MRI.use_nodbg_operands(Dst)) {
        bool AddcSlot = false;
        if (!isSafeUse(MRI, UseMO, Dst, AddcSlot)) {
          AllSafe = false;
          break;
        }
        if (!AddcSlot)
          AllAddcZero = false;
      }
      if (!AllSafe)
        continue;
      if (AllAddcZero) {
        MRI.replaceRegWith(Dst, LGGPU::ZERO);
        MI->eraseFromParent();
      } else {
        // Also replace any V_ADDC_U32 op3 uses directly with ZERO when Imm==0.
        if (Imm == 0) {
          SmallVector<MachineOperand *, 8> ZeroUses;
          for (MachineOperand &UseMO : MRI.use_nodbg_operands(Dst)) {
            const MachineInstr *UseMI = UseMO.getParent();
            if (UseMI->getOpcode() == LGGPU::V_ADDC_U32 &&
                UseMI->getOperandNo(&UseMO) == 3)
              ZeroUses.push_back(&UseMO);
          }
          for (MachineOperand *UseMO : ZeroUses)
            UseMO->setReg(LGGPU::ZERO);
        }
        if (MRI.use_nodbg_empty(Dst)) {
          MI->eraseFromParent();
        } else {
          Register SReg = MRI.createVirtualRegister(&LGGPU::SGPRRegClass);
          BuildMI(*MI->getParent(), MI, MI->getDebugLoc(),
                  TII->get(LGGPU::S_MOV_IMM_B32), SReg)
              .addImm(Imm);
          MRI.replaceRegWith(Dst, SReg);
          MI->eraseFromParent();
        }
      }
      Changed = true;
    }

    // Also forward COPY / V_MOV_B32 from virtual SGPR (or SGPR64 subreg,
    // including 2-hop COPYs through VGPR64) into VGPR when every use is a
    // safe AnyRegOp slot (at most one SGPR read per VALU op).
    auto resolveScalarSrc = [&](Register &Src, unsigned &SrcSub) -> bool {
      for (unsigned Depth = 0; Depth < 4; ++Depth) {
        if (!Src.isVirtual())
          return false;
        const TargetRegisterClass *RC = MRI.getRegClass(Src);
        if (SrcSub == 0 && RC == &LGGPU::SGPRRegClass)
          return true;
        if (SrcSub != 0 && RC == &LGGPU::SGPR64RegClass)
          return true;
        if (!MRI.hasOneDef(Src))
          return false;
        const MachineInstr *DefMI = MRI.getVRegDef(Src);
        if (!DefMI || DefMI->getOpcode() != TargetOpcode::COPY ||
            DefMI->getNumOperands() < 2 || !DefMI->getOperand(1).isReg())
          return false;
        if (DefMI->getOperand(0).getSubReg())
          return false;
        unsigned NextSub = DefMI->getOperand(1).getSubReg();
        if (NextSub != 0 && SrcSub != 0)
          return false;
        Src = DefMI->getOperand(1).getReg();
        if (NextSub != 0)
          SrcSub = NextSub;
      }
      return false;
    };
    struct ScalarCopyCand {
      MachineInstr *MI;
      Register Src;
      unsigned SrcSub;
    };
    SmallVector<ScalarCopyCand, 16> ScalarCopies;
    for (MachineBasicBlock &MBB : MF) {
      for (MachineInstr &MI : MBB) {
        Register Dst, Src;
        unsigned SrcSub = 0;
        if (MI.getOpcode() == TargetOpcode::COPY && MI.getNumOperands() >= 2) {
          if (!MI.getOperand(0).isReg() || !MI.getOperand(1).isReg())
            continue;
          Dst = MI.getOperand(0).getReg();
          Src = MI.getOperand(1).getReg();
          SrcSub = MI.getOperand(1).getSubReg();
          if (MI.getOperand(0).getSubReg())
            continue;
        } else if (MI.getOpcode() == LGGPU::V_MOV_B32 &&
                   MI.getNumOperands() >= 3) {
          if (!MI.getOperand(0).isReg() || !MI.getOperand(1).isReg() ||
              !MI.getOperand(2).isReg())
            continue;
          if (MI.getOperand(1).getReg() != LGGPU::P0 ||
              MI.getOperand(0).getSubReg())
            continue;
          Dst = MI.getOperand(0).getReg();
          Src = MI.getOperand(2).getReg();
          SrcSub = MI.getOperand(2).getSubReg();
        } else {
          continue;
        }
        if (!Dst.isVirtual())
          continue;
        if (!MRI.hasOneDef(Dst) ||
            MRI.getRegClass(Dst) != &LGGPU::VGPRRegClass ||
            MRI.use_nodbg_empty(Dst))
          continue;
        if (!resolveScalarSrc(Src, SrcSub))
          continue;
        bool AllSafe = true;
        for (const MachineOperand &UseMO : MRI.use_nodbg_operands(Dst)) {
          bool AddcSlot = false;
          if (!isSafeUse(MRI, UseMO, Dst, AddcSlot)) {
            AllSafe = false;
            break;
          }
        }
        if (AllSafe)
          ScalarCopies.push_back({&MI, Src, SrcSub});
      }
    }
    for (const ScalarCopyCand &C : ScalarCopies) {
      MachineInstr *MI = C.MI;
      Register Dst = MI->getOperand(0).getReg();
      Register Src = C.Src;
      unsigned SrcSub = C.SrcSub;
      bool AllSafe = true;
      for (const MachineOperand &UseMO : MRI.use_nodbg_operands(Dst)) {
        bool AddcSlot = false;
        if (!isSafeUse(MRI, UseMO, Dst, AddcSlot)) {
          AllSafe = false;
          break;
        }
      }
      if (!AllSafe)
        continue;
      if (SrcSub == 0) {
        MRI.replaceRegWith(Dst, Src);
      } else {
        SmallVector<MachineOperand *, 8> Uses;
        for (MachineOperand &UseMO : MRI.use_nodbg_operands(Dst))
          Uses.push_back(&UseMO);
        for (MachineOperand *UseMO : Uses) {
          UseMO->setReg(Src);
          UseMO->setSubReg(SrcSub);
          if (UseMO->isKill())
            UseMO->setIsKill(false);
        }
      }
      MI->eraseFromParent();
      Changed = true;
    }
    return Changed;
  }
};

} // namespace

char LGGPUPromoteConstToSGPR::ID = 0;
INITIALIZE_PASS(LGGPUPromoteConstToSGPR, "lggpu-promote-const-to-sgpr",
                "Promote V_MOV_IMM_B32 constants used in AnyRegOp operands to SGPRs",
                false, false)

FunctionPass *llvm::createLGGPUPromoteConstToSGPRPass() {
  return new LGGPUPromoteConstToSGPR();
}
