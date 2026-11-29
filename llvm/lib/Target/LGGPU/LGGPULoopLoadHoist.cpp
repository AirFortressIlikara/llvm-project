//===-- LGGPULoopLoadHoist.cpp - move invariant loads out of a group loop --===//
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
// load plus the completion CHECK that LGGPUFlatLoadFence puts after it
// (journal/lg200/lacm-vs-native-20261101.md section 58).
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
// same way it already hoists the geometry reads -- journal section 59.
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
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineDominators.h"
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
    cl::desc("Hoist loop-invariant flat loads (and their completion fence) into "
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
      // dependency (the same mistake as the fence pass, journal section 54).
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
