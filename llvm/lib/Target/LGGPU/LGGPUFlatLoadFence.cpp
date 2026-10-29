//===-- LGGPUFlatLoadFence.cpp - wait before consuming flat loads ---------===//
//
// On LG200 a flat load can still be pending when the next instruction reads
// its destination.  The KCD probe first read the old address-low value from
// v0; inserting CHECK before that read produced the initialized BO value.
// Put the fence directly after each selected flat load, late enough that no
// machine scheduler can move a dependent use back across it.  This pass does
// not try to prove which later instruction first consumes the load: the simple
// one-load/one-CHECK rule is deliberate while completion latency is not fully
// modelled. SM loads and atomics use the same conservative completion point.
// An atomic returning an old value also needs this wait. Ordinary stores
// and ordinary arithmetic do not enter this pass. Native MMA also receives
// a completion CHECK before consuming its result or restoring the lane mask;
// this is a conservative probe boundary, not a claim that MMA accesses memory.
//
//===----------------------------------------------------------------------===//

#include "LGGPU.h"
#include "LGGPUSubtarget.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/InitializePasses.h"

#define GET_INSTRINFO_ENUM
#include "LGGPUGenInstrInfo.inc"

using namespace llvm;

#define DEBUG_TYPE "lggpu-flat-load-fence"

namespace {

/// Wait for every declared memory read, including read/modify/write atomics.
/// TableGen already owns mayLoad; duplicating its opcode list risks forgetting
/// a new read. Register-only MMA is the deliberate non-memory exception.
/// This conservative compiler policy does not assert that every opcode needs
/// the wait on every input. Unsupported rows remain rejected by the IR check.
bool isMMACompletionPoint(const MachineInstr &MI) {
  switch (MI.getOpcode()) {
  case LGGPU::MMA323216_I8_I8_ACC:
  case LGGPU::MMA323216_I8_U8_ACC:
  case LGGPU::MMA323216_U8_I8_ACC:
  case LGGPU::MMA323216_U8_U8_ACC:
  case LGGPU::V_MMA_8816_I8_I8_I32:
  case LGGPU::V_MMA_8816_I8_U8_I32:
  case LGGPU::V_MMA_8816_U8_I8_I32:
  case LGGPU::V_MMA_8816_U8_U8_I32:
    return true;
  default:
    return false;
  }
}

bool needsCompletionCheck(const MachineInstr &MI) {
  return MI.mayLoad() || isMMACompletionPoint(MI);
}

/// A pure flat load can join a fused completion run; an MMA cannot (it clobbers
/// a register quad and has its own boundary).
bool isFusableLoad(const MachineInstr &MI) {
  return MI.mayLoad() && !isMMACompletionPoint(MI);
}

class LGGPUFlatLoadFence final : public MachineFunctionPass {
public:
  static char ID;
  LGGPUFlatLoadFence() : MachineFunctionPass(ID) {}

  /// True if \p Later reads a register defined by any instruction in \p Run.
  /// Such a load must be fenced before it runs, so a run never swallows it.
  static bool readsRunResult(const MachineInstr &Later,
                             ArrayRef<MachineInstr *> Run) {
    for (const MachineOperand &MO : Later.explicit_operands()) {
      if (!MO.isReg() || !MO.isUse())
        continue;
      for (const MachineInstr *Earlier : Run) {
        bool Defined = false;
        for (const MachineOperand &Def : Earlier->explicit_operands())
          if (Def.isReg() && Def.isDef() && Def.getReg() == MO.getReg()) {
            Defined = true;
            break;
          }
        if (Defined)
          return true;
      }
    }
    return false;
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    const TargetInstrInfo *TII = MF.getSubtarget<LGGPUSubtarget>().getInstrInfo();
    bool Changed = false;
    for (MachineBasicBlock &MBB : MF) {
      for (auto It = MBB.begin(); It != MBB.end();) {
        if (!needsCompletionCheck(*It)) {
          ++It;
          continue;
        }
        // A run of independent flat loads only needs one completion point: the
        // first use of any of their results comes after the run. A load that
        // consumes an earlier load's result ends the run (it must wait first).
        SmallVector<MachineInstr *, 8> Run{&*It};
        auto Fused = std::next(It);
        while (isFusableLoad(*It) && Fused != MBB.end() &&
               isFusableLoad(*Fused) && !readsRunResult(*Fused, Run)) {
          Run.push_back(&*Fused);
          ++Fused;
        }
        MachineInstr *Last = Run.back();
        // Insert after the last load of the run: CHECK must wait for all of
        // them, and every use is later in the block.
        BuildMI(MBB, std::next(MachineBasicBlock::iterator(Last)),
                Last->getDebugLoc(), TII->get(LGGPU::CHECK))
            .addImm(15);
        Changed = true;
        It = MachineBasicBlock::iterator(Last);
        ++It;
      }
    }
    return Changed;
  }
};
} // namespace

char LGGPUFlatLoadFence::ID = 0;
INITIALIZE_PASS(LGGPUFlatLoadFence, DEBUG_TYPE,
                "Fence LGGPU flat loads before their consumers", false, false)

FunctionPass *llvm::createLGGPUFlatLoadFencePass() {
  return new LGGPUFlatLoadFence();
}
