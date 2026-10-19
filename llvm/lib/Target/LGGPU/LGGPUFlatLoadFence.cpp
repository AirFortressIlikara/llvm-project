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
bool needsCompletionCheck(const MachineInstr &MI) {
  if (MI.mayLoad())
    return true;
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

class LGGPUFlatLoadFence final : public MachineFunctionPass {
public:
  static char ID;
  LGGPUFlatLoadFence() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override {
    const TargetInstrInfo *TII = MF.getSubtarget<LGGPUSubtarget>().getInstrInfo();
    bool Changed = false;
    for (MachineBasicBlock &MBB : MF) {
      for (auto It = MBB.begin(); It != MBB.end(); ++It) {
        if (!needsCompletionCheck(*It))
          continue;
        // Insert after `It`, not before it: CHECK must wait for this load.
        // The loop then advances past the load and visits the inserted CHECK;
        // since CHECK has another opcode, it cannot insert a second fence.
        BuildMI(MBB, std::next(It), It->getDebugLoc(), TII->get(LGGPU::CHECK))
            .addImm(15);
        Changed = true;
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
