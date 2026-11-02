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
#include "llvm/Support/CommandLine.h"

#define GET_INSTRINFO_ENUM
#include "LGGPUGenInstrInfo.inc"

using namespace llvm;

#define DEBUG_TYPE "lggpu-flat-load-fence"

namespace {

/// Move the completion fence from "right after the load" to "right before the
/// first instruction that can observe the load's result".  Off by default: the
/// immediate placement is the conservative policy this backend shipped with,
/// and a late fence is only sound while nothing reorders the block.  The
/// compile command uses -pre-RA-sched=source, which keeps source order.
///
/// Why it matters: a group of 32 work-items that loads five values pays five
/// full completion waits, and on this target each wait drains every completion
/// class (mask 15).  BabelStream Copy measures ~50 us per work-group with
/// chunked dispatch, which is the same order as a handful of those waits --
/// see journal/lg200/lacm-vs-native-20261101.md section 47.
static llvm::cl::opt<bool> FlatFenceLate(
    "lggpu-flat-fence-late",
    llvm::cl::desc("Fence LGGPU flat loads only before their first consumer"),
    llvm::cl::Hidden, llvm::cl::init(false));

/// Which completion classes the load fence waits for (INST_LO[3:0]): bit0=k,
/// bit1=vm, bit2=vs, bit3=sm.  Vendor compute streams use the whole subset
/// range instead of pinning 0xf -- in one corpus the counts are 0x1 196k,
/// 0xa 93k, 0xf 54k, 0x4 47k, 0xc 20k -- so 15 is a choice, not a constant
/// (unofficial-loongarch-intrinsics-guide/docs/gpu/compute-corpus.md, and
/// journal/lg200/lacm-vs-native-20261101.md section 51).  A flat vector load
/// only needs the vector-memory class, so 2 is the interesting experiment;
/// 15 stays the default until a device run shows another mask is both correct
/// and faster.  The function-entry guard keeps its own hard-coded 15: that one
/// is byte-identical to the vendor prologue.
static llvm::cl::opt<unsigned> FlatFenceMask(
    "lggpu-flat-fence-mask",
    llvm::cl::desc("INST_LO[3:0] completion classes a flat-load fence waits on"),
    llvm::cl::init(15));

/// An instruction a delayed fence must stay in front of: anything that can
/// observe memory, transfer control, or end the block.
bool isLateFenceBoundary(const MachineInstr &MI) {
  return MI.isBarrier() || MI.isCall() || MI.isTerminator() || MI.mayStore() ||
         MI.getOpcode() == LGGPU::CHECK;
}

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

  /// True when \p Later defines a register that overlaps any run result.
  /// Skipping such an instruction over a pending load would make the two
  /// writes race for the same register, so it ends the run as well.
  ///
  /// The comparison must be register overlap, not register identity: a 64-bit
  /// flat load defines the pair `v8_v9` while its consumer names `v8`, and
  /// exact identity misses that dependency.  This backend learned it the hard
  /// way -- the delayed-fence scan silently walked a `v_add_u32 ... v8 ...`
  /// past the `load_v_flat_b64 -> v8_v9` that defined it until
  /// `tools/check_fence_order.py` flagged the emitted assembly
  /// (journal/lg200/lacm-vs-native-20261101.md section 54).
  static bool overwritesRunResult(const MachineInstr &Later,
                                  ArrayRef<MachineInstr *> Run,
                                  const TargetRegisterInfo *TRI) {
    for (const MachineOperand &MO : Later.explicit_operands()) {
      if (!MO.isReg() || !MO.isDef() || !MO.getReg().isValid())
        continue;
      for (const MachineInstr *Earlier : Run)
        for (const MachineOperand &Def : Earlier->explicit_operands())
          if (Def.isReg() && Def.isDef() && Def.getReg().isValid() &&
              TRI->regsOverlap(Def.getReg(), MO.getReg()))
            return true;
    }
    return false;
  }

  /// True if \p Later reads a register overlapping any run result.
  /// Such a load must be fenced before it runs, so a run never swallows it.
  static bool readsRunResult(const MachineInstr &Later,
                             ArrayRef<MachineInstr *> Run,
                             const TargetRegisterInfo *TRI) {
    for (const MachineOperand &MO : Later.explicit_operands()) {
      if (!MO.isReg() || !MO.isUse() || !MO.getReg().isValid())
        continue;
      for (const MachineInstr *Earlier : Run)
        for (const MachineOperand &Def : Earlier->explicit_operands())
          if (Def.isReg() && Def.isDef() && Def.getReg().isValid() &&
              TRI->regsOverlap(Def.getReg(), MO.getReg()))
            return true;
    }
    return false;
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    const TargetInstrInfo *TII = MF.getSubtarget<LGGPUSubtarget>().getInstrInfo();
    const TargetRegisterInfo *TRI = MF.getSubtarget().getRegisterInfo();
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
               isFusableLoad(*Fused) && !readsRunResult(*Fused, Run, TRI)) {
          Run.push_back(&*Fused);
          ++Fused;
        }
        // Late mode also *reaches* further: an instruction that neither reads
        // nor overwrites this run's results does not force the wait, so the
        // fence can cover every independent load up to the first real observer.
        // That is what turns "one fence per load" into "one fence per consumer
        // point" on kernels with several independent loads.
        if (FlatFenceLate) {
          auto Scan = std::next(MachineBasicBlock::iterator(Run.back()));
          while (Scan != MBB.end()) {
            if (readsRunResult(*Scan, Run, TRI) || overwritesRunResult(*Scan, Run, TRI) ||
                isLateFenceBoundary(*Scan))
              break;
            if (isFusableLoad(*Scan))
              Run.push_back(&*Scan);
            ++Scan;
          }
        }
        MachineInstr *Last = Run.back();
        // Where does the first observer of this run live?  Only the late mode
        // asks: the default keeps the fence immediately after the loads.
        MachineBasicBlock::iterator InsertAt = std::next(MachineBasicBlock::iterator(Last));
        if (FlatFenceLate) {
          for (auto Scan = InsertAt; Scan != MBB.end(); ++Scan) {
            if (readsRunResult(*Scan, Run, TRI) || overwritesRunResult(*Scan, Run, TRI) ||
                isLateFenceBoundary(*Scan)) {
              InsertAt = Scan;
              break;
            }
          }
        }
        BuildMI(MBB, InsertAt, Last->getDebugLoc(), TII->get(LGGPU::CHECK))
            .addImm(FlatFenceMask & 0xf ? FlatFenceMask & 0xf : 15);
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
