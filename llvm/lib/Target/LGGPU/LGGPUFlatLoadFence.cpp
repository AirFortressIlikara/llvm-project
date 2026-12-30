//===-- LGGPUFlatLoadFence.cpp - wait before consuming flat loads ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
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
/// chunked dispatch, which is the same order as a handful of those waits.
static llvm::cl::opt<bool> FlatFenceLate(
    "lggpu-flat-fence-late",
    llvm::cl::desc("[legacy, superseded by -lggpu-flat-fence-split-class] "
                   "Fence LGGPU flat loads only before their first consumer"),
    llvm::cl::Hidden, llvm::cl::init(false));

/// Which completion classes the load fence waits for (INST_LO[3:0]): bit0=k,
/// bit1=vm, bit2=vs, bit3=sm.  Vendor compute streams use the whole subset
/// range instead of pinning 0xf -- in one corpus the counts are 0x1 196k,
/// 0xa 93k, 0xf 54k, 0x4 47k, 0xc 20k -- so 15 is a choice, not a constant
/// (unofficial-loongarch-intrinsics-guide/docs/gpu/compute-corpus.md).  A flat
/// vector load only needs the vector-memory class, so 2 is the interesting
/// experiment; 15 stays the default until a device run shows another mask is
/// both correct and faster.  The function-entry guard keeps its own hard-coded
/// 15: that one is byte-identical to the vendor prologue.
static llvm::cl::opt<bool> FlatFenceAutoMask(
    "lggpu-flat-fence-auto-mask",
    llvm::cl::desc("[legacy, superseded by -lggpu-flat-fence-split-class] "
                   "Wait only for the completion classes the function touches"),
    llvm::cl::Hidden, llvm::cl::init(false));

static llvm::cl::opt<unsigned> FlatFenceMask(
    "lggpu-flat-fence-mask",
    llvm::cl::desc(
        "INST_LO[3:0] completion classes a flat-load fence waits on"),
    llvm::cl::init(15));

/// A completion CHECK that exists only to order a flat store does not have to
/// drain right after the store.  Nothing between the store and the end of its
/// block reads that memory unless an instruction with a memory operand comes
/// between them, so the drain can move to the block's terminator -- where the
/// backend already has a control-transfer CHECK -- and merge into it.  This is
/// what turns "one drain per store" into "one drain per block": the wide copy
/// loop measured issues three vector stores and paid four
/// full drains per iteration for them.
static llvm::cl::opt<bool> LateStoreFence(
    "lggpu-late-store-fence",
    llvm::cl::desc("Move a flat store's completion check to the block end"),
    llvm::cl::Hidden, llvm::cl::init(true));

/// True when every memory operand of \p MI addresses a kernel argument, i.e.
/// a buffer the runtime bound for this launch.  A store there has no reader
/// inside the wave that needs the drain: it only has to reach memory before the
/// wave exits, which the dispatch completion already requires.  The ISel store
/// case cannot tell those apart from the private pool (both are flat stores in
/// a native kernel), so it fences every one of them, and a V-item loop pays
/// that drain once per vector store.
static bool storesOnlyKernelBuffers(const MachineInstr &MI) {
  bool Any = false;
  for (const MachineMemOperand *MO : MI.memoperands()) {
    // Address space 1 is a buffer the runtime bound for this launch.  The
    // private pool and software local storage are flat (address space 0) by the
    // time they reach ISel, which is why the store case fences every flat store
    // in a native kernel; the address space is the one property that survives
    // to this point (the memoperand's IR value is a register address here).
    if (MO->getAddrSpace() != 1)
      return false;
    Any = true;
  }
  return Any;
}

/// Drain pending stores in front of every raw barrier.
///
/// A raw `barrier` only rendezvouses the waves of a group; it does not make the
/// scratch or flat writes of one wave visible to the others.  Measured on
/// hardware: a probe whose wave 0 stores a sentinel, calls
/// `barrier` and has every lane read the cell back still sees the old value, so
/// a multi-wave group needs a completion wait *before* the rendezvous as well.
/// Off by default: single-wave kernels have no need for it and the vendor's
/// single-wave streams do not pay for it.
static llvm::cl::opt<bool> BarrierFence(
    "lggpu-barrier-fence",
    llvm::cl::desc("[legacy, now built into -lggpu-flat-fence-split-class] "
                   "Drain pending memory before every raw barrier"),
    llvm::cl::Hidden, llvm::cl::init(false));

/// True when some later instruction in the same block may read memory: the
/// store's completion then still has to be ordered before it.
static bool blockReadsAfter(const MachineInstr &MI) {
  const MachineBasicBlock *MBB = MI.getParent();
  for (auto It = std::next(MI.getIterator()); It != MBB->end(); ++It)
    if (It->mayLoad())
      return true;
  return false;
}

/// The classes an existing CHECK waits for (operand 0 is the immediate mask).
/// Drop the per-store completion drain when the store only writes a kernel
/// argument buffer and nothing later in the block reads memory: nothing in the
/// wave can observe that store before it exits, so the drain buys nothing.
/// This is the narrow version of -lggpu-late-store-fence (which moved every
/// store check to the block end and broke CTS vstore_local): stores to the
/// private pool or to software-local storage keep their check exactly as
/// before, and so does any store followed by a load in the same block.
static llvm::cl::opt<bool> DropBufferStoreFence(
    "lggpu-drop-buffer-store-fence",
    llvm::cl::desc("Skip the completion drain after stores to kernel buffers"),
    llvm::cl::Hidden, llvm::cl::init(true));

static unsigned checkMask(const MachineInstr &MI) {
  return MI.getNumOperands() ? (unsigned)MI.getOperand(0).getImm() & 0xf : 15;
}

/// True for an instruction whose only memory effect is the store, so a CHECK
/// that directly follows it orders nothing but that store and may be moved to
/// the first observer (or dropped when nothing observes it).
///
/// A read-modify-write atomic also declares mayStore, but its CHECK orders the
/// *value it returns*: moving that CHECK behind the consumer lets the consumer
/// read the addend instead of the old memory value. Measured 2026-11-06 on
/// `atomic_v_flat_inc_u32`: the CHECK was emitted, then the late-store pass
/// spliced it past both stores and the consumer, so every lane of
/// `__lggpu_ticket` got 0x7fffffff back (the addend) while the counter cell
/// advanced correctly -- and only in kernels that also contained
/// `__lggpu_first_lane`, whose extra register pressure changed the placement.
bool isPureStore(const MachineInstr &MI) {
  return MI.mayStore() && !MI.mayLoad();
}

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
bool isMMA323216WinOpcode(unsigned Opc) {
  switch (Opc) {
  case LGGPU::MMA323216_I8_I8_ACC_WIN:
  case LGGPU::MMA323216_I8_U8_ACC_WIN:
  case LGGPU::MMA323216_U8_I8_ACC_WIN:
  case LGGPU::MMA323216_U8_U8_ACC_WIN:
  case LGGPU::MMA323216_I8_I8_ACC_WIN2:
  case LGGPU::MMA323216_I8_U8_ACC_WIN2:
  case LGGPU::MMA323216_U8_I8_ACC_WIN2:
  case LGGPU::MMA323216_U8_U8_ACC_WIN2:
  case LGGPU::MMA323216_I8_I8_ACC_WIN3:
  case LGGPU::MMA323216_U8_U8_ACC_WIN3:
  case LGGPU::MMA323216_I8_I8_ACC_WIN4:
  case LGGPU::MMA323216_U8_U8_ACC_WIN4:
    return true;
  default:
    return false;
  }
}

bool isMMACompletionPoint(const MachineInstr &MI) {
  switch (MI.getOpcode()) {
  case LGGPU::MMA323216_I8_I8_ACC:
  case LGGPU::MMA323216_I8_U8_ACC:
  case LGGPU::MMA323216_U8_I8_ACC:
  case LGGPU::MMA323216_U8_U8_ACC:
  case LGGPU::V_MMA_323216_I8_I8_I32:
  case LGGPU::V_MMA_323216_I8_U8_I32:
  case LGGPU::V_MMA_323216_U8_I8_I32:
  case LGGPU::V_MMA_323216_U8_U8_I32:
  case LGGPU::V_MMA_8816_I8_I8_I32:
  case LGGPU::V_MMA_8816_I8_U8_I32:
  case LGGPU::V_MMA_8816_U8_I8_I32:
  case LGGPU::V_MMA_8816_U8_U8_I32:
    return true;
  default:
    return isMMA323216WinOpcode(MI.getOpcode());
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

/// Pick the completion classes a function's load fences need instead of always
/// waiting for all four.  This is the mechanical form of the corpus observation
/// that vendor streams use the whole subset range rather than pinning 0xf:
/// a function whose only memory traffic is vector global
/// loads and stores cannot have anything pending in the k (scalar) or sm
/// (shared) classes, so waiting for those is pure latency.
///
/// Conservative by construction: an unknown load opcode, an atomic, an MMA, an
/// SM (shared) load or a barrier falls back to 15.  The store class (vs) is
/// kept whenever the function stores, because a later load may alias that store
/// and OpenCL C requires the write to be visible.
///
/// Scalar loads are assumed to belong to the k class.  The guide names the bits
/// (k, vm, vs, sm) but does not say which opcode family feeds which class, so
/// this mapping is the part most likely to be wrong; that is why auto-mask is
/// off by default and why tools/mask_sweep.sh is the experiment that decides.
/// Completion class a single load's own fence has to wait for.
///
/// The vendor's streams never drain all four classes at a load fence: in the
/// dispatched fp32 kernel the 226 CHECK rows split 111 x 0xb, 58 x 0xa, 32 x
/// 0x8, 24 x 0x4 and 1 x 0x2, i.e. every wait names exactly the classes that
/// can feed the consumer in front of it.  This backend emitted 0xf at every
/// site, which is a strictly stronger and slower wait -- 11 of them per 64-FMA
/// iteration of the staged kernel, against 4.6 in theirs.
///
/// Unknown opcodes still return 15: a wrong narrow mask is a data race, while a
/// wide one is only slow.
static unsigned loadClassMask(unsigned Opcode) {
  switch (Opcode) {
  case LGGPU::LOAD_V_FLAT_B32:
  case LGGPU::LOAD_V_FLAT_B64:
  case LGGPU::LOAD_V_FLAT_B96:
  case LGGPU::LOAD_V_FLAT_B128:
  case LGGPU::LOAD_V_FLAT_I8:
  case LGGPU::LOAD_V_FLAT_I16:
  case LGGPU::LOAD_V_FLAT_U8:
  case LGGPU::LOAD_V_FLAT_U16:
  case LGGPU::LOAD_V_BUFF_B32:
  case LGGPU::LOAD_V_BUFF_B64:
  case LGGPU::LOAD_V_BUFF_B96:
  case LGGPU::LOAD_V_BUFF_B128:
  case LGGPU::LOAD_V_BUFF_I8:
  case LGGPU::LOAD_V_BUFF_I16:
  case LGGPU::LOAD_V_BUFF_U8:
  case LGGPU::LOAD_V_BUFF_U16:
    return 2; // vm: vector memory
  case LGGPU::LOAD_SM_B32:
  case LGGPU::LOAD_SM_B64:
  case LGGPU::LOAD_SM_I8:
  case LGGPU::LOAD_SM_I16:
  case LGGPU::LOAD_SM_U8:
  case LGGPU::LOAD_SM_U16:
  case LGGPU::LOAD_SM_INTERP:
  case LGGPU::LOAD_SM_SWIZZLE_B64:
  case LGGPU::LOAD_SM_MATRIX_X1:
  case LGGPU::LOAD_SM_MATRIX_X2:
  case LGGPU::LOAD_SM_MATRIX_X4:
    return 8; // sm: shared memory
  case LGGPU::COPY_SM_FROM_GLOBAL:
    return 2 | 8; // vm -> sm async copy
  case LGGPU::COPY_SM_TO_GLOBAL:
    return 4 | 8; // sm -> vs async copy
  case LGGPU::LOAD_S_FLAT_W1:
  case LGGPU::LOAD_S_FLAT_W2:
  case LGGPU::LOAD_S_FLAT_W4:
  case LGGPU::LOAD_S_FLAT_W8:
  case LGGPU::LOAD_S_FLAT_W16:
  case LGGPU::LOAD_S_BUFF_W1:
  case LGGPU::LOAD_S_BUFF_W2:
  case LGGPU::LOAD_S_BUFF_W4:
  case LGGPU::LOAD_S_BUFF_W8:
  case LGGPU::LOAD_S_BUFF_W16:
    return 1; // k: scalar memory
  default:
    return 15;
  }
}

/// Union the completion classes of every instruction in a fused wait run.
/// Looking only at Run.back() drops earlier classes when a run mixes e.g. a
/// flat vector load (vm=2) and a shared-memory load (sm=8).
static unsigned runClassMask(ArrayRef<MachineInstr *> Run) {
  unsigned Mask = 0;
  for (const MachineInstr *MI : Run)
    Mask |= loadClassMask(MI->getOpcode());
  return Mask ? (Mask & 0xf) : 15;
}

/// Fence each load for its own completion class instead of draining all four.
/// Off by default: a narrow mask that does not cover the consumer is a data
/// race, so this is opt-in until the fp32 kernel has been checked on hardware.
static llvm::cl::opt<bool> FlatFenceSiteMask(
    "lggpu-flat-fence-site-mask",
    llvm::cl::desc("[legacy, superseded by -lggpu-flat-fence-split-class] "
                   "Fence a load for its own completion class"),
    llvm::cl::Hidden, llvm::cl::init(false));

/// Track VM (flat vector) and SM (shared memory) loads in separate scoreboard
/// sets so a consumer reading only SM results emits `check sm` without draining
/// in-flight VM loads (and vice versa), modelled on AMDGPU's split vmcnt /
/// lgkmcnt counters in SIInsertWaitcnts.
static llvm::cl::opt<bool> FlatFenceSplitClass(
    "lggpu-flat-fence-split-class",
    llvm::cl::desc(
        "Track VM and SM loads separately and emit per-class CHECK waits"),
    llvm::cl::Hidden, llvm::cl::init(true));

static unsigned classifyFunctionMask(const MachineFunction &MF) {
  bool SawLoad = false;
  unsigned Mask = 0;
  for (const MachineBasicBlock &MBB : MF)
    for (const MachineInstr &MI : MBB) {
      // Not MI.isBarrier(): EXIT and the branch opcodes are barriers too, so
      // that test bails out of every kernel and the automatic mask silently
      // stays 15 -- which is exactly what the first version did.
      if (MI.isCall() || isMMACompletionPoint(MI))
        return 15;
      if (MI.mayStore())
        Mask |= 4; // vs
      if (!MI.mayLoad())
        continue;
      SawLoad = true;
      switch (MI.getOpcode()) {
      case LGGPU::LOAD_V_BUFF_B128:
      case LGGPU::LOAD_V_BUFF_B32:
      case LGGPU::LOAD_V_BUFF_B64:
      case LGGPU::LOAD_V_BUFF_B96:
      case LGGPU::LOAD_V_BUFF_FMTDESC_C1:
      case LGGPU::LOAD_V_BUFF_FMTDESC_C2:
      case LGGPU::LOAD_V_BUFF_FMTDESC_C3:
      case LGGPU::LOAD_V_BUFF_FMTDESC_C4:
      case LGGPU::LOAD_V_BUFF_FMTINST_C1:
      case LGGPU::LOAD_V_BUFF_FMTINST_C2:
      case LGGPU::LOAD_V_BUFF_FMTINST_C3:
      case LGGPU::LOAD_V_BUFF_FMTINST_C4:
      case LGGPU::LOAD_V_BUFF_I16:
      case LGGPU::LOAD_V_BUFF_I8:
      case LGGPU::LOAD_V_BUFF_U16:
      case LGGPU::LOAD_V_BUFF_U8:
      case LGGPU::LOAD_V_FLAT_B128:
      case LGGPU::LOAD_V_FLAT_B32:
      case LGGPU::LOAD_V_FLAT_B64:
      case LGGPU::LOAD_V_FLAT_B96:
      case LGGPU::LOAD_V_FLAT_I16:
      case LGGPU::LOAD_V_FLAT_I8:
      case LGGPU::LOAD_V_FLAT_U16:
      case LGGPU::LOAD_V_FLAT_U8:
        Mask |= 2; // vm
        break;
      case LGGPU::LOAD_SM_B32:
      case LGGPU::LOAD_SM_B64:
      case LGGPU::LOAD_SM_I16:
      case LGGPU::LOAD_SM_I8:
      case LGGPU::LOAD_SM_INTERP:
      case LGGPU::LOAD_SM_MATRIX_X1:
      case LGGPU::LOAD_SM_MATRIX_X2:
      case LGGPU::LOAD_SM_MATRIX_X4:
      case LGGPU::LOAD_SM_SWIZZLE_B64:
      case LGGPU::LOAD_SM_U16:
      case LGGPU::LOAD_SM_U8:
        Mask |= 8; // sm
        break;
      case LGGPU::LOAD_S_BUFF_W1:
      case LGGPU::LOAD_S_BUFF_W16:
      case LGGPU::LOAD_S_BUFF_W2:
      case LGGPU::LOAD_S_BUFF_W4:
      case LGGPU::LOAD_S_BUFF_W8:
      case LGGPU::LOAD_S_FLAT_W1:
      case LGGPU::LOAD_S_FLAT_W16:
      case LGGPU::LOAD_S_FLAT_W2:
      case LGGPU::LOAD_S_FLAT_W4:
      case LGGPU::LOAD_S_FLAT_W8:
        Mask |= 1; // k (scalar/kernarg, assumed)
        break;
      default:
        return 15; // unknown reader: wait for all
      }
    }
  if (!SawLoad)
    return 15;
  return Mask ? Mask : 15;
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
  /// `tools/check_fence_order.py` flagged the emitted assembly.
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

  static bool runSplitClassScoreboard(MachineFunction &MF,
                                      const TargetInstrInfo *TII,
                                      const TargetRegisterInfo *TRI) {
    bool Changed = false;
    for (MachineBasicBlock &MBB : MF) {
      SmallVector<Register, 16> PendingVM, PendingSM, PendingOther;
      bool PendingCopySM = false; // copy_sm_from_global (vm -> sm)
      bool PendingCopyVM = false; // copy_sm_to_global   (sm -> vs)
      bool PendingVS = false;     // stores that must drain before a raw barrier
      auto hitMask = [&](const MachineInstr &MI) -> unsigned {
        unsigned Mask = 0;
        if (PendingCopySM &&
            (MI.mayLoad() || MI.mayStore() ||
             MI.getOpcode() == LGGPU::COPY_SM_TO_GLOBAL))
          Mask |= 2 | 8;
        if (PendingCopyVM &&
            (MI.mayLoad() || MI.mayStore() ||
             MI.getOpcode() == LGGPU::COPY_SM_FROM_GLOBAL))
          Mask |= 4 | 8;
        // Check both uses (RAW) and defs (WAW): on LG200 an in-flight
        // load_v_flat_b128 will overwrite its destination registers even after
        // a later scalar/vector instruction writes to them unless a CHECK
        // drains the pending load first.
        for (const MachineOperand &MO : MI.operands()) {
          if (!MO.isReg() || !MO.getReg().isValid())
            continue;
          const Register R = MO.getReg();
          for (Register P : PendingVM)
            if (TRI->regsOverlap(P, R))
              Mask |= 2;
          for (Register P : PendingSM)
            if (TRI->regsOverlap(P, R))
              Mask |= 8;
          for (Register P : PendingOther)
            if (TRI->regsOverlap(P, R))
              Mask |= 15;
        }
        // V_MMA_323216_* names only the base register of each 4-register A/B
        // fragment, so force a full fence when any VM/SM/other load is pending
        // and its result could feed the MMA operands.
        if (isMMACompletionPoint(MI) &&
            (!PendingVM.empty() || !PendingSM.empty() ||
             !PendingOther.empty() || PendingCopySM || PendingCopyVM))
          Mask = 15;
        return Mask;
      };
      auto emitWait = [&](MachineBasicBlock::iterator Pos, unsigned Mask,
                          const DebugLoc &DL) {
        if (!Mask)
          return;
        BuildMI(MBB, Pos, DL, TII->get(LGGPU::CHECK)).addImm(Mask & 0xf);
        Changed = true;
        if (Mask == 15) {
          PendingVM.clear();
          PendingSM.clear();
          PendingOther.clear();
          PendingCopySM = false;
          PendingCopyVM = false;
          PendingVS = false;
        } else {
          if (Mask & 2)
            PendingVM.clear();
          if (Mask & 8)
            PendingSM.clear();
          if (Mask & 4)
            PendingVS = false;
          if ((Mask & (2 | 8)) == (2 | 8))
            PendingCopySM = false;
          if ((Mask & (4 | 8)) == (4 | 8))
            PendingCopyVM = false;
        }
      };

      for (auto It = MBB.begin(); It != MBB.end(); ++It) {
        MachineInstr &MI = *It;
        if (MI.isDebugInstr() ||
            (MI.isPseudo() && !isMMA323216WinOpcode(MI.getOpcode())))
          continue;
        if (MI.getOpcode() == LGGPU::CHECK) {
          const unsigned M = checkMask(MI);
          if (M & 2)
            PendingVM.clear();
          if (M & 8)
            PendingSM.clear();
          if (M & 4)
            PendingVS = false;
          if ((M & (2 | 8)) == (2 | 8))
            PendingCopySM = false;
          if ((M & (4 | 8)) == (4 | 8))
            PendingCopyVM = false;
          if (M == 15)
            PendingOther.clear();
          continue;
        }
        if (MI.getOpcode() == LGGPU::BARRIER || MI.isBarrier() || MI.isCall() ||
            MI.isTerminator()) {
          unsigned Mask = 0;
          if (!PendingVM.empty())
            Mask |= 2;
          if (!PendingSM.empty())
            Mask |= 8;
          if (PendingCopySM)
            Mask |= 2 | 8;
          if (PendingCopyVM)
            Mask |= 4 | 8;
          if (MI.getOpcode() == LGGPU::BARRIER && PendingVS)
            Mask |= 4 | 8;
          if (!PendingOther.empty())
            Mask = 15;
          emitWait(It, Mask, MI.getDebugLoc());
          continue;
        }
        unsigned Hit = hitMask(MI);
        if (Hit)
          emitWait(It, Hit, MI.getDebugLoc());
        // Track async SM <-> global copies (they have no register def).
        if (MI.getOpcode() == LGGPU::COPY_SM_FROM_GLOBAL) {
          PendingCopySM = true;
          continue;
        }
        if (MI.getOpcode() == LGGPU::COPY_SM_TO_GLOBAL) {
          PendingCopyVM = true;
          continue;
        }
        if (MI.mayStore())
          PendingVS = true;
        // Record new pending reads.
        // MMA323216_*_ACC_WIN* pseudos are fenced against pending loads above
        // before each MMA group, without inserting redundant waits between
        // back-to-back window MMAs inside the same group.
        if (needsCompletionCheck(MI) && !isMMA323216WinOpcode(MI.getOpcode())) {
          const unsigned Cls =
              isMMACompletionPoint(MI) ? 15 : loadClassMask(MI.getOpcode());
          auto &Bucket = (Cls == 2)   ? PendingVM
                         : (Cls == 8) ? PendingSM
                                      : PendingOther;
          for (const MachineOperand &MO : MI.defs())
            if (MO.isReg() && MO.getReg().isValid())
              Bucket.push_back(MO.getReg());
        }
      }
      unsigned TailMask = 0;
      if (!PendingVM.empty())
        TailMask |= 2;
      if (!PendingSM.empty())
        TailMask |= 8;
      if (PendingCopySM)
        TailMask |= 2 | 8;
      if (PendingCopyVM)
        TailMask |= 4 | 8;
      if (!PendingOther.empty())
        TailMask = 15;
      if (TailMask) {
        auto Pos = MBB.getFirstTerminator();
        emitWait(Pos, TailMask,
                 Pos != MBB.end() ? Pos->getDebugLoc() : DebugLoc());
      }
    }
    return Changed;
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    LLVM_DEBUG({
      dbgs() << "fence-pass: " << MF.getName() << " blocks=" << MF.size()
             << "\n";
      for (MachineBasicBlock &B : MF)
        for (MachineInstr &I : B)
          if (I.getOpcode() == LGGPU::CHECK)
            dbgs() << "  check in " << B.getNumber() << " prev="
                   << (I.getParent()->begin() == I
                           ? -1
                           : (int)std::prev(I.getIterator())->getOpcode())
                   << " store="
                   << (I.getParent()->begin() != I &&
                       std::prev(I.getIterator())->mayStore())
                   << "\n";
    });
    const TargetInstrInfo *TII =
        MF.getSubtarget<LGGPUSubtarget>().getInstrInfo();
    const TargetRegisterInfo *TRI = MF.getSubtarget().getRegisterInfo();
    const unsigned FunctionMask = classifyFunctionMask(MF);
    if (FlatFenceSplitClass)
      return runSplitClassScoreboard(MF, TII, TRI);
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
            if (readsRunResult(*Scan, Run, TRI) ||
                overwritesRunResult(*Scan, Run, TRI) ||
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
        MachineBasicBlock::iterator InsertAt =
            std::next(MachineBasicBlock::iterator(Last));
        if (FlatFenceLate) {
          for (auto Scan = InsertAt; Scan != MBB.end(); ++Scan) {
            if (readsRunResult(*Scan, Run, TRI) ||
                overwritesRunResult(*Scan, Run, TRI) ||
                isLateFenceBoundary(*Scan)) {
              InsertAt = Scan;
              break;
            }
          }
        }
        const unsigned FenceMask =
            FlatFenceSiteMask
                ? runClassMask(Run)
                : (FlatFenceAutoMask
                       ? FunctionMask
                       : (FlatFenceMask & 0xf ? FlatFenceMask & 0xf : 15));
        BuildMI(MBB, InsertAt, Last->getDebugLoc(), TII->get(LGGPU::CHECK))
            .addImm(FenceMask);
        Changed = true;
        It = MachineBasicBlock::iterator(Last);
        ++It;
      }
    }
    if (BarrierFence) {
      // The rendezvous waits for the waves, not for their writes: drain first,
      // so a wave that reads a cell another wave stored after the barrier sees
      // it.
      for (MachineBasicBlock &MBB : MF) {
        for (auto It = MBB.begin(); It != MBB.end(); ++It) {
          if (It->getOpcode() != LGGPU::BARRIER)
            continue;
          BuildMI(MBB, It, It->getDebugLoc(), TII->get(LGGPU::CHECK))
              .addImm(FunctionMask);
          Changed = true;
          ++It;
        }
      }
    }
    if (DropBufferStoreFence) {
      SmallVector<MachineInstr *, 8> Drop;
      for (MachineBasicBlock &MBB : MF)
        for (MachineInstr &MI : MBB)
          if (MI.getOpcode() == LGGPU::CHECK && MI.getParent()->begin() != MI &&
              isPureStore(*std::prev(MI.getIterator()))) {
            const MachineInstr &Store = *std::prev(MI.getIterator());
            LLVM_DEBUG(dbgs() << "store-check: buffers="
                              << storesOnlyKernelBuffers(Store)
                              << " readsAfter=" << blockReadsAfter(Store) << " "
                              << Store);
            if (storesOnlyKernelBuffers(Store) && !blockReadsAfter(Store))
              Drop.push_back(&MI);
          }
      for (MachineInstr *MI : Drop) {
        MI->getParent()->erase(MI);
        Changed = true;
      }
    }
    if (LateStoreFence) {
      // Second pass: a CHECK that directly follows a store only orders that
      // store, so move it to the first instruction that can observe memory
      // (or the block end) and merge it into the CHECK that is already there.
      // One snapshot per block and at most one action per check: a moved check
      // must never be picked up again, or a block that ends in a store would
      // livelock the compiler (measured: llc never returned on the copy kernel
      // and CTS vstore_local timed out waiting for it).
      for (MachineBasicBlock &MBB : MF) {
        SmallVector<MachineInstr *, 8> Checks;
        for (MachineInstr &MI : MBB)
          if (MI.getOpcode() == LGGPU::CHECK)
            Checks.push_back(&MI);
        for (MachineInstr *Check : Checks) {
          if (Check->getParent() != &MBB)
            continue;
          auto It = Check->getIterator();
          if (It == MBB.begin())
            continue;
          auto Prev = std::prev(It);
          if (!isPureStore(*Prev))
            continue;
          {
            // Where does this drain have to happen?  The first observer is a
            // load (it may read what the store wrote), a barrier, a call, a
            // check that is already there, or the terminator.
            auto Drain = MBB.end();
            for (auto Scan = std::next(It); Scan != MBB.end(); ++Scan) {
              if (Scan->isTerminator() || Scan->mayLoad() ||
                  Scan->isBarrier() || Scan->isCall() ||
                  Scan->getOpcode() == LGGPU::CHECK) {
                Drain = Scan;
                break;
              }
            }
            if (Drain == MBB.end() || std::next(It) == Drain)
              continue;
            const unsigned Mask = checkMask(*It);
            if (Drain->getOpcode() == LGGPU::CHECK) {
              // Merge into the check that is already at the drain point.
              MachineInstr *Merged = &*Drain;
              Merged->getOperand(0).setImm(checkMask(*Merged) | Mask);
              MBB.erase(It);
              Changed = true;
            } else {
              // Move to just before the observer; no memory instruction can
              // have come between the store and here.
              MBB.splice(Drain, &MBB, It);
              Changed = true;
            }
          }
        }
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
