//===-- LGGPUInstrInfo.cpp - LGGPU Instruction Information ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "LGGPUInstrInfo.h"
#include "LGGPU.h"
#include "LGGPUSubtarget.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/Support/CommandLine.h"

#define GET_INSTRINFO_ENUM
#include "LGGPUGenInstrInfo.inc"

#define GET_REGINFO_ENUM
#include "LGGPUGenRegisterInfo.inc"

#define GET_INSTRINFO_CTOR_DTOR
#include "LGGPUGenInstrInfo.inc"

using namespace llvm;

LGGPUInstrInfo::LGGPUInstrInfo(const LGGPUSubtarget &STI)
    : LGGPUGenInstrInfo(STI, RegisterInfo), RegisterInfo() {}

// Leaf copies are ordinary moves. P0 is the function's initial active-lane
// gate, not a promise that all lanes are enabled. Vector copies preserve that
// gate and use zero modifiers. Scalar/predicate destinations use s_mov_b32;
// its 8-bit source field carries a scalar register, or p0..p3 at 0x7c..0x7f.
//
// Spills go to the raw scratch space, one private slot block per lane:
//
//   address = SPILL_BASE + (lane << SPILL_LANE_SHIFT) + (slot <<
//   SPILL_SLAB_SHIFT)
//                             ^ 16 bytes per lane            ^ 512 bytes per
//                             slot
//
// Sixteen bytes per lane because a four-word tuple (VGPR128, the shape the MMA
// input operands use) is the widest thing that can land here; with the old
// eight-byte stride its upper half aliased the next lane's slot.  A kernel that
// now needs more slots than the object holds is refused at compile time rather
// than silently sharing a slab, and SPILL_MAX_SLOT is derived, not guessed.
//
// The scratch is the only address space this backend can write without a
// buffer binding, and it is per work-group, so the lane term is what makes the
// slots private.  That is sound for the single-wave groups the native ABI
// assigns one lane id per thread; a group wider than one wave would alias
// (lane 0 of every wave would share a slot), so that case is refused instead of
// silently corrupting.
//
// Why this exists at all: the fp32 GEMM needs 192 accumulators to reach the
// next load-per-FMA step, and that request used to abort with "needs register
// spills".  The wall was never the hardware but this missing hook.
static constexpr unsigned SPILL_BASE =
    0x1000; // clear of the staged operand areas
static constexpr unsigned SPILL_LANE_SHIFT =
    4; // 16 bytes per lane inside a slab
static constexpr unsigned SPILL_SLAB_SHIFT =
    9; // 512 bytes per slot index (32 lanes)
// The budget is bounded by the shared object the launcher allocates, not by the
// vendor kernels' footprint.  `lggpu_kcd_launch.c` allocates SCRATCH_BYTES =
// 0x20000 (128 KiB), and a probe that stores a lane word at SMOFF + lane*4 and
// reads it back returns the same value at 0x1000, 0x4000, 0x8000, 0x10000 and
// 0x20000, so the whole object is addressable.
//
// The bound used to be 47 slabs, justified by "widening it makes a 16x8 kstep-6
// kernel compute the wrong answer at 512^3 (bad=8192)".  That justification
// does not generalise: the 112-block int8 GEMM built with
// -pre-RA-sched=list-ilp spills 450 distinct slots (highest address 0x1d1f8,
// inside the object) and is exact on hardware, 0 of 1048576.  So the bound is
// derived from the object, and the layout is checked statically instead of
// being limited to the range one kernel happened to validate.
//
// The 512^3 failure is still unexplained and stays an open defect; it is not
// evidence for a 47-slot limit, and a kernel that refuses to compile is not
// safer than one that runs and is measured.
static constexpr unsigned SCRATCH_BYTES = 0x20000;
// The object is per *resident work-group set*, not per work-group.  Measured on
// hardware: one gemm32 image built with the lazy argument shape, which spills
// 152 slabs, is exact at m=8, 16 and 32 and wrong=49140 of 65536 at m=64. m=32
// is one work-group of 32 lanes and m=64 is two, so the difference between them
// is the second resident group: 2 x 83 KiB of spill area does not fit in the
// 128 KiB object while 1 x 83 KiB does, and the same 2-group shape with a
// 20-slab image (2 x 10 KiB) is exact. Declaring a larger spec.lds does not
// change the outcome (512 through 98304 all give wrong=49140), so the
// declaration is not what divides the object between groups.
//
// So the budget below is the object divided by the groups that may be resident
// at once.  Four is the conservative choice: footprints up to 32 KiB stay
// correct with four groups, and a kernel that wants more is refused instead of
// silently sharing slabs with its neighbours. The shipping kernels spill
// nothing, so nothing about them moves.
static constexpr unsigned SPILL_GROUP_BUDGET = SCRATCH_BYTES / 4;
static constexpr unsigned SPILL_MAX_SLOT =
    (SPILL_GROUP_BUDGET - SPILL_BASE - 32 * (1u << SPILL_LANE_SHIFT)) /
    (1u << SPILL_SLAB_SHIFT);
static_assert(
    SPILL_BASE + (SPILL_MAX_SLOT << SPILL_SLAB_SHIFT) +
            32 * (1u << SPILL_LANE_SHIFT) <=
        SCRATCH_BYTES,
    "the spill layout must stay inside the object the launcher allocates");

// Multi-wave spilling is opt-in, and the reason is the *key*, not the
// arithmetic. The wave-aware layout below needs an id that tells the waves of
// one group apart, and this machine has no such id: v0 and v_threadid_u32 both
// return the wave lane 0..31, measured on hardware at both a single-wave group
// width and 256 threads. Eight waves do run concurrently -- eight waves each
// taking a block was 4.3x faster, though only 1/8 correct -- so a layout that
// masks v0 puts all eight of them on the same slab: wrong, not just
// unreachable.  Until something supplies a per-wave key (the vendor's own
// kernels claim blocks from a kernel-argument table) the honest state of this
// flag is "the layout is arithmetically right and its key does not exist".
// Opt-in keeps every kernel that spills today byte-identical and leaves the
// refusal in place, now naming the flag that lifts it.
static cl::opt<bool> MultiWaveSpill(
    "lggpu-multiwave-spill", cl::init(false), cl::Hidden,
    cl::desc(
        "Lay out spill slots across the waves of a group of up to 256 lanes "
        "(no per-wave key exists: v0 is the wave lane, so waves still alias)"));

bool llvm::LGGPUUseMultiWaveSpill() { return MultiWaveSpill; }

/// How many work-groups the launcher keeps resident at once.  The 128 KiB
/// scratch object is shared between them, so this divides every group's spill
/// area; four is the measured-conservative default (footprints up to 32 KiB
/// stay correct with four groups).  It is a flag because the division is the
/// only reason a wide group cannot spill at all: eight waves already take eight
/// times the slab stride, and at 256 lanes the four-way split leaves six slots.
/// A caller that knows it runs one group at a time can say so and get the whole
/// object back instead of being refused.
static cl::opt<unsigned> SpillGroups(
    "lggpu-spill-groups", cl::init(4), cl::Hidden,
    cl::desc("Work-groups resident at once; divides the spill scratch budget"));

/// Group width in lanes as the code generator knows it: the declaration, else
/// one wave.  Rounded up to whole waves, because the layout is per wave.
static unsigned spillGroupLanes(const MachineFunction &MF) {
  const unsigned Lanes = declaredGroupLanes(MF.getFunction());
  if (Lanes <= 32)
    return 32;
  return (Lanes + 31) / 32 * 32;
}

// EXPERIMENT: derived bound

// `isPairClass` used to sit here: a predicate that checked whether a register
// class was the 64-bit pair class, with a comment explaining that the scratch
// has a b64 row for it.  Nothing called it -- the pair/quad choice is made by
// spill width below, which is what the comment was really describing -- so it
// was dead code kept alive by nothing but the compiler's silence, and it
// produced this translation unit's only -Wunused-function warning.

/// Refuse spilling in a group wider than one wave: the lane id is
/// wave-relative, so per-lane slots would alias across the waves of one group.
///
/// The width comes from the declaration (`lggpu-multi-wave-group` or the
/// reqd_work_group_size metadata the front end emits), because this is the only
/// form in which the group width exists at compile time.  The check used to
/// read only the attribute, and nothing in the tree ever *produced* that
/// attribute: it was a gate waiting for a writer that did not exist, so a group
/// of 64 lanes spilled into 32-lane slabs and the second wave overwrote the
/// first wave's slots silently.
///
/// A group whose width the IR does not state is not refused here: the native
/// OpenCL ABIs derive it from the dispatch record at run time, so refusing
/// would reject every kernel that does not carry the attribute.  That remaining
/// assumption is the launcher's -- one wave per group -- and it is what the
/// shipping kernels use.
static void checkSpillScope(const MachineFunction &MF) {
  const Function &F = MF.getFunction();
  const unsigned Lanes = declaredGroupLanes(F);
  const bool Multi = F.hasFnAttribute("lggpu-multi-wave-group") || Lanes > 32;
  if (!Multi)
    return;
  if (!MultiWaveSpill)
    report_fatal_error("register spilling is modelled for one wave (32 lanes) "
                       "per group only; a multi-wave group would alias the "
                       "spill slots (-lggpu-multiwave-spill lays them out per "
                       "wave)",
                       false);
  if (Lanes == 0)
    report_fatal_error("a multi-wave group must state its width "
                       "(reqd_work_group_size) before spilling can lay out "
                       "per-wave slots",
                       false);
  if (Lanes > 256)
    report_fatal_error("a group of " + Twine(Lanes) +
                           " lanes exceeds the 256 the spill layout models",
                       false);
}

/// Refuse a class this layout cannot describe instead of writing one word of it
/// and calling the value saved.  A four-word tuple that reaches the store path
/// is handled as two pairs; anything wider than sixteen bytes has no slot.
static void checkSpillWidth(const TargetRegisterInfo &TRI,
                            const TargetRegisterClass *RC) {
  const unsigned Bytes = TRI.getSpillSize(*RC);
  if (getenv("LGGPU_SPILL_TRACE"))
    errs() << "spill width " << Bytes << " class " << TRI.getRegClassName(RC)
           << "\n";
  if (Bytes != 4 && Bytes != 8 && Bytes != 16)
    report_fatal_error("spilling a " + Twine(Bytes) +
                           "-byte register class is not modelled "
                           "(only 4, 8 and 16 are)",
                       false);
}

/// Debug location for spill code.  The inline spiller also asks for a spill at
/// a block boundary, where \p MI is the end iterator; dereferencing that trips
/// the ilist sentinel assertion, so fall back to the last instruction, or to
/// nothing for an empty block.
static DebugLoc spillLoc(const MachineBasicBlock &MBB,
                         MachineBasicBlock::iterator MI) {
  if (MI != MBB.end())
    return MI->getDebugLoc();
  if (!MBB.empty())
    return MBB.back().getDebugLoc();
  return DebugLoc();
}

/// Materialise the spill-slot address for \p FrameIndex into a fresh VGPR.
/// \p ByteOffset selects a word inside a multi-word slot; it is folded into the
/// immediate add so one address register serves a four-word tuple as well.
static Register spillAddress(MachineBasicBlock &MBB,
                             MachineBasicBlock::iterator MI, int FrameIndex,
                             unsigned ByteOffset, const LGGPUInstrInfo &TII) {
  MachineFunction *MF = MBB.getParent();
  MachineRegisterInfo &MRI = MF->getRegInfo();
  const DebugLoc DL = spillLoc(MBB, MI);
  const TargetInstrInfo &TII2 = *MF->getSubtarget().getInstrInfo();
  (void)TII;
  // One slab per slot per *wave*: a group of W waves needs W times the space,
  // so the slab stride grows with W and the per-group budget buys fewer slabs.
  // For the single-wave case the two values below are exactly what they were
  // (mask 31, stride 512), which is why the emitted code for today's kernels
  // does not move.
  const unsigned Lanes = spillGroupLanes(*MF);
  const unsigned Waves = Lanes / 32;
  unsigned SlabShift = SPILL_SLAB_SHIFT;
  for (unsigned W = Waves; W > 1; W >>= 1)
    ++SlabShift;
  const unsigned Groups =
      SpillGroups < 1 ? 1 : (SpillGroups > 4 ? 4 : SpillGroups);
  const unsigned Budget = SCRATCH_BYTES / Groups;
  const unsigned MaxSlot =
      (Budget - SPILL_BASE - Lanes * (1u << SPILL_LANE_SHIFT)) /
      (1u << SlabShift);
  // The area models MaxSlot slabs from SPILL_BASE; a kernel that needs more
  // stops at compile time with this message instead of sharing a slab.
  if (static_cast<unsigned>(FrameIndex) > MaxSlot)
    report_fatal_error(
        "register spill slot " + Twine(FrameIndex) +
            " exceeds the modelled scratch area for a group of " +
            Twine(Lanes) + " lanes (" + Twine(MaxSlot) + " slots)",
        false);
  // The shift amount is a register operand on this ISA, not an immediate.
  //
  // These are ordinary virtual registers again: while spilling, the danger was
  // never the chain's own addresses but the *spilled value's* liveness, which
  // the single spill pseudo now states properly.  Reserving physical scratch
  // for the chain worked, but it also pushed any spilling kernel past the ~200
  // VGPR occupancy cliff and renumbered ABI 5, so it is gone.
  Register Shift = MRI.createVirtualRegister(&LGGPU::VGPRRegClass);
  BuildMI(MBB, MI, DL, TII2.get(LGGPU::V_MOV_IMM_B32), Shift)
      .addReg(LGGPU::P0)
      .addImm(SPILL_LANE_SHIFT);
  Register Lane = MRI.createVirtualRegister(&LGGPU::VGPRRegClass);
  if (Waves > 1) {
    // v_threadid_u32 restarts in every wave (measured: a 256-thread group's
    // eight waves all read 0..31), and v0 does not help: it is the same wave
    // lane.  The wave-aware stride below is therefore right only if someone
    // else supplies a per-wave key -- which is why this stays behind
    // -lggpu-multiwave-spill and off. Declare v0 live-in on every block, as the
    // intrinsic path does (LGGPUISelDAGIntrinsic.cpp), and once per block:
    // MachineBasicBlock::addLiveIn appends to LiveIns without deduplicating,
    // and this hook runs once per spilled value, so the unguarded form left
    // nineteen copies of $v0 in one block.
    for (MachineBasicBlock &M : *MBB.getParent())
      if (!M.isLiveIn(LGGPU::V0))
        M.addLiveIn(LGGPU::V0);
    BuildMI(MBB, MI, DL, TII2.get(TargetOpcode::COPY), Lane).addReg(LGGPU::V0);
  } else
    BuildMI(MBB, MI, DL, TII2.get(LGGPU::V_THREADID_U32), Lane)
        .addReg(LGGPU::P0);
  // v_threadid_u32 is not the lane index alone: an unmasked value made the slot
  // address run past the 128 KiB scratch object and faulted the GPU on the
  // first hardware run. Mask to the lanes of the group before scaling -- 31 for
  // one wave, and Lanes-1 when the layout spans waves, which is the line that
  // makes the second wave write its own slots only if the id this masks is
  // group-wide.
  Register Mask = MRI.createVirtualRegister(&LGGPU::VGPRRegClass);
  BuildMI(MBB, MI, DL, TII2.get(LGGPU::V_MOV_IMM_B32), Mask)
      .addReg(LGGPU::P0)
      .addImm(static_cast<int64_t>(Lanes) - 1);
  Register LaneIdx = MRI.createVirtualRegister(&LGGPU::VGPRRegClass);
  BuildMI(MBB, MI, DL, TII2.get(LGGPU::V_AND_B32), LaneIdx)
      .addReg(LGGPU::P0)
      .addReg(Lane)
      .addReg(Mask)
      .addImm(0)
      .addImm(0);
  Register Scaled = MRI.createVirtualRegister(&LGGPU::VGPRRegClass);
  BuildMI(MBB, MI, DL, TII2.get(LGGPU::V_SLL_B32), Scaled)
      .addReg(LGGPU::P0)
      .addReg(LaneIdx)
      .addReg(Shift)
      .addImm(0)
      .addImm(0);
  Register Addr = MRI.createVirtualRegister(&LGGPU::VGPRRegClass);
  BuildMI(MBB, MI, DL, TII2.get(LGGPU::V_ADD_IMM_U32), Addr)
      .addReg(LGGPU::P0)
      .addReg(Scaled)
      .addImm(static_cast<int64_t>(SPILL_BASE) +
              (static_cast<int64_t>(FrameIndex) << SlabShift) +
              static_cast<int64_t>(ByteOffset));
  return Addr;
}

/// Expand a four-word spill pseudo after register allocation.
///
/// The address is a physical register by then and its operand was killed at the
/// pseudo, so the in-place advance below cannot collide with anything.  While
/// spilling the same arithmetic has to stay inside the pseudo instead:
/// registers minted there are allocated after the reloads they sit next to,
/// which is how the address temporaries once landed on top of a reloaded tuple.
bool LGGPUInstrInfo::expandPostRAPseudo(MachineInstr &MI) const {
  const unsigned Opcode = MI.getOpcode();
  if (Opcode != LGGPU::SPILL_SAVE_V128 && Opcode != LGGPU::SPILL_RESTORE_V128)
    return false;
  const bool Save = Opcode == LGGPU::SPILL_SAVE_V128;
  MachineBasicBlock &MBB = *MI.getParent();
  const DebugLoc DL = MI.getDebugLoc();
  MachineBasicBlock::iterator InsertPt = MI.getIterator();
  const Register Data = MI.getOperand(0).getReg();
  const Register Addr = MI.getOperand(1).getReg();
  // One drain orders both reads against the store that filled the slot; it is a
  // no-op for the store direction.
  if (!Save)
    BuildMI(MBB, InsertPt, DL, get(LGGPU::CHECK)).addImm(15);
  for (unsigned I = 0; I != 2; ++I) {
    const Register Half =
        RegisterInfo.getSubReg(Data, I == 0 ? sublo64 : subhi64);
    if (Save) {
      BuildMI(MBB, InsertPt, DL, get(LGGPU::STORE_SM_B64))
          .addReg(LGGPU::P0)
          .addReg(Half)
          .addReg(Addr);
    } else {
      BuildMI(MBB, InsertPt, DL, get(LGGPU::LOAD_SM_B64))
          .addReg(Half, RegState::Define)
          .addReg(LGGPU::P0)
          .addReg(Addr);
    }
    if (I == 0)
      BuildMI(MBB, InsertPt, DL, get(LGGPU::V_ADD_IMM_U32), Addr)
          .addReg(LGGPU::P0)
          .addReg(Addr)
          .addImm(8);
  }
  MI.eraseFromParent();
  return true;
}

void LGGPUInstrInfo::storeRegToStackSlot(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator MI, Register SrcReg,
    bool isKill, int FrameIndex, const TargetRegisterClass *RC, Register VReg,
    MachineInstr::MIFlag Flags) const {
  checkSpillScope(*MBB.getParent());
  checkSpillWidth(RegisterInfo, RC);
  // Spill PRED (p1..p3) directly into the reserved high SGPR bank (S94..S101):
  // 1 cycle, zero SM usage (so kernels without scratch SM stay correct), and
  // zero completion-check barriers.
  if (LGGPU::PREDRegClass.hasSubClassEq(RC) && FrameIndex >= 0 &&
      FrameIndex < 8) {
    static constexpr unsigned kPredSpillSGPRs[8] = {
        LGGPU::S94, LGGPU::S95, LGGPU::S96, LGGPU::S97,
        LGGPU::S98, LGGPU::S99, LGGPU::S100, LGGPU::S101};
    BuildMI(MBB, MI, spillLoc(MBB, MI), get(LGGPU::S_MOV_B32),
            kPredSpillSGPRs[FrameIndex])
        .addReg(SrcReg, getKillRegState(isKill));
    return;
  }
  // A four-word tuple is defined as two pairs (see copyPhysReg), so its store
  // is two b32-pair writes eight bytes apart.  Storing only SrcReg, as this
  // once did, saved the low word and left the other three registers live across
  // the spill: the MMA input quads came back half old data, which is what made
  // the runtime-base GEMM accumulate blended rows.  The pair is emitted as one
  // pseudo that names the whole tuple, because the spiller records only the
  // last instruction it inserts -- two sub-register definitions of the same
  // virtual register left the first half out of LiveIntervals.
  if (LGGPU::VGPR128RegClass.hasSubClassEq(RC) ||
      LGGPU::MMA323InputRegClass.hasSubClassEq(RC)) {
    Register Addr = spillAddress(MBB, MI, FrameIndex, 0, *this);
    BuildMI(MBB, MI, spillLoc(MBB, MI), get(LGGPU::SPILL_SAVE_V128))
        .addReg(SrcReg, getKillRegState(isKill))
        .addReg(Addr, RegState::Kill);
    return;
  }
  // The scratch rows take the value first and the address second (the order the
  // selector uses for store.sm), and carry the memory chain explicitly.  The
  // width decides the instruction, not the class identity: a subclass of the
  // pair class used to fall through to the 32-bit row and lose its high word.
  const unsigned Opcode = RegisterInfo.getSpillSize(*RC) == 8
                              ? LGGPU::STORE_SM_B64
                              : LGGPU::STORE_SM_B32;
  Register Addr = spillAddress(MBB, MI, FrameIndex, 0, *this);
  // STORE_SM_B32 only accepts a VGPR source; bounce PRED/SGPR spills through a
  // temporary VGPR (V_MOV_B32 reads AnyRegOp). Keep SrcReg implicitly used on
  // STORE_SM_B32 so InlineSpiller's live-segment end on the last emitted store
  // matches the instruction that actually reads it.
  Register StoreSrc = SrcReg;
  bool KillSrc = isKill;
  bool BouncedScalar = false;
  if (Opcode == LGGPU::STORE_SM_B32 &&
      (LGGPU::PREDRegClass.hasSubClassEq(RC) ||
       LGGPU::SGPRRegClass.hasSubClassEq(RC))) {
    MachineRegisterInfo &MRI = MBB.getParent()->getRegInfo();
    StoreSrc = MRI.createVirtualRegister(&LGGPU::VGPRRegClass);
    BuildMI(MBB, MI, spillLoc(MBB, MI), get(LGGPU::V_MOV_B32), StoreSrc)
        .addReg(LGGPU::P0)
        .addReg(SrcReg)
        .addImm(0)
        .addImm(0);
    KillSrc = true;
    BouncedScalar = true;
  }
  MachineInstrBuilder MIB =
      BuildMI(MBB, MI, spillLoc(MBB, MI), get(Opcode))
          .addReg(LGGPU::P0)
          .addReg(StoreSrc, getKillRegState(KillSrc))
          .addReg(Addr);
  if (BouncedScalar)
    MIB.addReg(SrcReg, RegState::Implicit | getKillRegState(isKill));
}

void LGGPUInstrInfo::loadRegFromStackSlot(MachineBasicBlock &MBB,
                                          MachineBasicBlock::iterator MI,
                                          Register DestReg, int FrameIndex,
                                          const TargetRegisterClass *RC,
                                          Register VReg, unsigned SubReg,
                                          MachineInstr::MIFlag Flags) const {
  checkSpillScope(*MBB.getParent());
  checkSpillWidth(RegisterInfo, RC);
  if (LGGPU::PREDRegClass.hasSubClassEq(RC) && FrameIndex >= 0 &&
      FrameIndex < 8) {
    static constexpr unsigned kPredSpillSGPRs[8] = {
        LGGPU::S94, LGGPU::S95, LGGPU::S96, LGGPU::S97,
        LGGPU::S98, LGGPU::S99, LGGPU::S100, LGGPU::S101};
    BuildMI(MBB, MI, spillLoc(MBB, MI), get(LGGPU::S_MOV_B32), DestReg)
        .addReg(kPredSpillSGPRs[FrameIndex]);
    return;
  }
  // Spill code is inserted *during* register allocation, which is after the
  // pass that puts a completion CHECK in front of every flat-load consumer, so
  // nothing else orders this reload against the store that wrote the slot.
  // Without the wait the accumulator came back as zero and the whole kernel
  // computed zeros: the 12x8 kernel that had stores in place returned all zeros
  // while the same kernel with an early return, which allocates no spills, was
  // correct.  Mask 15 drains every class, the same conservative choice the
  // function prologue uses.
  if (LGGPU::VGPR128RegClass.hasSubClassEq(RC) ||
      LGGPU::MMA323InputRegClass.hasSubClassEq(RC)) {
    // One pseudo defining the whole tuple: the expansion after allocation emits
    // the completion drain and both scratch reads, and because the definition
    // is a single instruction the spiller records every one of the four
    // registers. The drain is emitted once for the pair -- the second read is
    // after the first in program order -- and it matters: without it the
    // accumulator came back as zero and the whole kernel computed zeros.
    Register Addr = spillAddress(MBB, MI, FrameIndex, 0, *this);
    BuildMI(MBB, MI, spillLoc(MBB, MI), get(LGGPU::SPILL_RESTORE_V128), DestReg)
        .addReg(Addr, RegState::Kill);
    return;
  }
  Register Addr = spillAddress(MBB, MI, FrameIndex, 0, *this);
  BuildMI(MBB, MI, spillLoc(MBB, MI), get(LGGPU::CHECK)).addImm(15);
  const unsigned Opcode = RegisterInfo.getSpillSize(*RC) == 8
                              ? LGGPU::LOAD_SM_B64
                              : LGGPU::LOAD_SM_B32;
  // LOAD_SM_B32 only defines a VGPR; bounce PRED/SGPR reloads through a
  // temporary VGPR, wait for the SM read to finish, then move back via
  // S_MOV_B32 (SGPRPredOp <- AnyRegOp).
  if (Opcode == LGGPU::LOAD_SM_B32 &&
      (LGGPU::PREDRegClass.hasSubClassEq(RC) ||
       LGGPU::SGPRRegClass.hasSubClassEq(RC))) {
    MachineRegisterInfo &MRI = MBB.getParent()->getRegInfo();
    Register Tmp = MRI.createVirtualRegister(&LGGPU::VGPRRegClass);
    BuildMI(MBB, MI, spillLoc(MBB, MI), get(Opcode), Tmp)
        .addReg(LGGPU::P0)
        .addReg(Addr);
    BuildMI(MBB, MI, spillLoc(MBB, MI), get(LGGPU::CHECK)).addImm(15);
    BuildMI(MBB, MI, spillLoc(MBB, MI), get(LGGPU::V_FIRSTV2S_B32), DestReg)
        .addReg(LGGPU::P0)
        .addReg(Tmp, RegState::Kill)
        .addImm(0)
        .addImm(0);
    return;
  }
  BuildMI(MBB, MI, spillLoc(MBB, MI), get(Opcode), DestReg)
      .addReg(LGGPU::P0)
      .addReg(Addr);
}

void LGGPUInstrInfo::copyPhysReg(MachineBasicBlock &MBB,
                                 MachineBasicBlock::iterator I,
                                 const DebugLoc &DL, Register DestReg,
                                 Register SrcReg, bool KillSrc,
                                 bool RenamableDest, bool RenamableSrc) const {
  if (DestReg == SrcReg)
    return;
  const MachineRegisterInfo &MRI = MBB.getParent()->getRegInfo();
  const TargetRegisterClass *RC =
      DestReg.isVirtual() ? MRI.getRegClass(DestReg)
                          : RegisterInfo.getMinimalPhysRegClass(DestReg);

  // A tuple COPY means copying every child, in low-to-high order. Select
  // the children once, then reuse the same recursive expansion for scalar
  // and vector tuples. The leaf below chooses the correct move instruction.
  //
  // Four-word tuples are defined as two pairs in TableGen. Keep that shape:
  // their high-word indices are composed indices, not the flat sub2/sub3
  // indices used by the three-word and wide scalar classes.
  const unsigned Words[] = {sub0,  sub1,  sub2,  sub3, sub4,  sub5,
                            sub6,  sub7,  sub8,  sub9, sub10, sub11,
                            sub12, sub13, sub14, sub15};
  const unsigned Pairs[] = {sublo64, subhi64};
  ArrayRef<unsigned> Parts;
  if (LGGPU::SGPR512RegClass.hasSubClassEq(RC))
    Parts = Words;
  else if (LGGPU::SGPR256RegClass.hasSubClassEq(RC))
    Parts = ArrayRef<unsigned>(Words).take_front(8);
  else if (LGGPU::SGPR128RegClass.hasSubClassEq(RC) ||
           LGGPU::VGPR128RegClass.hasSubClassEq(RC))
    Parts = Pairs;
  else if (LGGPU::VGPR96RegClass.hasSubClassEq(RC))
    Parts = ArrayRef<unsigned>(Words).take_front(3);
  else if (LGGPU::SGPR64RegClass.hasSubClassEq(RC) ||
           LGGPU::VGPR64RegClass.hasSubClassEq(RC))
    Parts = ArrayRef<unsigned>(Words).take_front(2);

  if (!Parts.empty()) {
    const bool Reverse = RegisterInfo.regsOverlap(DestReg, SrcReg) &&
                         RegisterInfo.getSubReg(DestReg, Parts.front()) >
                             RegisterInfo.getSubReg(SrcReg, Parts.front());
    for (size_t Idx = 0, E = Parts.size(); Idx != E; ++Idx) {
      unsigned Sub = Parts[Reverse ? (E - 1 - Idx) : Idx];
      Register DestPart = RegisterInfo.getSubReg(DestReg, Sub);
      Register SrcPart = RegisterInfo.getSubReg(SrcReg, Sub);
      assert(DestPart && SrcPart && "tuple COPY requires every child");
      copyPhysReg(MBB, I, DL, DestPart, SrcPart, KillSrc, RenamableDest,
                  RenamableSrc);
    }
    return;
  }
  if (LGGPU::VGPRRegClass.hasSubClassEq(RC) ||
      LGGPU::VGPRPairBaseRegClass.hasSubClassEq(RC)) {
    BuildMI(MBB, I, DL, get(LGGPU::V_MOV_B32), DestReg)
        .addReg(LGGPU::P0)
        .addReg(SrcReg, getKillRegState(KillSrc))
        .addImm(0)
        .addImm(0);
    return;
  }
  if (LGGPU::SGPRRegClass.hasSubClassEq(RC) ||
      LGGPU::PREDRegClass.hasSubClassEq(RC) ||
      LGGPU::AnyRegRegClass.hasSubClassEq(RC)) {
    if (LGGPU::VGPRRegClass.contains(SrcReg)) {
      BuildMI(MBB, I, DL, get(LGGPU::V_FIRSTV2S_B32), DestReg)
          .addReg(LGGPU::P0)
          .addReg(SrcReg, getKillRegState(KillSrc))
          .addImm(0)
          .addImm(0);
      return;
    }
    BuildMI(MBB, I, DL, get(LGGPU::S_MOV_B32), DestReg)
        .addReg(SrcReg, getKillRegState(KillSrc));
    return;
  }
  llvm_unreachable("unhandled register class in copyPhysReg");
}

bool LGGPUInstrInfo::isReMaterializableImpl(const MachineInstr &MI) const {
  if (MI.getOpcode() == LGGPU::V_MOV_IMM_B32)
    return MI.getNumOperands() >= 3 && MI.getOperand(1).isReg() &&
           MI.getOperand(1).getReg() == LGGPU::P0 && MI.getOperand(2).isImm();
  if (MI.getOpcode() == LGGPU::S_MOV_IMM_B32)
    return MI.getNumOperands() >= 2 && MI.getOperand(1).isImm();
  return LGGPUGenInstrInfo::isReMaterializableImpl(MI);
}

static cl::opt<bool> AvoidOuterLoopHoist(
    "lggpu-avoid-outer-loop-hoist",
    cl::desc("Do not hoist cheap VGPR-defining instructions out of outer loops "
             "when they have no uses inside nested sub-loops"),
    cl::Hidden, cl::init(true));

static cl::opt<unsigned> OuterLoopHoistSubLoopThreshold(
    "lggpu-outer-loop-hoist-subloop-threshold",
    cl::desc("Minimum instruction count of a nested sub-loop before "
             "-lggpu-avoid-outer-loop-hoist suppresses outer-loop hoisting"),
    cl::Hidden, cl::init(640));

static bool hasLargeSubLoop(const MachineLoop *FromLoop, unsigned Threshold) {
  for (const MachineLoop *SubLoop : FromLoop->getSubLoops()) {
    unsigned InstCount = 0;
    for (const MachineBasicBlock *SubMBB : SubLoop->blocks()) {
      for (const MachineInstr &SubMI : *SubMBB) {
        if (SubMI.isDebugInstr() || SubMI.isPosition())
          continue;
        if (++InstCount >= Threshold)
          return true;
      }
    }
  }
  return false;
}

bool LGGPUInstrInfo::shouldHoist(const MachineInstr &MI,
                                 const MachineLoop *FromLoop) const {
  if (!FromLoop)
    return true;
  // Never hoist writes to MMA323216 accumulator window physical registers
  // (v64..v191) out of a loop (e.g. persistent-group loop groups.head):
  // each iteration handles a distinct tile and must re-zero its window.
  for (const MachineOperand &MO : MI.defs()) {
    if (MO.isReg() && MO.getReg().isPhysical() &&
        MO.getReg() >= LGGPU::V64 && MO.getReg() <= LGGPU::V191)
      return false;
  }
  if (!AvoidOuterLoopHoist || FromLoop->isInnermost())
    return true;
  if (MI.mayLoadOrStore() || MI.hasUnmodeledSideEffects() || MI.isCopyLike())
    return true;
  if (!hasLargeSubLoop(FromLoop, OuterLoopHoistSubLoopThreshold))
    return true;
  const MachineBasicBlock *MBB = MI.getParent();
  if (!MBB)
    return true;
  // If MI is already inside a nested sub-loop, let MachineLICM decide normally.
  for (const MachineLoop *SubLoop : FromLoop->getSubLoops())
    if (SubLoop->contains(MBB))
      return true;
  const MachineFunction *MF = MBB->getParent();
  const MachineRegisterInfo &MRI = MF->getRegInfo();
  bool DefinesVGPR = false;
  for (const MachineOperand &MO : MI.defs()) {
    if (!MO.isReg() || !MO.getReg().isVirtual())
      continue;
    const TargetRegisterClass *RC = MRI.getRegClass(MO.getReg());
    if (LGGPU::VGPRRegClass.hasSubClassEq(RC) ||
        LGGPU::VGPR64RegClass.hasSubClassEq(RC) ||
        LGGPU::VGPR128RegClass.hasSubClassEq(RC)) {
      DefinesVGPR = true;
      for (const MachineOperand &UseMO : MRI.use_nodbg_operands(MO.getReg())) {
        const MachineBasicBlock *UseMBB = UseMO.getParent()->getParent();
        if (!UseMBB)
          continue;
        for (const MachineLoop *SubLoop : FromLoop->getSubLoops())
          if (SubLoop->contains(UseMBB))
            return true;
      }
    }
  }
  return !DefinesVGPR;
}

static unsigned flatMemOpBytes(unsigned Opcode) {
  switch (Opcode) {
  case LGGPU::LOAD_V_FLAT_I8:
  case LGGPU::LOAD_V_FLAT_U8:
  case LGGPU::STORE_V_FLAT_B8:
    return 1;
  case LGGPU::LOAD_V_FLAT_I16:
  case LGGPU::LOAD_V_FLAT_U16:
  case LGGPU::STORE_V_FLAT_B16:
    return 2;
  case LGGPU::LOAD_V_FLAT_B32:
  case LGGPU::STORE_V_FLAT_B32:
    return 4;
  case LGGPU::LOAD_V_FLAT_B64:
  case LGGPU::STORE_V_FLAT_B64:
    return 8;
  case LGGPU::LOAD_V_FLAT_B96:
  case LGGPU::STORE_V_FLAT_B96:
    return 12;
  case LGGPU::LOAD_V_FLAT_B128:
  case LGGPU::STORE_V_FLAT_B128:
    return 16;
  default:
    return 0;
  }
}

static unsigned scalarFlatLoadBytes(unsigned Opcode) {
  switch (Opcode) {
  case LGGPU::LOAD_S_FLAT_W1:
    return 4;
  case LGGPU::LOAD_S_FLAT_W2:
    return 8;
  case LGGPU::LOAD_S_FLAT_W4:
    return 16;
  case LGGPU::LOAD_S_FLAT_W8:
    return 32;
  case LGGPU::LOAD_S_FLAT_W16:
    return 64;
  default:
    return 0;
  }
}

bool LGGPUInstrInfo::getMemOperandsWithOffsetWidth(
    const MachineInstr &MI, SmallVectorImpl<const MachineOperand *> &BaseOps,
    int64_t &Offset, bool &OffsetIsScalable, LocationSize &Width,
    const TargetRegisterInfo *TRI) const {
  if (const unsigned SBytes = scalarFlatLoadBytes(MI.getOpcode())) {
    // Operands: (dst, rj8x2 base pair, rk8/zero, uo20 imm).
    if (MI.getNumOperands() < 4 || !MI.getOperand(1).isReg() ||
        !MI.getOperand(3).isImm())
      return false;
    BaseOps.push_back(&MI.getOperand(1));
    Offset = MI.getOperand(3).getImm();
    OffsetIsScalable = false;
    Width = LocationSize::precise(SBytes);
    return true;
  }
  const unsigned Bytes = flatMemOpBytes(MI.getOpcode());
  if (Bytes == 0 || MI.getNumOperands() < 4 || !MI.getOperand(2).isReg())
    return false;
  BaseOps.push_back(&MI.getOperand(2));
  Offset = 0;
  OffsetIsScalable = false;
  Width = LocationSize::precise(Bytes);
  return true;
}

bool LGGPUInstrInfo::shouldClusterMemOps(
    ArrayRef<const MachineOperand *> BaseOps1, int64_t Offset1,
    bool OffsetIsScalable1, ArrayRef<const MachineOperand *> BaseOps2,
    int64_t Offset2, bool OffsetIsScalable2, unsigned ClusterSize,
    unsigned NumBytes) const {
  if (OffsetIsScalable1 || OffsetIsScalable2 || BaseOps1.size() != 1 ||
      BaseOps2.size() != 1 || !BaseOps1[0]->isReg() || !BaseOps2[0]->isReg())
    return false;
  return BaseOps1[0]->getReg() == BaseOps2[0]->getReg() && ClusterSize <= 4 &&
         NumBytes <= 64;
}

unsigned LGGPUInstrInfo::insertBranch(MachineBasicBlock &MBB,
                                      MachineBasicBlock *TBB,
                                      MachineBasicBlock *FBB,
                                      ArrayRef<MachineOperand> Cond,
                                      const DebugLoc &DL,
                                      int *BytesAdded) const {
  assert(TBB && "insertBranch must not be told to insert a fallthrough");
  assert(!FBB && Cond.empty() &&
         "LGGPU insertBranch only supports unconditional branches");
  BuildMI(&MBB, DL, get(LGGPU::B)).addMBB(TBB);
  if (BytesAdded)
    *BytesAdded = 8;
  return 1;
}

unsigned LGGPUInstrInfo::removeBranch(MachineBasicBlock &MBB,
                                      int *BytesRemoved) const {
  unsigned Count = 0;
  auto I = MBB.end();
  while (I != MBB.begin()) {
    --I;
    if (I->isDebugInstr())
      continue;
    if (I->getOpcode() != LGGPU::B)
      break;
    I->eraseFromParent();
    I = MBB.end();
    ++Count;
  }
  if (BytesRemoved)
    *BytesRemoved = static_cast<int>(Count * 8);
  return Count;
}
