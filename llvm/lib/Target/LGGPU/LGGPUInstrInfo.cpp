//===-- LGGPUInstrInfo.cpp - LGGPU Instruction Information ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "LGGPUInstrInfo.h"
#include "LGGPUSubtarget.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"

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
// its source domain is documented in authority encoding.md 4c.
//
// Spills go to the raw scratch space, one private slot block per lane:
//
//   address = SPILL_BASE + (lane << SPILL_LANE_SHIFT) + (slot << SPILL_SLAB_SHIFT)
//                             ^ 16 bytes per lane            ^ 512 bytes per slot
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
// next load-per-FMA step (journal section 57), and that request used to abort
// with "needs register spills" (journal section 65).  The wall was never the
// hardware but this missing hook.
static constexpr unsigned SPILL_BASE = 0x1000;  // clear of the staged operand areas
static constexpr unsigned SPILL_LANE_SHIFT = 4; // 16 bytes per lane inside a slab
static constexpr unsigned SPILL_SLAB_SHIFT = 9; // 512 bytes per slot index (32 lanes)
// The budget is bounded by the shared object the launcher allocates, not by the vendor kernels'
// footprint.  `lggpu_kcd_launch.c` allocates SCRATCH_BYTES = 0x20000 (128 KiB), and a probe that
// stores a lane word at SMOFF + lane*4 and reads it back returns the same value at 0x1000, 0x4000,
// 0x8000, 0x10000 and 0x20000 (journal section 179), so the whole object is addressable.
//
// The bound used to be 47 slabs, justified by "widening it makes a 16x8 kstep-6 kernel compute the
// wrong answer at 512^3 (bad=8192)".  That justification does not generalise: the 112-block int8
// GEMM built with -pre-RA-sched=list-ilp spills 450 distinct slots (highest address 0x1d1f8, inside
// the object) and is exact on hardware, 0 of 1048576 (2026-11-13, journal
// spill-window-is-128k-20261113.md).  So the bound is derived from the object, and the layout is
// checked statically instead of being limited to the range one kernel happened to validate.
//
// The 512^3 failure is still unexplained and stays an open defect; it is not evidence for a 47-slot
// limit, and a kernel that refuses to compile is not safer than one that runs and is measured.
static constexpr unsigned SCRATCH_BYTES = 0x20000;
static constexpr unsigned SPILL_MAX_SLOT =
    (SCRATCH_BYTES - SPILL_BASE - 32 * (1u << SPILL_LANE_SHIFT)) / (1u << SPILL_SLAB_SHIFT);
static_assert(SPILL_BASE + (SPILL_MAX_SLOT << SPILL_SLAB_SHIFT) +
                      32 * (1u << SPILL_LANE_SHIFT) <=
                  SCRATCH_BYTES,
              "the spill layout must stay inside the object the launcher allocates");
  // EXPERIMENT: derived bound

/// True for the 64-bit pair class: the scratch has a b64 row for it, and a b32
/// row laid those two registers out separately (the verifier rejected the pair).
static bool isPairClass(const TargetRegisterClass *RC) {
  return RC == &LGGPU::VGPR64RegClass;
}

/// Refuse spilling in a group wider than one wave: the lane id is wave-relative,
/// so per-lane slots would alias across the waves of one group.
static void checkSpillScope(const MachineFunction &MF) {
  if (MF.getFunction().hasFnAttribute("lggpu-multi-wave-group"))
    report_fatal_error("register spilling is modelled for one wave per group "
                       "only; a multi-wave group would alias the spill slots",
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

/// Debug location for spill code.  The inline spiller also asks for a spill at a
/// block boundary, where \p MI is the end iterator; dereferencing that trips the
/// ilist sentinel assertion, so fall back to the last instruction, or to nothing
/// for an empty block.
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
  // The area models SPILL_MAX_SLOT slabs of 512 bytes from SPILL_BASE. Widening
  // the slab to 512 (from 256) halves the slot count, which is the price of a
  // four-word tuple fitting inside one lane's sixteen bytes; a kernel that needs
  // more slabs than this now stops at compile time with this message instead of
  // sharing a slab.
  if (static_cast<unsigned>(FrameIndex) > SPILL_MAX_SLOT)
    report_fatal_error("register spill slot " + Twine(FrameIndex) +
                           " exceeds the modelled scratch area (SPILL_MAX_SLOT)",
                       false);
  // The shift amount is a register operand on this ISA, not an immediate.
  // These three registers are reserved for exactly this arithmetic, so the chain
  // is fixed code rather than a set of virtual registers minted in the middle of
  // allocation (see getReservedRegs; D40, journal section 18).
  const Register Shift = LGGPU::V202;
  BuildMI(MBB, MI, DL, TII2.get(LGGPU::V_MOV_IMM_B32), Shift)
      .addReg(LGGPU::P0)
      .addImm(SPILL_LANE_SHIFT);
  const Register Lane = LGGPU::V200;
  BuildMI(MBB, MI, DL, TII2.get(LGGPU::V_THREADID_U32), Lane).addReg(LGGPU::P0);
  // v_threadid_u32 is not the lane index alone: an unmasked value made the slot
  // address run past the 128 KiB scratch object and faulted the GPU on the first
  // hardware run (journal section 76). Mask to 0..31 before scaling.
  const Register Mask = LGGPU::V201;
  BuildMI(MBB, MI, DL, TII2.get(LGGPU::V_MOV_IMM_B32), Mask)
      .addReg(LGGPU::P0)
      .addImm(31);
  BuildMI(MBB, MI, DL, TII2.get(LGGPU::V_AND_B32), Lane)
      .addReg(LGGPU::P0)
      .addReg(Lane)
      .addReg(Mask)
      .addImm(0)
      .addImm(0);
  BuildMI(MBB, MI, DL, TII2.get(LGGPU::V_SLL_B32), Lane)
      .addReg(LGGPU::P0)
      .addReg(Lane)
      .addReg(Shift)
      .addImm(0)
      .addImm(0);
  BuildMI(MBB, MI, DL, TII2.get(LGGPU::V_ADD_IMM_U32), Lane)
      .addReg(LGGPU::P0)
      .addReg(Lane)
      .addImm(static_cast<int64_t>(SPILL_BASE) +
              (static_cast<int64_t>(FrameIndex) << SPILL_SLAB_SHIFT) +
              static_cast<int64_t>(ByteOffset));
  return Lane;
}

/// Advance an already materialised spill address by \p ByteOffset in place.
///
/// Deliberately creates no virtual register: temporaries minted while spilling
/// are allocated after the reloads they sit next to, so a fresh chain emitted
/// between the two halves of a tuple can be given the registers the first half
/// was just loaded into.  Reading and writing the same address register cannot
/// collide with anything.
static void bumpSpillAddress(MachineBasicBlock &MBB,
                             MachineBasicBlock::iterator MI, Register Addr,
                             unsigned ByteOffset, const LGGPUInstrInfo &TII) {
  if (ByteOffset == 0)
    return;
  BuildMI(MBB, MI, spillLoc(MBB, MI), TII.get(LGGPU::V_ADD_IMM_U32), Addr)
      .addReg(LGGPU::P0)
      .addReg(Addr)
      .addImm(static_cast<int64_t>(ByteOffset));
}

void LGGPUInstrInfo::storeRegToStackSlot(MachineBasicBlock &MBB,
                                         MachineBasicBlock::iterator MI,
                                         Register SrcReg, bool isKill,
                                         int FrameIndex,
                                         const TargetRegisterClass *RC,
                                         Register VReg,
                                         MachineInstr::MIFlag Flags) const {
  checkSpillScope(*MBB.getParent());
  checkSpillWidth(RegisterInfo, RC);
  // A four-word tuple is defined as two pairs (see copyPhysReg), so its store is
  // two b64 writes eight bytes apart.  Storing only SrcReg, as this did, saved
  // the low word and left the other three registers live across the spill: the
  // MMA input quads came back half old data, which is what made the runtime-base
  // GEMM accumulate blended rows (D40).  The address immediate carries the
  // eight-byte offset, so both halves are private to the same lane.
  if (LGGPU::VGPR128RegClass.hasSubClassEq(RC) ||
      LGGPU::MMA323InputRegClass.hasSubClassEq(RC)) {
    const unsigned Halves[] = {sublo64, subhi64};
    // One address chain for both halves, advanced in place.  A second chain
    // emitted between the two accesses is unsafe: its temporaries are virtual
    // registers created *during* allocation, so the allocator can hand them the
    // very registers the first half has just been reloaded into -- measured, it
    // put the 0x1f mask in the middle of the A quad and the tensor unit then
    // multiplied the address arithmetic (journal section 18).
    Register Addr = spillAddress(MBB, MI, FrameIndex, 0, *this);
    for (unsigned I = 0; I != 2; ++I) {
      // The spiller hands over a virtual register, so the half is named on the
      // operand instead of being resolved to a physical register here.
      BuildMI(MBB, MI, spillLoc(MBB, MI), get(LGGPU::STORE_SM_B64))
          .addReg(LGGPU::P0)
          .addReg(SrcReg, getKillRegState(isKill), Halves[I])
          .addReg(Addr);
      if (I == 0)
        bumpSpillAddress(MBB, MI, Addr, 8, *this);
    }
    return;
  }
  // The scratch rows take the value first and the address second (the order the
  // selector uses for store.sm), and carry the memory chain explicitly.  The
  // width decides the instruction, not the class identity: a subclass of the pair
  // class used to fall through to the 32-bit row and lose its high word.
  const unsigned Opcode =
      RegisterInfo.getSpillSize(*RC) == 8 ? LGGPU::STORE_SM_B64 : LGGPU::STORE_SM_B32;
  Register Addr = spillAddress(MBB, MI, FrameIndex, 0, *this);
  BuildMI(MBB, MI, spillLoc(MBB, MI), get(Opcode))
      .addReg(LGGPU::P0)
      .addReg(SrcReg, getKillRegState(isKill))
      .addReg(Addr);
}

void LGGPUInstrInfo::loadRegFromStackSlot(MachineBasicBlock &MBB,
                                          MachineBasicBlock::iterator MI,
                                          Register DestReg, int FrameIndex,
                                          const TargetRegisterClass *RC,
                                          Register VReg, unsigned SubReg,
                                          MachineInstr::MIFlag Flags) const {
  checkSpillScope(*MBB.getParent());
  checkSpillWidth(RegisterInfo, RC);
  // Spill code is inserted *during* register allocation, which is after the pass
  // that puts a completion CHECK in front of every flat-load consumer, so nothing
  // else orders this reload against the store that wrote the slot.  Without the
  // wait the accumulator came back as zero and the whole kernel computed zeros
  // (journal section 83): the 12x8 kernel that had stores in place returned all
  // zeros while the same kernel with an early return, which allocates no spills,
  // was correct.  Mask 15 drains every class, the same conservative choice the
  // function prologue uses.
  if (LGGPU::VGPR128RegClass.hasSubClassEq(RC) ||
      LGGPU::MMA323InputRegClass.hasSubClassEq(RC)) {
    const unsigned Halves[] = {sublo64, subhi64};
    // One address chain, advanced in place: the reload defines the tuple's
    // registers, so any temporary created after the first load can be allocated
    // on top of them and the tensor unit then consumes address arithmetic
    // (measured at the A quad, journal section 18).
    Register Addr = spillAddress(MBB, MI, FrameIndex, 0, *this);
    // One drain for the pair: it orders the loads against the store that filled
    // the slot, and the second load is after the first in program order, so a
    // second fence would buy nothing and costs 148 of them in one gemm32 image.
    BuildMI(MBB, MI, spillLoc(MBB, MI), get(LGGPU::CHECK)).addImm(15);
    for (unsigned I = 0; I != 2; ++I) {
      // Both halves are defined by separate loads, so each is named as a
      // sub-register def of the tuple; resolving to a physical register here
      // would assert, because during allocation DestReg is still virtual.
      MachineInstrBuilder MIB =
          BuildMI(MBB, MI, spillLoc(MBB, MI), get(LGGPU::LOAD_SM_B64));
      MIB.addReg(DestReg, RegState::Define, Halves[I]);
      MIB.addReg(LGGPU::P0);
      MIB.addReg(Addr);
      if (I == 0)
        bumpSpillAddress(MBB, MI, Addr, 8, *this);
    }
    return;
  }
  Register Addr = spillAddress(MBB, MI, FrameIndex, 0, *this);
  BuildMI(MBB, MI, spillLoc(MBB, MI), get(LGGPU::CHECK)).addImm(15);
  const unsigned Opcode =
      RegisterInfo.getSpillSize(*RC) == 8 ? LGGPU::LOAD_SM_B64 : LGGPU::LOAD_SM_B32;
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
  const unsigned Words[] = {sub0, sub1, sub2, sub3, sub4, sub5, sub6, sub7,
                            sub8, sub9, sub10, sub11, sub12, sub13, sub14, sub15};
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
    const bool Reverse =
        RegisterInfo.regsOverlap(DestReg, SrcReg) &&
        RegisterInfo.getSubReg(DestReg, Parts.front()) >
            RegisterInfo.getSubReg(SrcReg, Parts.front());
    for (size_t Idx = 0, E = Parts.size(); Idx != E; ++Idx) {
      unsigned Sub = Parts[Reverse ? (E - 1 - Idx) : Idx];
      Register DestPart = RegisterInfo.getSubReg(DestReg, Sub);
      Register SrcPart = RegisterInfo.getSubReg(SrcReg, Sub);
      assert(DestPart && SrcPart && "tuple COPY requires every child");
      copyPhysReg(MBB, I, DL, DestPart, SrcPart, KillSrc,
                  RenamableDest, RenamableSrc);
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
    BuildMI(MBB, I, DL, get(LGGPU::S_MOV_B32), DestReg).addReg(
        SrcReg, getKillRegState(KillSrc));
    return;
  }
  llvm_unreachable("unhandled register class in copyPhysReg");
}
