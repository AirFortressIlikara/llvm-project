//===-- LGGPUInstrInfo.cpp - LGGPU Instruction Information ----------------===//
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
// Every current native kernel fits the 256-register file. A kernel that needs
// a spill is refused by name here rather than through the base class's
// generic abort, so the failure says what the backend is missing.
void LGGPUInstrInfo::storeRegToStackSlot(MachineBasicBlock &MBB,
                                         MachineBasicBlock::iterator MI,
                                         Register SrcReg, bool isKill,
                                         int FrameIndex,
                                         const TargetRegisterClass *RC,
                                         Register VReg,
                                         MachineInstr::MIFlag Flags) const {
  report_fatal_error(
      "native OpenCL kernel needs register spills, which this backend does not implement",
      false);
}

void LGGPUInstrInfo::loadRegFromStackSlot(MachineBasicBlock &MBB,
                                          MachineBasicBlock::iterator MI,
                                          Register DestReg, int FrameIndex,
                                          const TargetRegisterClass *RC,
                                          Register VReg, unsigned SubReg,
                                          MachineInstr::MIFlag Flags) const {
  report_fatal_error(
      "native OpenCL kernel needs register spills, which this backend does not implement",
      false);
}

void LGGPUInstrInfo::copyPhysReg(MachineBasicBlock &MBB,
                                 MachineBasicBlock::iterator I,
                                 const DebugLoc &DL, Register DestReg,
                                 Register SrcReg, bool KillSrc,
                                 bool RenamableDest, bool RenamableSrc) const {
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
    for (unsigned Sub : Parts) {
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
