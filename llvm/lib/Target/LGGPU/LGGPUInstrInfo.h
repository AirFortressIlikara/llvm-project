//===-- LGGPUInstrInfo.h - LGGPU Instruction Information --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef LLVM_LIB_TARGET_LGGPU_LGGPUINSTRINFO_H
#define LLVM_LIB_TARGET_LGGPU_LGGPUINSTRINFO_H

#include "LGGPURegisterInfo.h"
#include "llvm/CodeGen/TargetInstrInfo.h"

#define GET_INSTRINFO_HEADER
#include "LGGPUGenInstrInfo.inc"

namespace llvm {

class LGGPUSubtarget;

class LGGPUInstrInfo : public LGGPUGenInstrInfo {
  const LGGPURegisterInfo RegisterInfo;

public:
  explicit LGGPUInstrInfo(const LGGPUSubtarget &STI);

  const LGGPURegisterInfo &getRegisterInfo() const { return RegisterInfo; }

  // Spill and reload go to the per-lane slab in the scratch object; the layout
  // and its two admission gates (which widths it can hold, and how wide a
  // work-group may be before the slabs alias across waves) are in
  // LGGPUInstrInfo.cpp.  Both hooks are implemented: this comment used to say
  // "spills are not implemented", which was true before the slab existed and
  // contradicted the implementations directly below it.
  void storeRegToStackSlot(
      MachineBasicBlock &MBB, MachineBasicBlock::iterator MI, Register SrcReg,
      bool isKill, int FrameIndex, const TargetRegisterClass *RC, Register VReg,
      MachineInstr::MIFlag Flags = MachineInstr::NoFlags) const override;
  void loadRegFromStackSlot(
      MachineBasicBlock &MBB, MachineBasicBlock::iterator MI, Register DestReg,
      int FrameIndex, const TargetRegisterClass *RC, Register VReg,
      unsigned SubReg = 0,
      MachineInstr::MIFlag Flags = MachineInstr::NoFlags) const override;

  // SPILL_SAVE_V128 / SPILL_RESTORE_V128 survive register allocation as a
  // single instruction so that the whole four-word tuple is one definition;
  // this turns each into the address advance plus two scratch accesses once the
  // registers are physical.  Runs from ExpandPostRAPseudos.
  bool expandPostRAPseudo(MachineInstr &MI) const override;

  // Register-to-register copies.  Required as soon as the register allocator
  // has to move a value between register classes -- which the even-base
  // address class (VGPRPairOp) forces, and which any constrained class will.
  void copyPhysReg(MachineBasicBlock &MBB, MachineBasicBlock::iterator I,
                   const DebugLoc &DL, Register DestReg, Register SrcReg,
                   bool KillSrc, bool RenamableDest = false,
                   bool RenamableSrc = false) const override;

  // Native words are eight bytes, but printer pseudos can emit several words.
  // Use the declared Size (e.g. READ_ENV_REG=16, BLOCK_ADDRESS=24) so layout
  // queries and the actual expansion share the same instruction definition.
  unsigned getInstSizeInBytes(const MachineInstr &MI) const override {
    return MI.getDesc().getSize();
  }

  // Constant materialization is safe to rematerialize when gated by the
  // function-level execution mask $p0, avoiding holding VGPRs across long
  // regions or spilling constants to shared memory.
  bool isReMaterializableImpl(const MachineInstr &MI) const override;

  // Avoid hoisting cheap VGPR-defining instructions out of an outer loop when
  // none of their uses live inside a nested sub-loop (otherwise their live
  // ranges stretch across the hot inner loop and can push VGPRs past the
  // 128-VGPR occupancy cliff).
  bool shouldHoist(const MachineInstr &MI,
                   const MachineLoop *FromLoop) const override;

  // Report base pointer and byte width for flat vector loads and stores so
  // MachineScheduler's load/store clustering mutations can group adjacent
  // accesses.
  bool getMemOperandsWithOffsetWidth(
      const MachineInstr &MI, SmallVectorImpl<const MachineOperand *> &BaseOps,
      int64_t &Offset, bool &OffsetIsScalable, LocationSize &Width,
      const TargetRegisterInfo *TRI) const override;

  bool shouldClusterMemOps(ArrayRef<const MachineOperand *> BaseOps1,
                           int64_t Offset1, bool OffsetIsScalable1,
                           ArrayRef<const MachineOperand *> BaseOps2,
                           int64_t Offset2, bool OffsetIsScalable2,
                           unsigned ClusterSize,
                           unsigned NumBytes) const override;

  // No conditional branch analysis in phase 2, but BranchFolder's tail-merging
  // calls insertBranch/removeBranch for unconditional `b <label>` replacements.
  bool analyzeBranch(MachineBasicBlock &MBB, MachineBasicBlock *&TBB,
                     MachineBasicBlock *&FBB,
                     SmallVectorImpl<MachineOperand> &Cond,
                     bool AllowModify) const override {
    return true; // not implemented yet
  }

  unsigned insertBranch(MachineBasicBlock &MBB, MachineBasicBlock *TBB,
                        MachineBasicBlock *FBB, ArrayRef<MachineOperand> Cond,
                        const DebugLoc &DL,
                        int *BytesAdded = nullptr) const override;

  unsigned removeBranch(MachineBasicBlock &MBB,
                        int *BytesRemoved = nullptr) const override;
};

} // namespace llvm

#endif
