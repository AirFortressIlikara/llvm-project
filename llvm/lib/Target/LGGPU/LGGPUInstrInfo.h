//===-- LGGPUInstrInfo.h - LGGPU Instruction Information --------*- C++ -*-===//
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

  // No branch analysis in phase 2.
  bool analyzeBranch(MachineBasicBlock &MBB, MachineBasicBlock *&TBB,
                     MachineBasicBlock *&FBB,
                     SmallVectorImpl<MachineOperand> &Cond,
                     bool AllowModify) const override {
    return true; // not implemented yet
  }
};

} // namespace llvm

#endif
