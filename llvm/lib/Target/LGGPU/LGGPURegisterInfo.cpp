//===-- LGGPURegisterInfo.cpp - LGGPU Register Information ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "LGGPURegisterInfo.h"
#include "LGGPU.h"
#include "LGGPUMachineFunctionInfo.h"
#include "LGGPUSubtarget.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicsLGGPU.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"

#define GET_REGINFO_ENUM
#define GET_REGINFO_TARGET_DESC
#include "LGGPUGenRegisterInfo.inc"

using namespace llvm;

#define DEBUG_TYPE "lggpu-mfi"

LGGPURegisterInfo::LGGPURegisterInfo() : LGGPUGenRegisterInfo(0) {}

BitVector LGGPURegisterInfo::getReservedRegs(const MachineFunction &MF) const {
  BitVector Reserved(getNumRegs());
  // ZERO and SCC are special-purpose, not allocatable.
  Reserved.set(LGGPU::ZERO);
  Reserved.set(LGGPU::SCC);
  // P0 is the *lane gate* that every vector ALU op takes as its PJ2 operand
  // ("the predicate gates the lane write").  The vendor emits `p0` there
  // without defining it, i.e. it is a preloaded function-entry value (the
  // initial active-lane mask), so it is a live-in rather than an allocated
  // register.  Reserving it keeps it out of the allocator's pool -- which is
  // also what leaves p1..p3 free for the branch idiom's mask intersect,
  // matching the vendor's `s_and.b32 p1, p0, s6, scc` -> `czb p1`.
  Reserved.set(LGGPU::P0);
  // The current flat-memory form names this descriptor pair physically.
  // Allocating either half for an unrelated value would silently change the
  // address used by a later load/store.
  Reserved.set(LGGPU::S20);
  Reserved.set(LGGPU::S21);
  // Scalar tuples alias each half; the descriptor pair must stay reserved.
  markSuperRegs(Reserved, LGGPU::S20);
  markSuperRegs(Reserved, LGGPU::S21);
  // The dispatch preloads a handful of scalars before the shader starts, and
  // the ones that matter here are the work-group coordinates.  The vendor's
  // kernel has sixty scalar registers and never writes s12, s13 or s102 --
  // those are exactly the preloaded ones, and s13 is used as a group index
  // times a stride.  Our images declare about twenty-five scalars, i.e.
  // everything from s0 up was fair game for the allocator, so s13 was being
  // used as scratch and read back as zero. Reserving the low preloaded range
  // keeps those values intact so getsgpr can see them (s11 is the 1-D
  // workgroup id used by wg=256 kernels).
  for (unsigned Reg :
       {LGGPU::S11, LGGPU::S12, LGGPU::S13, LGGPU::S14, LGGPU::S15}) {
    Reserved.set(Reg);
    markSuperRegs(Reserved, Reg);
  }
  // Reserve a small bank of high SGPRs (<= S101, below inline constants) for
  // fast, memory-free PRED (p1..p3) spill slots so kernels that temporarily
  // need >3 predicates never bounce lane masks through shared memory.
  for (unsigned Reg : {LGGPU::S94, LGGPU::S95, LGGPU::S96, LGGPU::S97,
                       LGGPU::S98, LGGPU::S99, LGGPU::S100, LGGPU::S101}) {
    Reserved.set(Reg);
    markSuperRegs(Reserved, Reg);
  }
  // ABI 6 reads the argument record's base from s6:s7, which the dispatch
  // preloads from STSCFG(0x58,2); the geometry record is read as an offset from
  // the same pair. Both halves are ABI inputs for the whole kernel: the reads
  // are physical-register reads with no declared def, so the allocator must
  // never hand them out as scratch. ABI 5 keeps them allocatable, which is
  // why this is conditional rather than global.
  if (MF.getFunction().hasFnAttribute("lggpu-opencl-kernarg-dynamic")) {
    for (unsigned Reg : {LGGPU::S6, LGGPU::S7}) {
      Reserved.set(Reg);
      markSuperRegs(Reserved, Reg);
    }
  }
  // The explicit native OpenCL v3 contract supplies seven uniform geometry
  // words in high VGPRs. Keep their aliases out of the allocator as well.
  if (MF.getFunction().hasFnAttribute("lggpu-opencl-geometry")) {
    for (unsigned Reg : {LGGPU::V120, LGGPU::V121, LGGPU::V122, LGGPU::V123,
                         LGGPU::V124, LGGPU::V125, LGGPU::V126}) {
      Reserved.set(Reg);
      markSuperRegs(Reserved, Reg);
    }
  }
  // The native dispatch preloads v0 with the work-item id.  ISel turns
  // `llvm.lggpu.workitem.id` into a copy from it and declares it live-in on
  // every block, because the machine scheduler may sink that copy into a block
  // (the scheduler may sink that copy into a later block).  A live-in of an
  // allocatable register on a non-entry block is illegal, and the native group
  // loop always gives an OpenCL kernel more than one block, so every `--abi 5`
  // kernel used to abort with "MBB has allocatable live-in $v0".  Reserve v0
  // exactly when the function reads it: it is an ABI input like the geometry
  // words above, not allocator scratch. A multi-wave spill address reads v0 too
  // (the wave-relative thread id is not enough across waves: every wave reads
  // 0..31), and it reads it from the allocator's code rather than from an IR
  // call, so the scan below cannot see it.  Reserve v0 for exactly those
  // functions: the same predicate the spill layout uses, so nothing else
  // changes.
  const bool MultiWaveSpillAddr =
      LGGPUUseMultiWaveSpill() && declaredGroupLanes(MF.getFunction()) > 32;
  bool UsesWorkitemId = MultiWaveSpillAddr;
  for (const BasicBlock &BB : MF.getFunction()) {
    for (const Instruction &I : BB) {
      const auto *Call = dyn_cast<CallBase>(&I);
      if (Call && Call->getIntrinsicID() == Intrinsic::lggpu_workitem_id) {
        UsesWorkitemId = true;
        break;
      }
    }
    if (UsesWorkitemId)
      break;
  }
  if (UsesWorkitemId) {
    Reserved.set(LGGPU::V0);
    markSuperRegs(Reserved, LGGPU::V0);
  }
  // Window-form MMA instructions read and write one of four 32-word physical
  // accumulator windows (V64..V95, V96..V127, V128..V159, V160..V191)
  // implicitly rather than through explicit register operands. Reserve every
  // window used by the function so the allocator keeps ordinary values out of
  // those live ranges.
  bool UsesWin[4] = {false, false, false, false};
  const MCInstrInfo &MCII = *MF.getSubtarget().getInstrInfo();
  for (const MachineBasicBlock &MBB : MF) {
    for (const MachineInstr &MI : MBB) {
      StringRef Name = MCII.getName(MI.getOpcode());
      if (!Name.contains("MMA323216_"))
        continue;
      if (Name.ends_with("_ACC_WIN"))
        UsesWin[0] = true;
      else if (Name.ends_with("_ACC_WIN2"))
        UsesWin[1] = true;
      else if (Name.ends_with("_ACC_WIN3"))
        UsesWin[2] = true;
      else if (Name.ends_with("_ACC_WIN4"))
        UsesWin[3] = true;
    }
  }
  constexpr unsigned WinBases[4] = {LGGPU::V64, LGGPU::V96, LGGPU::V128,
                                    LGGPU::V160};
  for (unsigned W = 0; W < 4; ++W) {
    if (!UsesWin[W])
      continue;
    for (unsigned Reg = WinBases[W]; Reg < WinBases[W] + 32; ++Reg) {
      Reserved.set(Reg);
      markSuperRegs(Reserved, Reg);
    }
  }
  return Reserved;
}

bool LGGPURegisterInfo::eliminateFrameIndex(MachineBasicBlock::iterator MI,
                                            int SPAdj, unsigned FIOperandNum,
                                            RegScavenger *RS) const {
  // Phase 2: no stack frame. This should never be called for valid kernels.
  llvm_unreachable("frame index elimination not expected in phase 2");
}

unsigned LGGPURegisterInfo::getRegPressureSetLimit(const MachineFunction &MF,
                                                   unsigned Idx) const {
  unsigned Limit = LGGPUGenRegisterInfo::getRegPressureSetLimit(MF, Idx);

  // Only the class whose registers are the wave's own is capped; every other
  // set keeps the generated limit.
  const int *VGPRSets = getRegClassPressureSets(&LGGPU::VGPRRegClass);
  if (!VGPRSets)
    return Limit;

  for (const int *S = VGPRSets; *S >= 0; ++S) {
    if (static_cast<unsigned>(*S) != Idx)
      continue;
    const auto *MFI = MF.getInfo<LGGPUMachineFunctionInfo>();
    if (!MFI)
      return Limit;
    // Never raise the generated limit: the budget can only be tighter than the
    // register file.
    unsigned Capped = std::min(Limit, MFI->getVGPRBudget());
    LLVM_DEBUG(dbgs() << "lggpu-mfi: pset " << Idx << " limit " << Limit
                      << " -> " << Capped << '\n');
    return Capped;
  }
  return Limit;
}
