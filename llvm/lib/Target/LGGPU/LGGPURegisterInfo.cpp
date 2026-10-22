//===-- LGGPURegisterInfo.cpp - LGGPU Register Information ----------------===//
#include "LGGPURegisterInfo.h"
#include "LGGPUSubtarget.h"
#include "llvm/CodeGen/MachineFunction.h"

#define GET_REGINFO_ENUM
#define GET_REGINFO_TARGET_DESC
#include "LGGPUGenRegisterInfo.inc"

using namespace llvm;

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
  // The explicit native OpenCL v3 contract supplies seven uniform geometry
  // words in high VGPRs. Keep their aliases out of the allocator as well.
  if (MF.getFunction().hasFnAttribute("lggpu-opencl-geometry")) {
    for (unsigned Reg : {LGGPU::V120, LGGPU::V121, LGGPU::V122, LGGPU::V123,
                         LGGPU::V124, LGGPU::V125, LGGPU::V126}) {
      Reserved.set(Reg);
      markSuperRegs(Reserved, Reg);
    }
  }
  return Reserved;
}

bool LGGPURegisterInfo::eliminateFrameIndex(
    MachineBasicBlock::iterator MI, int SPAdj, unsigned FIOperandNum,
    RegScavenger *RS) const {
  // Phase 2: no stack frame. This should never be called for valid kernels.
  llvm_unreachable("frame index elimination not expected in phase 2");
}
