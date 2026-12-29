//===-- LGGPUISelLowering.h - LGGPU DAG Lowering ----------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef LLVM_LIB_TARGET_LGGPU_LGGPUISELLOWERING_H
#define LLVM_LIB_TARGET_LGGPU_LGGPUISELLOWERING_H

#include "LGGPURegisterInfo.h"
#include "llvm/CodeGen/TargetLowering.h"

namespace llvm {

class LGGPUSubtarget;

class LGGPUTargetLowering : public TargetLowering {
public:
  // i1 is a predicate register here, so a comparison's result is one predicate
  // per lane rather than a value at the width of its operands. Without this the
  // DAG builder wraps every 64-bit compare in `truncate to i1`, and the ISA has
  // no numeric truncation row - the only way from a general register into a
  // predicate is a bitwise AND against one.
  EVT getSetCCResultType(const DataLayout &DL, LLVMContext &Context,
                         EVT VT) const override {
    return EVT(MVT::i1);
  }

  LGGPUTargetLowering(const TargetMachine &TM, const LGGPUSubtarget &STI);

  // Shift counts use one 32-bit VGPR even when the shifted value is i64.
  // The default pointer-sized count (i64 here) inserted an unselectable
  // zero_extend before every i32 variable shift.
  MVT getScalarShiftAmountTy(const DataLayout &, EVT) const override {
    return MVT::i32;
  }

  // Inline assembly. Without
  // these two hooks the target registers no constraint letter at all, so clang
  // parses `__asm__` and then fails with "invalid output constraint '=v'", or
  // with "couldn't allocate output register for constraint 'r'". Registering
  // the files is what makes the rest of the ISA reachable from a kernel, which
  // is the shortest route to the vector-buffer loads whose 12-bit immediate
  // offset would remove the two 64-bit address adds every flat access pays
  // today: 986 address adds in a 2582-instruction kernel.
  //
  // 'v' = vector file (where kernel values live), 's' = scalar file, and 'r' is
  // accepted as an alias for 'v': a kernel value has no scalar home unless the
  // author asked for one by naming 's'.
  TargetLowering::ConstraintType
  getConstraintType(StringRef Constraint) const override;

  std::pair<unsigned, const TargetRegisterClass *>
  getRegForInlineAsmConstraint(const TargetRegisterInfo *TRI,
                               StringRef Constraint, MVT VT) const override;

  // Operation actions below are Legal, Expand or Custom; the Custom entries are
  // the ones with no row of their own (module-constant addresses and the high
  // half of an unsigned 64x64 product). Legality and admission checks are
  // separate responsibilities.
  SDValue LowerOperation(SDValue Op, SelectionDAG &DAG) const override;

  // High 64 bits of an unsigned 64x64 product, built from 32x32 products.
  SDValue LowerMulhuI64(SDValue Op, SelectionDAG &DAG) const;
  /// Signed high half of a 64x64 multiply, built from the unsigned one: the
  /// signed product differs from the unsigned one by exactly the correction
  /// terms (a < 0 ? b : 0) + (b < 0 ? a : 0).
  SDValue LowerMulhsI64(SDValue Op, SelectionDAG &DAG) const;
  /// Magnitude form of a signed 64-bit to f32 conversion: the selector only
  /// knows the unsigned wide conversion, so the sign is taken out of the value
  /// here and put back on the result.
  SDValue LowerSintToFpI64(SDValue Op, SelectionDAG &DAG) const;
  SDValue PerformDAGCombine(SDNode *N, DAGCombinerInfo &DCI) const override;

  // Keep 128-bit vector loads intact so DAGCombiner does not narrow them back
  // into redundant b64 loads beside the surviving b128 load.
  bool shouldReduceLoadWidth(SDNode *Load, ISD::LoadExtType ExtTy, EVT NewVT,
                             std::optional<unsigned> ByteOffset =
                                 std::nullopt) const override {
    if (Load->getOpcode() == ISD::LOAD) {
      EVT OldVT = cast<LoadSDNode>(Load)->getMemoryVT();
      if (OldVT == MVT::v4i32 || OldVT == MVT::v4f32)
        return false;
    }
    return TargetLowering::shouldReduceLoadWidth(Load, ExtTy, NewVT,
                                                 ByteOffset);
  }

  // Prefer the single native f32 MAC for llvm.fmuladd, whose IR contract
  // permits contraction. This does not grant contraction to strict mul/add.
  bool isFMAFasterThanFMulAndFAdd(const MachineFunction &,
                                  EVT VT) const override {
    return VT == MVT::f32;
  }

  SDValue LowerFormalArguments(SDValue Chain, CallingConv::ID CallConv,
                               bool IsVarArg,
                               const SmallVectorImpl<ISD::InputArg> &Ins,
                               const SDLoc &DL, SelectionDAG &DAG,
                               SmallVectorImpl<SDValue> &InVals) const override;

  SDValue LowerReturn(SDValue Chain, CallingConv::ID CallConv, bool IsVarArg,
                      const SmallVectorImpl<ISD::OutputArg> &Outs,
                      const SmallVectorImpl<SDValue> &OutVals, const SDLoc &DL,
                      SelectionDAG &DAG) const override;

  MachineBasicBlock *
  EmitInstrWithCustomInserter(MachineInstr &MI,
                              MachineBasicBlock *BB) const override;

private:
  const LGGPUSubtarget &Subtarget;
};

} // namespace llvm

#endif
