//===-- LGGPUISelLowering.h - LGGPU DAG Lowering ----------------*- C++ -*-===//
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
  // predicate is a bitwise AND against one (journal 86.39).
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

  // Operation actions below are Legal, Expand or Custom; the Custom entries are
  // the ones with no row of their own (module-constant addresses and the high
  // half of an unsigned 64x64 product). Legality and admission checks are
  // separate responsibilities.
  SDValue LowerOperation(SDValue Op, SelectionDAG &DAG) const override;

  // High 64 bits of an unsigned 64x64 product, built from 32x32 products.
  SDValue LowerMulhuI64(SDValue Op, SelectionDAG &DAG) const;

  // Prefer the single native f32 MAC for llvm.fmuladd, whose IR contract
  // permits contraction. This does not grant contraction to strict mul/add.
  bool isFMAFasterThanFMulAndFAdd(const MachineFunction &, EVT VT) const override {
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

  MachineBasicBlock *EmitInstrWithCustomInserter(MachineInstr &MI,
                                                  MachineBasicBlock *BB) const override;

private:
  const LGGPUSubtarget &Subtarget;
};

} // namespace llvm

#endif
