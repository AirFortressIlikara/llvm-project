//===--------- LGGPU.cpp - Emit LLVM Code for LGGPU builtins --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This contains code to emit the LG200 tensor-unit builtins as LLVM code.
//
// The builtins are declared in clang/Basic/Builtins.td and reached only through
// CodeGenFunction::EmitBuiltinExpr's Triple::lggpu dispatch, which is set up in
// clang/Basic/Targets/LGGPU.cpp.
//
//===----------------------------------------------------------------------===//

#include "CodeGenFunction.h"
#include "clang/Basic/TargetBuiltins.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/IntrinsicsLGGPU.h"

using namespace clang;
using namespace CodeGen;
using namespace llvm;

/// Forward the builtin's arguments to the intrinsic of the same name.  The
/// arguments already have the intrinsic's operand types -- the tensor-unit rows
/// take repeated-word quads -- so nothing is converted here; the target selects
/// the row for the operand shape it sees.
static Value *emitMma(CodeGenFunction &CGF, const CallExpr *E,
                      Intrinsic::ID Id) {
  Function *F = CGF.CGM.getIntrinsic(Id);
  SmallVector<Value *, 3> Args;
  for (unsigned I = 0; I < F->getFunctionType()->getNumParams(); ++I)
    Args.push_back(CGF.EmitScalarExpr(E->getArg(I)));
  return CGF.Builder.CreateCall(F, Args);
}

Value *CodeGenFunction::EmitLGGPUBuiltinExpr(unsigned BuiltinID,
                                             const CallExpr *E) {
  switch (BuiltinID) {
  case LGGPU::BI__builtin_lggpu_mma_8816_i8_i8_zero:
    return emitMma(*this, E, Intrinsic::lggpu_mma_8816_i8_i8_zero);
  case LGGPU::BI__builtin_lggpu_mma_8816_i8_u8_zero:
    return emitMma(*this, E, Intrinsic::lggpu_mma_8816_i8_u8_zero);
  case LGGPU::BI__builtin_lggpu_mma_8816_u8_i8_zero:
    return emitMma(*this, E, Intrinsic::lggpu_mma_8816_u8_i8_zero);
  case LGGPU::BI__builtin_lggpu_mma_8816_u8_u8_zero:
    return emitMma(*this, E, Intrinsic::lggpu_mma_8816_u8_u8_zero);

  case LGGPU::BI__builtin_lggpu_mma_8816_i8_i8_zero_to: {
    // Store-through-pointer form: one word in for A, one for B, two words out.
    // The intrinsic's quads are wider than the hardware fragments, so element 0
    // carries the operand word and elements 0..1 of the result are the two
    // accumulator words this form publishes.
    Function *F = CGM.getIntrinsic(Intrinsic::lggpu_mma_8816_i8_i8_zero);
    llvm::FixedVectorType *Quad = llvm::FixedVectorType::get(Int32Ty, 4);

    // Broadcast rather than element 0 with undef elsewhere: the backend has no
    // constant-pool form for a partly undefined vector, and the hardware reads
    // only the first word of each quad anyway.
    llvm::Value *ABroadcast = EmitScalarExpr(E->getArg(1));
    llvm::Value *BBroadcast = EmitScalarExpr(E->getArg(2));
    llvm::Value *A = llvm::UndefValue::get(Quad);
    llvm::Value *B = llvm::UndefValue::get(Quad);
    for (unsigned I = 0; I < 4; ++I) {
      A = Builder.CreateInsertElement(A, ABroadcast, uint64_t{I});
      B = Builder.CreateInsertElement(B, BBroadcast, uint64_t{I});
    }

    llvm::Value *R = Builder.CreateCall(F, {A, B});
    llvm::Value *Out = EmitScalarExpr(E->getArg(0));
    llvm::Value *LastStore = nullptr;
    for (unsigned I = 0; I < 2; ++I) {
      llvm::Value *Word = Builder.CreateExtractElement(R, I);
      llvm::Value *Slot = Builder.CreateConstGEP1_32(Int32Ty, Out, I);
      Address SlotAddr(Slot, Int32Ty, CharUnits::fromQuantity(4));
      LastStore = Builder.CreateStore(Word, SlotAddr);
    }
    return LastStore;
  }

  case LGGPU::BI__builtin_lggpu_mma_323216_i8_i8_acc:
    return emitMma(*this, E, Intrinsic::lggpu_mma_323216_i8_i8_acc);
  case LGGPU::BI__builtin_lggpu_mma_323216_i8_u8_acc:
    return emitMma(*this, E, Intrinsic::lggpu_mma_323216_i8_u8_acc);
  case LGGPU::BI__builtin_lggpu_mma_323216_u8_i8_acc:
    return emitMma(*this, E, Intrinsic::lggpu_mma_323216_u8_i8_acc);
  case LGGPU::BI__builtin_lggpu_mma_323216_u8_u8_acc:
    return emitMma(*this, E, Intrinsic::lggpu_mma_323216_u8_u8_acc);

  case LGGPU::BI__builtin_lggpu_mma_323216_u8_u8_acc_win:
    return emitMma(*this, E, Intrinsic::lggpu_mma_323216_u8_u8_acc_win);
  case LGGPU::BI__builtin_lggpu_mma_323216_acc_fill:
    return emitMma(*this, E, Intrinsic::lggpu_mma_323216_acc_fill);
  case LGGPU::BI__builtin_lggpu_set_exec_mask:
    return emitMma(*this, E, Intrinsic::lggpu_set_exec_mask);
  case LGGPU::BI__builtin_lggpu_mma_323216_acc_win_word:
    return emitMma(*this, E, Intrinsic::lggpu_mma_323216_acc_win_word);
  case LGGPU::BI__builtin_lggpu_mma_323216_u8_u8_acc_win2:
    return emitMma(*this, E, Intrinsic::lggpu_mma_323216_u8_u8_acc_win2);
  case LGGPU::BI__builtin_lggpu_mma_323216_u8_u8_acc_win3:
    return emitMma(*this, E, Intrinsic::lggpu_mma_323216_u8_u8_acc_win3);
  case LGGPU::BI__builtin_lggpu_mma_323216_u8_u8_acc_win4:
    return emitMma(*this, E, Intrinsic::lggpu_mma_323216_u8_u8_acc_win4);

  // The signed window forms exist because the int8 GEMM's operands are
  // two's-complement bytes; the unsigned form is exact only while no product is
  // negative.
  case LGGPU::BI__builtin_lggpu_mma_323216_i8_i8_acc_win:
    return emitMma(*this, E, Intrinsic::lggpu_mma_323216_i8_i8_acc_win);
  case LGGPU::BI__builtin_lggpu_mma_323216_i8_i8_acc_win2:
    return emitMma(*this, E, Intrinsic::lggpu_mma_323216_i8_i8_acc_win2);
  case LGGPU::BI__builtin_lggpu_mma_323216_i8_i8_acc_win3:
    return emitMma(*this, E, Intrinsic::lggpu_mma_323216_i8_i8_acc_win3);
  case LGGPU::BI__builtin_lggpu_mma_323216_i8_i8_acc_win4:
    return emitMma(*this, E, Intrinsic::lggpu_mma_323216_i8_i8_acc_win4);

  case LGGPU::BI__builtin_lggpu_mma_323216_acc_win2_fill:
    return emitMma(*this, E, Intrinsic::lggpu_mma_323216_acc_win2_fill);
  case LGGPU::BI__builtin_lggpu_mma_323216_acc_win3_fill:
    return emitMma(*this, E, Intrinsic::lggpu_mma_323216_acc_win3_fill);
  case LGGPU::BI__builtin_lggpu_mma_323216_acc_win4_fill:
    return emitMma(*this, E, Intrinsic::lggpu_mma_323216_acc_win4_fill);
  case LGGPU::BI__builtin_lggpu_mma_323216_acc_win2_word:
    return emitMma(*this, E, Intrinsic::lggpu_mma_323216_acc_win2_word);
  case LGGPU::BI__builtin_lggpu_mma_323216_acc_win3_word:
    return emitMma(*this, E, Intrinsic::lggpu_mma_323216_acc_win3_word);
  case LGGPU::BI__builtin_lggpu_mma_323216_acc_win4_word:
    return emitMma(*this, E, Intrinsic::lggpu_mma_323216_acc_win4_word);

  case LGGPU::BI__builtin_lggpu_load_sm_matrix_x4: {
    // Store-through-pointer form: SM byte address + constant imm8 swizzle in,
    // four 32-bit matrix words out.
    Function *F = CGM.getIntrinsic(Intrinsic::lggpu_load_sm_matrix_x4);
    llvm::Value *Out = EmitScalarExpr(E->getArg(0));
    llvm::Value *Addr = EmitScalarExpr(E->getArg(1));
    llvm::Value *Imm = EmitScalarExpr(E->getArg(2));
    llvm::Value *R = Builder.CreateCall(F, {Addr, Imm});
    llvm::Value *LastStore = nullptr;
    for (unsigned I = 0; I < 4; ++I) {
      llvm::Value *Word = Builder.CreateExtractElement(R, I);
      llvm::Value *Slot = Builder.CreateConstGEP1_32(Int32Ty, Out, I);
      Address SlotAddr(Slot, Int32Ty, CharUnits::fromQuantity(4));
      LastStore = Builder.CreateStore(Word, SlotAddr);
    }
    return LastStore;
  }

  default:
    return nullptr;
  }
}
