//===-- LGGPUUnmodelledCheck.cpp - reject what phase 2 does not model -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass defines the admitted IR contracts: value types alone do not say
// whether an operation, floating mode, descriptor or atomic scope is supported.
// Some types are legal only for specific operations or uses. Reject everything
// outside those explicit contracts before the legalizer invents a libcall or
// the selector loses enough context to explain the error.
//
// Why this exists
// ---------------
// Before f64 pairs were legal, an unsupported f64 operation aborted the
// compiler inside LLVM's soft-float expansion:
//
//     $ llc -mtriple=lggpu -filetype=asm fptosi_f64.ll
//     LLVM ERROR: unsupported library call operation
//     Stack dump: ... DAGTypeLegalizer::SoftenFloatOp_FP_TO_XINT ...
//
// f64 now has a register-pair class, but many operations still have no safe
// mapping.  This IR pass keeps their diagnostic specific and prevents an
// unsupported operation from reaching an accidental legalization path.
//
// The check runs from LGGPUPassConfig::addIRPasses before instruction
// selection and its type legalizer. Generic IR preparation can still follow
// this hook; the input here is not necessarily the source IR as written.  It
// reports one clean line and exits with status 1 -- deliberately
// `report_fatal_error(..., GenCrashDiag=false)` instead of `emitError` plus an
// assertion: during codegen a diagnostic handler is installed that records
// errors without stopping, which is why the existing stack-argument diagnostic
// still ends in `UNREACHABLE executed at ...`.
//
// Before checking, expand generic i16/half casts through exact i32/f32
// intermediates. The legacy native rows remain unselected. Report these IR
// changes so the pass manager invalidates analyses that depend on instructions.
//
// What is allowed
// ---------------
// Moving an f64 bit pattern is not an operation: arguments, returns, PHI nodes,
// bitcasts, loads, stores, `freeze` and the intrinsics that are pure bit
// manipulation (`llvm.fabs`, `llvm.fneg`, `llvm.copysign`) all compile to
// 32-bit register moves today.  The check only rejects the operations that
// would need arithmetic or conversion hardware.
//
// What makes this fail (M3)
// -------------------------
// Each input under `test/Phase2/unsupported/` declares the substring its
// diagnostic must contain; `tools/check_unsupported.py --gate` requires a
// non-zero exit *and* that substring.  An input that compiles, a diagnostic
// that does not name the operation, or a missing `; EXPECT:` line are all
// failures there.  `--selftest` proves both directions can be reported.
//
//===----------------------------------------------------------------------===//

#include "LGGPU.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/IntrinsicsLGGPU.h"
#include "llvm/IR/Operator.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/WithColor.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdlib>

using namespace llvm;

#define DEBUG_TYPE "lggpu-unmodelled"

// The MMA323216 window forms are gated on a constant repeated-word A/B because
// only that form has a CPU-checked hardware reference. This switch exists to
// take the missing measurement: it admits a non-constant quad so
// the machine code can be run, and it widens no claim. Off by default.
static cl::opt<bool> AllowDynamicMmaWindow(
    "lggpu-allow-dynamic-mma-window",
    cl::desc("Admit the unverified non-constant MMA323216 A/B window form "
             "(measurement only)"),
    cl::Hidden, cl::init(false));

// Keep indirect targets uniform and derived from a concrete local label.
// Explicit lane reads may hide the constant from generic folding, but must
// retain its provenance. Dynamic pointer/PHI/select targets are not admitted.
const BlockAddress *llvm::getLGGPUIndirectBlockAddress(const Value *V) {
  if (const auto *BA = dyn_cast<BlockAddress>(V))
    return BA;
  if (const auto *Op = dyn_cast<Operator>(V))
    if ((Op->getOpcode() == Instruction::PtrToInt &&
         V->getType()->isIntegerTy(64)) ||
        (Op->getOpcode() == Instruction::IntToPtr &&
         Op->getOperand(0)->getType()->isIntegerTy(64)) ||
        (Op->getOpcode() == Instruction::BitCast &&
         V->getType()->isPointerTy() &&
         Op->getOperand(0)->getType()->isPointerTy()))
      return getLGGPUIndirectBlockAddress(Op->getOperand(0));
  if (const auto *Call = dyn_cast<CallInst>(V))
    if (const Function *Callee = Call->getCalledFunction())
      if (Callee->getIntrinsicID() == Intrinsic::lggpu_read_first_lane_i64)
        return getLGGPUIndirectBlockAddress(Call->getArgOperand(0));
  return nullptr;
}

namespace {

/// True if the instruction only moves f64 bit patterns (or flips their sign
/// bits), which the backend already does through 32-bit register pairs.
// The call admission gate below checks the finite registered intrinsic list.
// These raw compares deliberately consume narrow/wide FP and integer values.
static bool isNativeConstantCompare(const Instruction &I) {
  const auto *Call = dyn_cast<CallInst>(&I);
  const Function *Callee = Call ? Call->getCalledFunction() : nullptr;
  return Callee && Callee->getName().starts_with("llvm.lggpu.cmp.constant.");
}

bool isModelledF64Use(const Instruction &I) {
  if (isNativeConstantCompare(I))
    return true;
  if (isa<BitCastInst>(I) || isa<LoadInst>(I) || isa<StoreInst>(I) ||
      isa<PHINode>(I) || isa<ReturnInst>(I) || isa<FreezeInst>(I))
    return true;
  // FREXP's aggregate has one f64 and one i32 component. Allow extraction
  // only from that intrinsic; unrelated aggregate operations remain refused.
  if (const auto *EV = dyn_cast<ExtractValueInst>(&I))
    if (const auto *CI = dyn_cast<CallInst>(EV->getAggregateOperand()))
      if (const Function *Callee = CI->getCalledFunction())
        return Callee->getIntrinsicID() == Intrinsic::frexp &&
               CI->getType()->getStructElementType(1)->isIntegerTy(32);
  // Supported f64 arithmetic includes add, multiply, min/max (with the IR
  // flag gate in the selector), fused multiply-add and rounding.  There is
  // no general v_sub_f64 or divide path. Approximate reciprocal and sqrt need
  // explicit fast-math and IEEE input semantics, checked below.
  if (const auto *BO = dyn_cast<BinaryOperator>(&I)) {
    if (BO->getOpcode() == Instruction::FAdd ||
        BO->getOpcode() == Instruction::FMul)
      return true;
    // Only 1/x is a native reciprocal. Arbitrary a/b would need a separate
    // multiply and accuracy model, so it remains an explicitly refused path.
    // RCP preserves subnormal results too; output FTZ also needs a sequence.
    if (BO->getOpcode() == Instruction::FDiv && BO->isFast() &&
        I.getFunction()->getDenormalMode(APFloat::IEEEdouble()) ==
            DenormalMode::getIEEE())
      if (const auto *One = dyn_cast<ConstantFP>(BO->getOperand(0)))
        if (One->getValueAPF().isExactlyValue(1.0))
          return true;
    // The only modelled f64 subtraction is FRACT's x-floor(x) idiom.
    // Mirror the selector's mode/flag checks to keep other subtraction loud.
    if (BO->getOpcode() == Instruction::FSub && BO->hasNoNaNs() &&
        BO->hasNoSignedZeros() &&
        I.getFunction()->getDenormalMode(APFloat::IEEEdouble()).inputsAreZero())
      if (const auto *Floor = dyn_cast<IntrinsicInst>(BO->getOperand(1)))
        return Floor->getIntrinsicID() == Intrinsic::floor &&
               Floor->getArgOperand(0) == BO->getOperand(0);
  }
  // Conversions: fpext/fptrunc between f32 and f64, and the integer pair
  // `sitofp`/`uitofp`/`fptosi`/`fptoui` (i32 and f64 on opposite sides).
  if (const auto *CI = dyn_cast<CastInst>(&I)) {
    Type *Src = CI->getSrcTy();
    Type *Dst = CI->getDestTy();
    const bool F32F64 = (Src->isFloatTy() && Dst->isDoubleTy()) ||
                        (Src->isDoubleTy() && Dst->isFloatTy());
    const bool I32F64 = (Src->isIntegerTy(32) && Dst->isDoubleTy()) ||
                        (Src->isDoubleTy() && Dst->isIntegerTy(32));
    if (F32F64 || I32F64)
      return true;
  }
  // `fneg double %a` is a UnaryOperator, not an intrinsic call.
  if (isa<UnaryOperator>(I) && I.getOpcode() == Instruction::FNeg)
    return true;
  // A comparison *produces* i1 and only *reads* f64, so whether it is modelled
  // depends on its use; `classifyF32Compare` below decides that (a branch
  // condition, and for f32 also a select condition).  Refusing it here by name
  // would run before that rule and mask it.
  if (isa<FCmpInst>(I))
    return true;
  if (const auto *CI = dyn_cast<CallInst>(&I))
    if (const Function *Callee = CI->getCalledFunction())
      switch (Callee->getIntrinsicID()) {
      case Intrinsic::is_fpclass:
        // The single direct branch consumer is checked separately below.
        return true;
      case Intrinsic::frexp:
        // The hardware exponent result is i32; other overloads stay loud.
        return CI->getType()->getStructElementType(1)->isIntegerTy(32);
      case Intrinsic::ldexp:
        // This row has an i32 exponent, not a second f64 pair.
        return CI->getArgOperand(1)->getType()->isIntegerTy(32);
      case Intrinsic::sqrt:
        // This row is not correctly rounded. Require the complete fast
        // contract and IEEE input mode: this row preserves subnormal inputs.
        // A function requesting input FTZ needs explicit flushing; ordinary
        // sqrt must keep failing by name rather than silently losing precision.
        return CI->isFast() &&
               I.getFunction()->getDenormalMode(APFloat::IEEEdouble()).Input ==
                   DenormalMode::IEEE;
      case Intrinsic::fabs:
      case Intrinsic::fma:
      case Intrinsic::minnum:
      case Intrinsic::maxnum:
      case Intrinsic::floor:
      case Intrinsic::ceil:
      case Intrinsic::trunc:
      case Intrinsic::roundeven:
        return true;
      default:
        // `copysign.f64` needs both sign fields and has no measured sequence
        // here (there is no `v_copysign_f64` row), so it is refused by name
        // rather than reaching instruction selection.
        break;
      }
  return false;
}

// Only the integer consumer is accepted here: nonfinite inputs are poison
// at fptosi. For finite f32 x, double(x)+0.5 is normal or zero; cancellation
// near -0.5 has a smallest nonzero spacing of 2^-25, far above double
// denormals. Thus this exact half-up idiom needs no input-FTZ request for its
// FLOOR.
bool isWidenedHalfUpFloor(const CallInst &CI) {
  if (!CI.hasOneUse())
    return false;
  const auto *Int = dyn_cast<FPToSIInst>(*CI.user_begin());
  if (!Int || !Int->getType()->isIntegerTy(32))
    return false;
  const auto *Sum = dyn_cast<BinaryOperator>(CI.getArgOperand(0));
  if (!Sum || Sum->getOpcode() != Instruction::FAdd)
    return false;
  const auto *Half = dyn_cast<ConstantFP>(Sum->getOperand(1));
  const auto *Wide = dyn_cast<FPExtInst>(Sum->getOperand(0));
  if (!Half) {
    Half = dyn_cast<ConstantFP>(Sum->getOperand(0));
    Wide = dyn_cast<FPExtInst>(Sum->getOperand(1));
  }
  return Half && Half->getValueAPF().isExactlyValue(0.5) && Wide &&
         Wide->getSrcTy()->isFloatTy() && Wide->getDestTy()->isDoubleTy();
}

/// The conversions the catalogue has a *working* half row for: float <-> half
/// (`v_fcvt_f16_f32` / `v_fcvt_f32_f16`, both measured 2026-10-09).  Half
/// arithmetic does not exist in the catalogue at all.
bool isModelledHalfCast(const CastInst &CI) {
  Type *Src = CI.getSrcTy();
  Type *Dst = CI.getDestTy();
  switch (CI.getOpcode()) {
  case Instruction::FPTrunc:
    return Src->isFloatTy() && Dst->isHalfTy();
  case Instruction::FPExt:
    return Src->isHalfTy() && Dst->isFloatTy();
  default:
    return false;
  }
}

/// Native 16-bit integer/half rows are empty on the tested LG200. Generic
/// casts can instead use i32/f32 conversions and exact widening at one end.
bool isHalfIntegerCast(const CastInst &CI) {
  Type *Src = CI.getSrcTy();
  Type *Dst = CI.getDestTy();
  switch (CI.getOpcode()) {
  case Instruction::SIToFP:
  case Instruction::UIToFP:
    return Src->isIntegerTy(16) && Dst->isHalfTy();
  case Instruction::FPToSI:
  case Instruction::FPToUI:
    return Src->isHalfTy() && Dst->isIntegerTy(16);
  default:
    return false;
  }
}

/// True if the instruction only moves f16 bit patterns.  A half value lives in
/// the low 16 bits of a 32-bit vector register, so every move is a 32-bit
/// register move and needs nothing from the catalogue; the *operations* are
/// what the ISA rows would have to cover.  Comparisons are handled by the
/// classifier below (they produce i1 and are judged by their use).
bool isModelledF16Use(const Instruction &I) {
  if (isNativeConstantCompare(I))
    return true;
  if (isa<BitCastInst>(I) || isa<LoadInst>(I) || isa<StoreInst>(I) ||
      isa<PHINode>(I) || isa<ReturnInst>(I) || isa<FreezeInst>(I))
    return true;
  if (const auto *CI = dyn_cast<CastInst>(&I))
    if (isModelledHalfCast(*CI))
      return true;
  if (isa<FCmpInst>(I))
    return true;
  // An explicit rounding intrinsic has different semantics from ordinary
  // fptrunc. Admit only the finite f32 -> half RTZ form implemented by the
  // packer; NaN payloads and other rounding modes remain unsupported.
  if (const auto *CI = dyn_cast<CallInst>(&I)) {
    if (CI->getCalledFunction() &&
        CI->getCalledFunction()->getIntrinsicID() == Intrinsic::fptrunc_round &&
        CI->getType()->isHalfTy() &&
        CI->getArgOperand(0)->getType()->isFloatTy() && CI->hasNoNaNs() &&
        CI->hasNoInfs()) {
      if (auto *MD = dyn_cast<MetadataAsValue>(CI->getArgOperand(1)))
        if (auto *Mode = dyn_cast<MDString>(MD->getMetadata()))
          return Mode->getString() == "round.towardzero";
    }
  }
  // Classification has its own single-branch-consumer check below.
  if (const auto *CI = dyn_cast<CallInst>(&I))
    if (CI->getCalledFunction() &&
        CI->getCalledFunction()->getIntrinsicID() == Intrinsic::is_fpclass)
      return true;
  return false;
}

/// True if the instruction only moves i16 bit patterns or is the narrow-value
/// idiom the backend already models.
///
/// A 16-bit value lives in the low half of a 32-bit register, so moving one is
/// a 32-bit register move.  `trunc` into i16 and `sext`/`zext` out of it are
/// modelled too: the existing tests reach them through
/// `trunc i32 -> i16; sext i16 -> i32` and through `load i16` plus a widening
/// cast, and refusing those here would break shapes that already compile.
bool isModelledI16Use(const Instruction &I) {
  if (isNativeConstantCompare(I))
    return true;
  if (isa<BitCastInst>(I) || isa<LoadInst>(I) || isa<StoreInst>(I) ||
      isa<PHINode>(I) || isa<ReturnInst>(I) || isa<FreezeInst>(I))
    return true;
  if (const auto *CI = dyn_cast<CastInst>(&I)) {
    Type *Src = CI->getSrcTy();
    Type *Dst = CI->getDestTy();
    if (Src->isIntegerTy(16) && Dst->isIntegerTy() &&
        Dst->getIntegerBitWidth() > 16)
      return true;
    if (Dst->isIntegerTy(16) && Src->isIntegerTy() &&
        Src->getIntegerBitWidth() > 16)
      return true;
  }
  // Comparisons are judged by `classifyI16Compare` below.
  if (isa<ICmpInst>(I))
    return true;
  // Half-width arithmetic promotes to the 32-bit ALU: the DAG type legalizer
  // widens the operands, runs the i32 row and truncates the result, which is
  // what the ISA can actually do (it has no half-word rows).  Refusing it here
  // left non-power-of-two constant division unexpressible -- `ncols / 96` in
  // the fp32 kernel became a 16-bit mulhi and was rejected, forcing a
  // subtraction loop in the generator to work around a backend gap.
  // Division and remainder are admitted only with a constant divisor: the
  // constant form expands inline to a multiply-high sequence, while a variable
  // divisor has no hardware row and would expand to an unavailable libcall ("no
  // libcall available for sdiv"), so it is named here instead.
  if (auto *BO = dyn_cast<BinaryOperator>(&I)) {
    switch (BO->getOpcode()) {
    case Instruction::UDiv:
    case Instruction::URem:
    case Instruction::SDiv:
    case Instruction::SRem:
      return isa<ConstantInt>(BO->getOperand(1));
    default:
      return true;
    }
  }
  if (isa<SelectInst>(I))
    return true;
  return false;
}

/// True if the instruction produces or consumes an i16 value.
bool touchesI16(const Instruction &I) {
  if (I.getType()->isIntegerTy(16))
    return true;
  for (const Use &Op : I.operands())
    if (Op->getType()->isIntegerTy(16))
      return true;
  return false;
}

/// True if the instruction produces or consumes an f16 value.
bool touchesF16(const Instruction &I) {
  if (I.getType()->isHalfTy())
    return true;
  for (const Use &Op : I.operands())
    if (Op->getType()->isHalfTy())
      return true;
  return false;
}

/// True if the instruction produces or consumes an f64 value.
bool touchesF64(const Instruction &I) {
  if (I.getType()->isDoubleTy())
    return true;
  for (const Use &Op : I.operands())
    if (Op->getType()->isDoubleTy())
      return true;
  return false;
}

/// How a floating-point comparison is modelled: as a branch (and, for f32, a
/// select) condition, or not at all.
///
/// Every predicate of the ISA's floating-point compare family has a row at both
/// widths, the ordered/unordered ones included, and the readings this rests on
/// are measured on the target (see `fcmpRowsForCC` in the selector and the KCD
/// rows under `test/Phase2/`).  No fast-math flag is needed to choose a row:
/// `fcmp olt` and `fcmp nnan olt` select the same `v_cmp_lt_f32`, and `fcmp
/// ult` selects `v_cmp_nge_f32`, which is what "unordered or less" means.
///
/// The limit that remains is the *consumer*: the compare's per-lane mask can be
/// handed to `czb` or, for f32, to `v_select_b32`, but there is no way to turn
/// the i1 back into a 0/1 integer value (a `zext` would need an i1
/// materialisation this backend does not have).  f64 additionally has no value
/// select row at all -- `v_select_b32` is the only select in the catalogue --
/// so an f64 comparison is modelled as a branch condition only.
enum class F32Compare {
  Modelled,      // used directly as a branch (or, for f32, select) condition
  NotACondition, // f32: the i1 is used for something else
  WideNotACondition, // f64/f16: anything but a branch condition
};

F32Compare classifyF32Compare(const Instruction &I) {
  const auto *FC = dyn_cast<FCmpInst>(&I);
  if (!FC || !FC->getType()->isIntegerTy(1))
    return F32Compare::Modelled;
  Type *OpTy = FC->getOperand(0)->getType();
  const bool IsWide = OpTy->isDoubleTy() || OpTy->isHalfTy();
  if (!OpTy->isFloatTy() && !IsWide)
    return F32Compare::Modelled; // some other type is another rule's business.
  if (!FC->hasOneUse())
    return IsWide ? F32Compare::WideNotACondition : F32Compare::NotACondition;
  const Instruction *User = dyn_cast<Instruction>(*FC->user_begin());
  if (const auto *BI = dyn_cast_or_null<BranchInst>(User)) {
    if (BI->isConditional() && BI->getCondition() == FC)
      return F32Compare::Modelled;
    return IsWide ? F32Compare::WideNotACondition : F32Compare::NotACondition;
  }
  if (IsWide)
    return F32Compare::WideNotACondition;
  // A `select` condition is the same shape: the compare's per-lane mask feeds
  // the value select instead of `czb`.  Anything else (a `zext`, an `and`, a
  // phi) is still refused by name.
  if (const auto *SI = dyn_cast_or_null<SelectInst>(User))
    if (SI->getCondition() == FC)
      return F32Compare::Modelled;
  return F32Compare::NotACondition;
}

/// An i16 comparison can directly drive a branch or a 32-bit value select.
/// The rows read the value from the low half of a 32-bit register (the signed
/// rows sign-extend it, the unsigned rows mask to it); the per-lane mask can
/// drive `czb` or `v_select_b32`; neither consumer needs an i1 register.
enum class I16Compare {
  Modelled,      // branch/select, or equality zext directly to i32
  NotACondition, // the i1 is used for something else
};

I16Compare classifyI16Compare(const Instruction &I) {
  const auto *IC = dyn_cast<ICmpInst>(&I);
  if (!IC || !IC->getType()->isIntegerTy(1))
    return I16Compare::Modelled;
  if (!IC->getOperand(0)->getType()->isIntegerTy(16))
    return I16Compare::Modelled; // other widths are other rules' business.
  if (!IC->hasOneUse())
    return I16Compare::NotACondition;
  const Instruction *User = dyn_cast<Instruction>(*IC->user_begin());
  if (const auto *BI = dyn_cast_or_null<BranchInst>(User))
    if (BI->isConditional() && BI->getCondition() == IC)
      return I16Compare::Modelled;
  // Only direct equality/inequality zext-to-i32 has a Boolean materializer.
  // Keep other predicates and other i1 consumers behind the existing gate.
  if (const auto *Ext = dyn_cast_or_null<ZExtInst>(User))
    if (Ext->getDestTy()->isIntegerTy(32) && IC->isEquality())
      return I16Compare::Modelled;
  if (const auto *SI = dyn_cast_or_null<SelectInst>(User))
    if (SI->getCondition() == IC &&
        (SI->getType()->isIntegerTy(32) || SI->getType()->isFloatTy()))
      return I16Compare::Modelled;
  return I16Compare::NotACondition;
}

/// An `llvm.is.fpclass` call directly drives a branch on f16/f32/f64.
/// The matching `v_cmpclass` row reads the value in its native width;
/// the class mask is materialised into a scalar with
/// `s_mov_imm_b32` (the intrinsic's mask operand is `immarg`, so it is always a
/// constant), and the per-lane result is only ever consumed by the branch
/// idiom -- there is no way to turn it back into an i1 value.
enum class FpClassTest {
  Modelled,         // f16/f32/f64 value, used directly as a branch condition
  NotABranch,       // the i1 is used for something else
  NotSupportedType, // the tested value is not f16/f32/f64
};

FpClassTest classifyFpClass(const Instruction &I) {
  const auto *CI = dyn_cast<CallInst>(&I);
  if (!CI || !CI->getCalledFunction())
    return FpClassTest::Modelled;
  if (CI->getCalledFunction()->getIntrinsicID() != Intrinsic::is_fpclass)
    return FpClassTest::Modelled;
  if (CI->arg_size() != 2 || (!CI->getArgOperand(0)->getType()->isFloatTy() &&
                              !CI->getArgOperand(0)->getType()->isHalfTy() &&
                              !CI->getArgOperand(0)->getType()->isDoubleTy()))
    return FpClassTest::NotSupportedType;
  if (!CI->hasOneUse())
    return FpClassTest::NotABranch;
  const auto *BI = dyn_cast<BranchInst>(*CI->user_begin());
  if (!BI || !BI->isConditional() || BI->getCondition() != CI)
    return FpClassTest::NotABranch;
  return FpClassTest::Modelled;
}

/// Names that a call site may spell but that this target cannot satisfy.
///
/// Every one of these reached `llvm_unreachable("Not Implemented")` inside
/// SelectionDAG's call lowering: the generic libcall table asks the target
/// whether it has an entry, the target answers with nothing, and the compiler
/// aborts.  The diagnostic has to be issued here, from IR, because by the time
/// the call reaches instruction selection the original name is gone -- it has
/// been rewritten to the libcall form (`ftan`) that has no mapping either.
///
/// Keeping the list literal (rather than asking the target's libcall table) is
/// deliberate: an added libcall entry must come with an entry here or a test,
/// so this gate cannot silently widen as the table grows.
static const StringSet<> &refusedLibcallNames() {
  static const StringSet<> Names = {
      // Plain C names the front end emits for libm calls.
      "sqrtf",
      "sqrt",
      "sinf",
      "sin",
      "cosf",
      "cos",
      "tanf",
      "tan",
      "expf",
      "exp",
      "exp2f",
      "exp2",
      "logf",
      "log",
      "log2f",
      "log2",
      "powf",
      "pow",
      "fabsf",
      "fabs",
      "floorf",
      "floor",
      "ceilf",
      "ceil",
      "truncf",
      "trunc",
      "roundf",
      "round",
      "rintf",
      "rint",
      "fmaf",
      "fma",
      "fminf",
      "fmin",
      "fmaxf",
      "fmax",
      "copysignf",
      "copysign",
      "ldexpf",
      "ldexp",
      "frexpf",
      "frexp",
      "modff",
      "modf",
      "nanf",
      "nan",
      // The libcall spellings SelectionDAG substitutes for the same operations
      // when they arrive as intrinsics instead of calls.
      "fsqrt",
      "fsin",
      "fcos",
      "ftan",
      "fexp",
      "fexp2",
      "flog",
      "flog2",
      "flog10",
      "fpow",
      "ffloor",
      "fceil",
      "ftrunc",
      "fround",
      "frint",
      "froundeven",
      "frem",
      "fmod",
      "fma",
      "fcopysign",
      "fminnum",
      "fmaxnum",
      // Integer libcalls this target has no sequence for.
      "memcpy",
      "memmove",
      "memset",
      "bcmp",
      "stpcpy",
  };
  return Names;
}

/// Intrinsics with a lowering in this backend, and the ones deliberately left
/// to a later rule (f16/f64/i16 legality, the atomic contract, and the OpenCL
/// geometry intrinsics that the OpenCL lowering rewrites before this pass).
///
/// This is an allow list on purpose, and it matches on the declared name rather
/// than the enum so that the overload suffix is part of the pattern: every row
/// below is written with a trailing dot, which means "this operation at any
/// overload".  An intrinsic that is not listed and is not owned by one of the
/// later rules has no row and no libcall, so it reached
/// `llvm_unreachable("Not Implemented")` in the legalizer.  Adding a lowering
/// therefore requires adding the intrinsic here, which turns the omission into
/// a named diagnostic instead of an abort.
static bool isModelledIntrinsicName(StringRef Name) {
  // The backend's own intrinsic namespace.
  if (Name.starts_with("llvm.lggpu."))
    return true;
  static const char *const Modelled[] = {
      // Floating point: lowered by the selector or by LowerOperation.
      "llvm.fabs.",
      "llvm.fma.",
      "llvm.fmuladd.",
      "llvm.minnum.",
      "llvm.maxnum.",
      "llvm.floor.",
      "llvm.ceil.",
      "llvm.trunc.",
      "llvm.roundeven.",
      "llvm.sqrt.",
      "llvm.fptrunc.round.",
      "llvm.is.fpclass.",
      "llvm.frexp.",
      "llvm.ldexp.",
      "llvm.copysign.",
      "llvm.canonicalize.",
      // Approximate-only rows.  The selector refuses these without
      // `approximate-funcs` (LGGPUISelDAGToDAG.cpp), so an exact request has to
      // pass this gate and be refused there, by the selector's own
      // "Cannot select" -- which is what the unsupported corpus asserts.  Do
      // not move them here to a name that the expected diagnostic does not
      // contain.
      "llvm.exp2.",
      "llvm.log2.",
      // Integer: min/max/abs, bit counting, funnel shifts, byte reversal.
      "llvm.smin.",
      "llvm.smax.",
      "llvm.umin.",
      "llvm.umax.",
      "llvm.abs.",
      "llvm.ctlz.",
      "llvm.cttz.",
      "llvm.ctpop.",
      "llvm.fshl.",
      "llvm.fshr.",
      "llvm.bitreverse.",
      "llvm.bswap.",
      "llvm.sadd.sat.",
      "llvm.uadd.sat.",
      "llvm.ssub.sat.",
      "llvm.usub.sat.",
      // Structural intrinsics: consumed by IR preparation or by the operand
      // rules below, never by the call lowering.
      "llvm.memcpy",
      "llvm.memmove",
      "llvm.memset",
      "llvm.lifetime",
      "llvm.assume",
      "llvm.prefetch",
      "llvm.experimental.noalias",
      "llvm.experimental.lifetime",
      "llvm.invariant",
      "llvm.donothing",
      "llvm.stacksave",
      "llvm.stackrestore",
      "llvm.var.annotation",
      "llvm.ptr.annotation",
      "llvm.annotation",
      "llvm.objectsize",
      "llvm.threadlocal.address",
      "llvm.trap",
      "llvm.debugtrap",
      "llvm.expect",
      "llvm.sideeffect",
      "llvm.load.relative",
  };
  for (const char *Prefix : Modelled)
    if (Name.starts_with(Prefix))
      return true;
  return false;
}

class LGGPUUnmodelledCheck final : public FunctionPass {
public:
  static char ID;
  LGGPUUnmodelledCheck() : FunctionPass(ID) {}

  [[noreturn]] static void fail(const Instruction &I, const Function &F,
                                const Twine &What) {
    std::string Msg;
    raw_string_ostream OS(Msg);
    OS << What;
    // Name the operation, and for a call name the callee: "call" alone says
    // nothing about which intrinsic was refused.  An indirect call has no
    // callee function to name -- dereferencing getCalledFunction() there was a
    // null dereference (SIGSEGV) rather than a diagnostic, so say "indirect"
    // and leave the operand to the caller's message.
    if (const auto *CI = dyn_cast<CallInst>(&I))
      if (const Function *Callee = CI->getCalledFunction())
        OS << "call to " << Callee->getName();
      else
        OS << "indirect call";
    // Name the predicate, not just the opcode: `icmp` alone does not say which
    // of the ten integer relations was refused, and the new 16-bit rule refuses
    // exactly the uses a wrong predicate would make look modelled.
    else if (const auto *Cmp = dyn_cast<CmpInst>(&I))
      OS << (isa<FCmpInst>(I) ? "fcmp " : "icmp ")
         << CmpInst::getPredicateName(Cmp->getPredicate());
    else
      OS << I.getOpcodeName();
    OS << " (in @" << F.getName() << ")";
    OS.flush();
    // StringRef (not Twine) so the overload is not ambiguous; Msg outlives the
    // call because report_fatal_error never returns.
    report_fatal_error(StringRef(Msg), /*GenCrashDiag=*/false);
  }

  bool runOnFunction(Function &F) override {
    SmallVector<CastInst *, 8> HalfIntegerCasts;
    for (Instruction &I : instructions(F))
      if (auto *CI = dyn_cast<CastInst>(&I))
        if (isHalfIntegerCast(*CI))
          HalfIntegerCasts.push_back(CI);
    for (CastInst *CI : HalfIntegerCasts) {
      // Every i16/u16 and finite binary16 value is exactly representable in
      // f32. Thus the first stage loses no precision: integer->half rounds
      // only once, and half->integer preserves truncation toward zero.
      // LLVM's out-of-range FPToInt poison remains outside the contract.
      IRBuilder<> B(CI);
      Value *Input = CI->getOperand(0);
      Value *Result;
      if (CI->getSrcTy()->isIntegerTy(16)) {
        bool Signed = CI->getOpcode() == Instruction::SIToFP;
        Value *Wide = Signed ? B.CreateSExt(Input, B.getInt32Ty())
                             : B.CreateZExt(Input, B.getInt32Ty());
        Value *Float = Signed ? B.CreateSIToFP(Wide, B.getFloatTy())
                              : B.CreateUIToFP(Wide, B.getFloatTy());
        Result = B.CreateFPTrunc(Float, B.getHalfTy());
      } else {
        Value *Float = B.CreateFPExt(Input, B.getFloatTy());
        Value *Wide = CI->getOpcode() == Instruction::FPToSI
                          ? B.CreateFPToSI(Float, B.getInt32Ty())
                          : B.CreateFPToUI(Float, B.getInt32Ty());
        Result = B.CreateTrunc(Wide, B.getInt16Ty());
      }
      CI->replaceAllUsesWith(Result);
      CI->eraseFromParent();
    }
    for (Instruction &I : instructions(F)) {
      // A call is only representable when its callee has a modelling path: a
      // declaration the OpenCL lowering or the intrinsic selector owns.  There
      // is no call row in the catalogue, no indirect-branch row, no argument
      // area and no way to reserve stack for a variadic tail, so every other
      // call shape ended in `llvm_unreachable("Not Implemented")` inside
      // TargetLowering::LowerCallTo -- an abort with a stack dump, which says
      // nothing about which construct in the source was refused.
      //
      // This gate has to run on the call site, not on the callee: a recursive
      // function is well-formed until something calls it, and the call is what
      // phase 2 cannot lower.  Likewise a variadic *call site* is refused even
      // when the body itself would have compiled.
      //
      // The intrinsic namespaces are exempt from the *call-site* rules: an
      // llvm.* call is lowered by an operation row or expanded by a legalizer,
      // never by the call lowering, so the argument-area and callee-body rules
      // do not apply to it.  Its refusal is the separate allow-list rule below,
      // which names the operation instead of the call.
      if (const auto *Call = dyn_cast<CallBase>(&I)) {
        // A memory intrinsic whose constant length exceeds the inline
        // expansion limit falls back to a libcall.  In address space 1 that
        // fallback is not just unimplemented, it is unreachable: SelectionDAG
        // aborts with `cannot lower memory intrinsic in address space 1`
        // (SelectionDAG.cpp checkAddrSpaceIsValidForLibcall) before any target
        // hook is consulted.  Short lengths expand to load/store sequences and
        // compile, which is why this only showed up for larger copies.
        //
        // Limit the length here rather than raising MaxStoresPerMemcpy: the
        // inlined form is unrolled loads and stores, so a large copy would
        // compile into a kernel-sized instruction stream with no loop.
        //
        // The boundary is measured, not guessed.  Two different code paths meet
        // in the 9..64 range:
        //   <= 8 bytes   expanded to load/store pairs, compiles
        //    9..64 bytes no expansion (too many stores for the default limit
        //                of eight), and no loop form either: falls to the
        //                unavailable libcall and aborts
        //   >= 65 bytes  expanded to a loop, compiles
        // So the refusal covers exactly the lengths that would abort, and the
        // two compiling ranges are left alone.  Rejecting everything above 8
        // would also refuse the long copies that already work.
        if (auto *MI = dyn_cast<MemIntrinsic>(&I)) {
          const auto *Len = dyn_cast<ConstantInt>(MI->getLength());
          if (Len && Len->getZExtValue() > 8 && Len->getZExtValue() < 65)
            fail(I, F,
                 "phase 2 has no lowering for a memory intrinsic of this "
                 "length (9..64 bytes); use at most 8 bytes or at least 65: ");
        }
        const Function *Callee = Call->getCalledFunction();
        if (Call->isIndirectCall())
          fail(I, F, "phase 2 has no indirect call, the callee is a value: ");
        if (!Callee) {
          // A call site whose callee is neither a function nor an indirect
          // value has no lowering either; do not fall through to the operand
          // rules, which assume a named callee.
        } else if (!Callee->getName().starts_with("llvm.")) {
          if (Callee->isVarArg())
            fail(I, F, "phase 2 has no variadic argument area: ");
          if (refusedLibcallNames().count(Callee->getName()))
            fail(I, F, "phase 2 has no libcall for this name: ");
          if (!Callee->isDeclaration())
            fail(I, F,
                 "phase 2 has no call row, this call needs a callee body: ");
        }
      }
      // An i1 return value has no register: the return convention assigns a
      // whole register to every modelled return type, and i1's home is a
      // predicate.  Unmodelled, it aborted inside CCState::AnalyzeReturn as
      // `LLVM ERROR: unable to allocate function return #0`, which names no
      // construct from the source.  Say what to write instead.
      if (const auto *RI = dyn_cast<ReturnInst>(&I))
        if (const Value *RV = RI->getReturnValue())
          if (RV->getType()->isIntegerTy(1))
            fail(I, F,
                 "phase 2 has no i1 return value; zero-extend it to i32 at the "
                 "caller: ");
      if (const auto *IB = dyn_cast<IndirectBrInst>(&I)) {
        const BlockAddress *BA = getLGGPUIndirectBlockAddress(IB->getAddress());
        bool Listed = false;
        if (BA && BA->getFunction() == &F)
          for (unsigned Index = 0; Index != IB->getNumDestinations(); ++Index)
            Listed |= IB->getDestination(Index) == BA->getBasicBlock();
        if (!Listed)
          fail(I, F,
               "indirectbr requires an explicitly uniform local blockaddress "
               "target: ");
      }
      // This i64 condition/value-select shape has no validated lowering.
      // Native scalar64 equality also retained a seeded ordinary destination
      // with two independent nonzero source pairs. Reject this mask request
      // explicitly instead of falling into an unrelated Cannot select abort.
      // Ordinary i64 zext booleans and branch consumers keep their own paths.
      if (const auto *Select = dyn_cast<SelectInst>(&I))
        if (Select->getType()->isIntegerTy(32))
          if (const auto *Compare = dyn_cast<ICmpInst>(Select->getCondition()))
            if (Compare->getOperand(0)->getType()->isIntegerTy(64) &&
                !(isa<Constant>(Compare->getOperand(0)) &&
                  isa<Constant>(Compare->getOperand(1)))) {
              const auto *True = dyn_cast<ConstantInt>(Select->getTrueValue());
              const auto *False =
                  dyn_cast<ConstantInt>(Select->getFalseValue());
              if (True && True->getZExtValue() == 0xffff && False &&
                  False->isZero())
                fail(I, F, "i64 comparison mask select is not modelled: ");
            }
      if (const auto *Call = dyn_cast<CallInst>(&I))
        if (const Function *Callee = Call->getCalledFunction())
          if (Callee->getIntrinsicID() == Intrinsic::lggpu_extract_sgpr_word) {
            const auto *Index = dyn_cast<CallInst>(Call->getArgOperand(1));
            if (!isa<ConstantInt>(Call->getArgOperand(0)) || !Index ||
                Index->getParent() != Call->getParent() ||
                !Index->getCalledFunction() ||
                Index->getCalledFunction()->getIntrinsicID() !=
                    Intrinsic::lggpu_read_first_lane)
              fail(I, F,
                   "SGPR word extraction requires a literal pair and "
                   "same-block first-lane index: ");
          }
      if (const auto *Call = dyn_cast<CallInst>(&I))
        if (const Function *Callee = Call->getCalledFunction())
          if (Callee->getIntrinsicID() == Intrinsic::lggpu_legacy_eq_imm_i32) {
            const auto *Data = dyn_cast<CallInst>(Call->getArgOperand(0));
            if (!Data || Data->getParent() != Call->getParent() ||
                !Data->getCalledFunction() ||
                Data->getCalledFunction()->getIntrinsicID() !=
                    Intrinsic::lggpu_read_first_lane)
              fail(I, F,
                   "legacy immediate equality requires same-block first-lane "
                   "data: ");
          }
      if (const auto *Call = dyn_cast<CallInst>(&I))
        if (const Function *Callee = Call->getCalledFunction())
          if (Callee->getIntrinsicID() == Intrinsic::lggpu_legacy_ne_i32)
            for (const Use &Operand : Call->args()) {
              const auto *Data = dyn_cast<CallInst>(Operand.get());
              if (!Data || Data->getParent() != Call->getParent() ||
                  !Data->getCalledFunction() ||
                  Data->getCalledFunction()->getIntrinsicID() !=
                      Intrinsic::lggpu_read_first_lane)
                fail(I, F,
                     "legacy inequality requires same-block first-lane "
                     "operands: ");
            }
      if (const auto *Call = dyn_cast<CallInst>(&I))
        if (const Function *Callee = Call->getCalledFunction())
          if (Callee->getIntrinsicID() == Intrinsic::lggpu_atomic_sm_rsub_i32)
            fail(I, F,
                 "unmodelled LGGPU intrinsic (SM RSUB expansion requires "
                 "lggpu-single-active-lane): ");
      // Unknown target operations fail by name rather than becoming a
      // library call. Register each supported intrinsic explicitly here.
      if (const auto *CI = dyn_cast<CallInst>(&I))
        if (const Function *Callee = CI->getCalledFunction())
          if (Callee->getName().starts_with("llvm.lggpu.") &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_sm_cmpswap_i64 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_sm_cmpswap_i32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_atomic_sm_and_i32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_atomic_sm_or_i32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_atomic_sm_xor_i32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_atomic_sm_swap_i32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_atomic_sm_smin_i32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_atomic_sm_smax_i32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_atomic_sm_umin_i32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_atomic_sm_umax_i32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_atomic_sm_inc_i32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_atomic_sm_dec_i32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_atomic_sm_sub_i32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_atomic_sm_and_i64 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_atomic_sm_or_i64 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_atomic_sm_xor_i64 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_atomic_sm_swap_i64 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_atomic_sm_smin_i64 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_atomic_sm_smax_i64 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_atomic_sm_umin_i64 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_atomic_sm_umax_i64 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_atomic_sm_inc_i64 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_atomic_sm_dec_i64 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_atomic_sm_sub_i64 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_atomic_sm_add_i64 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_atomic_sm_add_i32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_load_sm_i64 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_perm_sm_i32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_bperm_sm_i32 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_load_sm_swizzle_i64 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_store_sm_swizzle_i64 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_store_sm_i64 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_load_sm_u8 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_load_sm_i8 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_load_sm_u16 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_load_sm_i16 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_store_sm_i8 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_store_sm_i16 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_load_sm_i32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_load_sm_matrix_x1 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_load_sm_matrix_x2 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_load_sm_matrix_x4 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_store_sm_i32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_copy_sm_from_global &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_copy_sm_to_global &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_subb_imm_i32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_subbrev_imm_i32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_load_buffer_u8 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_load_buffer_i8 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_load_buffer_u16 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_load_buffer_i16 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_store_buffer_b8 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_store_buffer_b16 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_add_i64 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_inc_i64 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_dec_i64 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_sub_i64 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_smin_i64 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_smax_i64 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_umin_i64 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_umax_i64 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_swap_i64 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_and_i64 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_or_i64 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_xor_i64 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_buffer_descriptor64 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_buffer_descriptor_row &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_load_scalar_flat_w8 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_load_scalar_flat_w16 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_load_scalar_buffer_w8 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_load_scalar_buffer_w16 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_load_scalar_buffer_w4 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_load_scalar_buffer_w1 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_load_scalar_buffer_w2 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_load_scalar_flat_w4 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_load_scalar_flat_w1 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_load_scalar_flat_w2 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_cmpswap_i64 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_cmpswap_i32 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_add_i32 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_inc_i32 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_dec_i32 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_sub_i32 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_smin_i32 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_smax_i32 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_umin_i32 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_umax_i32 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_swap_i32 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_and_i32 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_or_i32 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_atomic_buffer_xor_i32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_store_buffer_b128 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_store_buffer_b96 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_store_buffer_b64 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_store_buffer_b32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_load_buffer_b64 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_load_buffer_b32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_getreg &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_getsgpr &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_load_buffer_fmtdesc_c1 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_buffer_descriptor16 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_load_buffer_b96 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_load_buffer_b128 &&
              // Immediate-offset forms: same rows as the offset-zero loads
              // above, with the byte offset going into the instruction's $uo12
              // field.
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_load_buffer_b128_off &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_load_buffer_b128_off_idx &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_load_buffer_b64_off &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_load_buffer_b32_off &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_store_buffer_fmtdesc_c1 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_store_buffer_fmtdesc_c2 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_store_buffer_fmtdesc_c3 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_store_buffer_fmtdesc_c4 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_buffer_descriptor_f32 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_load_buffer_fmtdesc_c2 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_load_buffer_fmtdesc_c3 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_load_buffer_fmtdesc_c4 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_buffer_descriptor &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_read_lane_zero &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_broadcast_zero &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_read_first_lane_i64 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_read_first_lane &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_pack_i64 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_legacy_ne_i32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_legacy_eq_imm_i32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_extract_sgpr_word &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_thread_id &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_workitem_id &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_opencl_geometry &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_opencl_kernarg &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_set_exec_mask &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_8816_i8_i8_zero &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_8816_i8_u8_zero &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_8816_u8_i8_zero &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_8816_u8_u8_zero &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_i8_i8_acc &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_i8_u8_acc &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_u8_i8_acc &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_u8_u8_acc &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_acc_zero &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_acc_fill &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_i8_i8_acc_win &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_i8_u8_acc_win &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_u8_i8_acc_win &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_u8_u8_acc_win &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_acc_win_word &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_acc_win2_zero &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_acc_win2_fill &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_i8_i8_acc_win2 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_i8_u8_acc_win2 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_u8_i8_acc_win2 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_u8_u8_acc_win2 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_acc_win2_word &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_acc_win3_zero &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_acc_win3_fill &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_i8_i8_acc_win3 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_u8_u8_acc_win3 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_acc_win3_word &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_acc_win4_zero &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_acc_win4_fill &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_i8_i8_acc_win4 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_u8_u8_acc_win4 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_mma_323216_acc_win4_word &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_barrier &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_opencl_barrier &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_mbcnt &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_getpc &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_nop &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_cmp_constant_i16 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_cmp_constant_u16 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_cmp_constant_i32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_cmp_constant_u32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_cmp_constant_i64 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_cmp_constant_u64 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_cmp_constant_f16 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_cmp_constant_f32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_cmp_constant_f64 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_cmp_constant_imm_i16 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_cmp_constant_imm_u16 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_cmp_constant_imm_i32 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_cmp_constant_imm_u32 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_cmp_constant_imm_f16 &&
              Callee->getIntrinsicID() !=
                  Intrinsic::lggpu_cmp_constant_imm_f32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_quadmask_i32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_wqm_i32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_sin_turns_f32 &&
              // Three-input max/min: modelled rows (V_MAX3_F32 / V_MIN3_F32).
              // The row flushes denormal candidates to signed zero, which is
              // why only the explicit intrinsic is admitted -- see the
              // declaration comment.
              Callee->getIntrinsicID() != Intrinsic::lggpu_max3_f32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_min3_f32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_med3_f32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_cos_turns_f32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_cubema_f32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_cubeface_f32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_cubes_f32 &&
              Callee->getIntrinsicID() != Intrinsic::lggpu_cubet_f32)
            fail(I, F, "unmodelled LGGPU intrinsic: ");

      // KCD proves only repeated-word A/B windows with C=A. A mixed-word
      // probe disagreed with the proposed contiguous 16-byte dot reference;
      // accepting arbitrary vectors would therefore promise unproved results.
      if (const auto *Call = dyn_cast<CallInst>(&I))
        if (const Function *Callee = Call->getCalledFunction()) {
          const auto ID = Callee->getIntrinsicID();
          if (ID == Intrinsic::lggpu_buffer_descriptor_f32) {
            const auto *Count = dyn_cast<ConstantInt>(Call->getArgOperand(1));
            if (!Count || Count->getZExtValue() < 1 ||
                Count->getZExtValue() > 4)
              fail(I, F,
                   "float buffer descriptor requires constant channels 1..4: ");
          }
          unsigned Components = 0;
          switch (ID) {
          case Intrinsic::lggpu_store_buffer_fmtdesc_c1:
            Components = 1;
            break;
          case Intrinsic::lggpu_load_buffer_fmtdesc_c2:
          case Intrinsic::lggpu_store_buffer_fmtdesc_c2:
            Components = 2;
            break;
          case Intrinsic::lggpu_load_buffer_fmtdesc_c3:
          case Intrinsic::lggpu_store_buffer_fmtdesc_c3:
            Components = 3;
            break;
          case Intrinsic::lggpu_load_buffer_fmtdesc_c4:
          case Intrinsic::lggpu_store_buffer_fmtdesc_c4:
            Components = 4;
            break;
          default:
            break;
          }
          if (Components) {
            const auto *Descriptor = dyn_cast<CallInst>(Call->getArgOperand(0));
            const Function *Producer =
                Descriptor ? Descriptor->getCalledFunction() : nullptr;
            const auto *Count =
                Descriptor && Descriptor->arg_size() == 2
                    ? dyn_cast<ConstantInt>(Descriptor->getArgOperand(1))
                    : nullptr;
            if (!Producer ||
                Producer->getIntrinsicID() !=
                    Intrinsic::lggpu_buffer_descriptor_f32 ||
                !Count || Count->getZExtValue() != Components)
              fail(I, F,
                   "formatted buffer operation requires matching "
                   "descriptor.f32 channels: ");
          }
          if (ID == Intrinsic::lggpu_mma_323216_i8_i8_acc ||
              ID == Intrinsic::lggpu_mma_323216_i8_u8_acc ||
              ID == Intrinsic::lggpu_mma_323216_u8_i8_acc ||
              ID == Intrinsic::lggpu_mma_323216_u8_u8_acc) {
            const auto *A = dyn_cast<Constant>(Call->getArgOperand(0));
            const auto *B = dyn_cast<Constant>(Call->getArgOperand(1));
            if (!A || !B || !isa_and_nonnull<ConstantInt>(A->getSplatValue()) ||
                !isa_and_nonnull<ConstantInt>(B->getSplatValue()) ||
                Call->getArgOperand(2) != A)
              fail(I, F,
                   "MMA323216 requires constant repeated-word A/B and C=A: ");
          }
          if (ID == Intrinsic::lggpu_mma_323216_i8_i8_acc_win ||
              ID == Intrinsic::lggpu_mma_323216_i8_u8_acc_win ||
              ID == Intrinsic::lggpu_mma_323216_u8_i8_acc_win ||
              ID == Intrinsic::lggpu_mma_323216_u8_u8_acc_win ||
              ID == Intrinsic::lggpu_mma_323216_i8_i8_acc_win2 ||
              ID == Intrinsic::lggpu_mma_323216_i8_u8_acc_win2 ||
              ID == Intrinsic::lggpu_mma_323216_u8_i8_acc_win2 ||
              ID == Intrinsic::lggpu_mma_323216_u8_u8_acc_win2 ||
              ID == Intrinsic::lggpu_mma_323216_i8_i8_acc_win3 ||
              ID == Intrinsic::lggpu_mma_323216_u8_u8_acc_win3 ||
              ID == Intrinsic::lggpu_mma_323216_i8_i8_acc_win4 ||
              ID == Intrinsic::lggpu_mma_323216_u8_u8_acc_win4) {
            // Mixed-word A/B is admitted here: the window mapping was measured
            // on 2026-11-13 (A word j, B word k lands in window words 8j+2k and
            // 8j+2k+1, same value in both, value = quad sum of the byte
            // products; four out-of-sample predictions exact --
            // work/bench/model/m323216_mixed_word_layout_measured.txt).  That
            // is the same index rule established for the 8816 rows.  What is
            // still uncharacterised is the C operand, which this form does not
            // take, and a run-time (non-constant) window, which stays behind
            // the measurement switch.
            const auto *A = dyn_cast<Constant>(Call->getArgOperand(0));
            const auto *B = dyn_cast<Constant>(Call->getArgOperand(1));
            if (!A || !B) {
              if (AllowDynamicMmaWindow ||
                  std::getenv("LGGPU_ALLOW_DYNAMIC_MMA_WINDOW") != nullptr)
                WithColor::warning()
                    << "lggpu-allow-dynamic-mma-window: unverified dynamic A/B "
                       "window admitted; no CPU-checked reference covers the "
                       "result (measurement only)\n";
              else
                fail(I, F, "MMA323216 window form requires constant A/B: ");
            }
          }
        }

      // Native three/four-word memory rows require 16-byte alignment, while
      // align 4/8 accesses are split into b32/b64 rows by LGGPUWideLoad.
      // Refuse sub-word (<4) alignment before legalization can try to use an
      // unsupported stack temporary for the vector payload.
      Type *MemoryType = nullptr;
      unsigned MemoryAlignment = 0;
      if (const auto *Load = dyn_cast<LoadInst>(&I)) {
        MemoryType = Load->getType();
        MemoryAlignment = Load->getAlign().value();
      } else if (const auto *Store = dyn_cast<StoreInst>(&I)) {
        MemoryType = Store->getValueOperand()->getType();
        MemoryAlignment = Store->getAlign().value();
      }
      if (const auto *Vector = dyn_cast_or_null<FixedVectorType>(MemoryType))
        if ((Vector->getElementType()->isIntegerTy(32) ||
             Vector->getElementType()->isFloatTy()) &&
            (Vector->getNumElements() == 3 || Vector->getNumElements() == 4) &&
            MemoryAlignment < 4)
          fail(I, F, "phase 2 wide vector memory requires align >= 4: ");

      if (const auto *CAS = dyn_cast<AtomicCmpXchgInst>(&I)) {
        // The flat compare-swap row is a per-cell atomic, so a system-scope
        // monotonic cmpxchg on global or work-group local memory is exactly
        // what it implements; the singlethread bound came from the legacy
        // path and turned CTS atomic_cmpxchg into a build failure.
        unsigned CASAS = CAS->getPointerAddressSpace();
        const bool NativeCAS = CASAS == 1 || CASAS == 3;
        const bool CASScopeOK =
            CAS->getSyncScopeID() == SyncScope::System
                ? NativeCAS
                : CAS->getSyncScopeID() == SyncScope::SingleThread;
        if ((!CAS->getCompareOperand()->getType()->isIntegerTy(32) &&
             !CAS->getCompareOperand()->getType()->isIntegerTy(64)) ||
            CAS->isWeak() || !CASScopeOK ||
            CAS->getSuccessOrdering() != AtomicOrdering::Monotonic ||
            CAS->getFailureOrdering() != AtomicOrdering::Monotonic)
          fail(I, F,
               "phase 2 models only strong i32/i64 cmpxchg singlethread "
               "monotonic: ");
        for (const User *U : CAS->users()) {
          const auto *Extract = dyn_cast<ExtractValueInst>(U);
          if (!Extract || Extract->getIndices().size() != 1 ||
              Extract->getIndices()[0] != 0)
            fail(I, F,
                 "phase 2 models cmpxchg only with old-value extraction: ");
        }
      }
      if (const auto *Atomic = dyn_cast<AtomicRMWInst>(&I))
        if (!isLGGPUNativeAtomicRMW(*Atomic) &&
            ((Atomic->getOperation() != AtomicRMWInst::Add &&
              Atomic->getOperation() != AtomicRMWInst::Sub &&
              Atomic->getOperation() != AtomicRMWInst::Xor &&
              Atomic->getOperation() != AtomicRMWInst::And &&
              Atomic->getOperation() != AtomicRMWInst::Or &&
              Atomic->getOperation() != AtomicRMWInst::Xchg &&
              Atomic->getOperation() != AtomicRMWInst::Min &&
              Atomic->getOperation() != AtomicRMWInst::Max &&
              Atomic->getOperation() != AtomicRMWInst::UMin &&
              Atomic->getOperation() != AtomicRMWInst::UMax &&
              Atomic->getOperation() != AtomicRMWInst::UIncWrap &&
              Atomic->getOperation() != AtomicRMWInst::UDecWrap) ||
             (!Atomic->getType()->isIntegerTy(32) &&
              !(Atomic->getType()->isIntegerTy(64) &&
                (Atomic->getOperation() == AtomicRMWInst::Add ||
                 Atomic->getOperation() == AtomicRMWInst::Sub ||
                 Atomic->getOperation() == AtomicRMWInst::Xor ||
                 Atomic->getOperation() == AtomicRMWInst::And ||
                 Atomic->getOperation() == AtomicRMWInst::Or ||
                 Atomic->getOperation() == AtomicRMWInst::Xchg ||
                 Atomic->getOperation() == AtomicRMWInst::Min ||
                 Atomic->getOperation() == AtomicRMWInst::Max ||
                 Atomic->getOperation() == AtomicRMWInst::UMin ||
                 Atomic->getOperation() == AtomicRMWInst::UMax ||
                 Atomic->getOperation() == AtomicRMWInst::UIncWrap ||
                 Atomic->getOperation() == AtomicRMWInst::UDecWrap))) ||
             Atomic->getOrdering() != AtomicOrdering::Monotonic ||
             Atomic->getSyncScopeID() != SyncScope::SingleThread))
          fail(I, F,
               "phase 2 models only modelled integer atomicrmw with "
               "singlethread monotonic ordering, or native global/local i32 "
               "system-monotonic RMW: ");
      if (touchesF64(I) && !isModelledF64Use(I))
        fail(I, F, "phase 2 does not model this f64 operation: ");
      // f16 is legal now, so an operation the catalogue has no half row for
      // would otherwise soften into a libcall (`unsupported library call
      // operation`, the abort this pass exists to prevent) or die in the
      // selector; name it here instead.
      if (touchesF16(I) && !isModelledF16Use(I))
        fail(I, F, "phase 2 does not model this f16 operation: ");
      // i16 is legal too, and the catalogue only has compare rows for it, so a
      // half-width integer operation has to fail here by name rather than reach
      // a legalizer that has no row for it.
      if (touchesI16(I) && !isModelledI16Use(I))
        fail(I, F, "phase 2 does not model this i16 operation: ");
      // A variable divisor on any integer width has no hardware row and expands
      // to a libcall this target does not implement, which aborts inside the
      // legalizer
      // ("no libcall available for sdiv").  Name it here instead; a constant
      // divisor is fine and expands inline to a multiply-high sequence.
      if (auto *BO = dyn_cast<BinaryOperator>(&I))
        switch (BO->getOpcode()) {
        case Instruction::UDiv:
        case Instruction::URem:
        case Instruction::SDiv:
        case Instruction::SRem:
          if (!isa<ConstantInt>(BO->getOperand(1)))
            fail(I, F,
                 "phase 2 models only constant-divisor integer division: ");
          break;
        default:
          break;
        }
      // `llvm.fmin`/`llvm.fmax` (minnum/maxnum) suppress a NaN, while the rows
      // this target has propagate it -- they are IEEE minimum/maximum.  minnum
      // also softens to a libcall (`fminf`) that this target cannot lower, so
      // it aborted as "Not Implemented" inside LowerCall.  Name it and point at
      // the form that does select, rather than letting it reach that abort.
      if (const auto *Call = dyn_cast<CallInst>(&I))
        if (const Function *Callee = Call->getCalledFunction()) {
          const Intrinsic::ID IID = Callee->getIntrinsicID();
          // minnum/maxnum themselves are lowered by hand on top of the min/max
          // row (see LowerOperation), so they are NOT refused here. A
          // *registered* intrinsic whose operation has no row is the harder
          // case: it is a real intrinsic (so the not_intrinsic test below does
          // not fire), the IR is well formed, and the legalizer still has to
          // expand it through a libcall the target does not implement.  That
          // path aborted as `error: no libcall available for ftan` followed by
          // `Not Implemented`, naming a rewritten libcall form the source never
          // mentioned.
          //
          // Only the operations that actually have a lowering here are listed;
          // the refusals come from the libcall names the legalizer would have
          // invented, so an operation cannot be admitted by omission.
          if (IID != Intrinsic::not_intrinsic && Callee->isDeclaration() &&
              !Callee->getName().starts_with("llvm.lggpu.") &&
              !isModelledIntrinsicName(Callee->getName()))
            fail(I, F, "phase 2 has no libcall for this intrinsic: ");
          // An unknown `llvm.*` name (a renamed intrinsic, say) arrives as a
          // plain external function and can only be satisfied by a libcall the
          // target does not implement, which aborts inside LowerCall as "Not
          // Implemented". Restrict this to the llvm.* namespace: other external
          // declarations are lowered by the OpenCL layer and its tests rely on
          // that.
          if (IID == Intrinsic::not_intrinsic && Callee->isDeclaration() &&
              Callee->getName().starts_with("llvm.") &&
              !Callee->getName().starts_with("llvm.lggpu."))
            fail(I, F,
                 "phase 2 has no linker: call to unknown llvm intrinsic: ");
        }
      if (classifyI16Compare(I) == I16Compare::NotACondition)
        fail(I, F,
             "phase 2 models i16 comparisons as branch/select conditions or "
             "eq/ne zext to i32: ");
      // `v_ceil_f64` and `v_floor_f64` flush a denormal *input* to a signed
      // zero before rounding, so `ceil(1e-320)` answers 0 instead of 1.  That
      // is only legal when the function already permits flushing, i.e. when its
      // f64 denormal mode is FTZ; under the default IEEE mode the denormal
      // would have to be honoured and the row would answer silently wrongly
      // (measured 2026-10-09: f64 ceil(+denormal) -> 0.0, f64 floor(-denormal)
      // -> -0.0). The f32 rows do NOT flush (measured on the same inputs), and
      // for `trunc`/`roundeven` a flushed denormal rounds to the same signed
      // zero either way, so there the flush is unobservable and no rule is
      // needed.
      if (const auto *CI = dyn_cast<CallInst>(&I))
        if (const Function *Callee = CI->getCalledFunction())
          if (Callee->getIntrinsicID() == Intrinsic::ceil ||
              Callee->getIntrinsicID() == Intrinsic::floor)
            if (CI->getType()->isDoubleTy() &&
                F.getDenormalMode(APFloat::IEEEdouble()).Input ==
                    DenormalMode::IEEE &&
                !(Callee->getIntrinsicID() == Intrinsic::floor &&
                  isWidenedHalfUpFloor(*CI)))
              fail(I, F,
                   "this row flushes denormal inputs to zero, which needs the "
                   "FTZ denormal mode: declare denormal-fp-math="
                   "preserve-sign: ");
      switch (classifyF32Compare(I)) {
      case F32Compare::Modelled:
        break;
      case F32Compare::NotACondition:
        fail(I, F,
             "phase 2 models an f32 comparison only as a branch or select "
             "condition: ");
        break;
      case F32Compare::WideNotACondition:
        // f64 and f16 have no value select row (`v_select_b32` is the only
        // select in the catalogue, and it takes a 32-bit value), so the branch
        // condition is the whole of their use.
        fail(I, F,
             cast<FCmpInst>(I).getOperand(0)->getType()->isHalfTy()
                 ? "phase 2 models an f16 comparison only as a branch "
                   "condition: "
                 : "phase 2 models an f64 comparison only as a branch "
                   "condition: ");
        break;
      }
      switch (classifyFpClass(I)) {
      case FpClassTest::Modelled:
        break;
      case FpClassTest::NotSupportedType:
        fail(I, F, "phase 2 models llvm.is.fpclass only for f16/f32/f64: ");
        break;
      case FpClassTest::NotABranch:
        fail(I, F,
             cast<CallInst>(I).getArgOperand(0)->getType()->isHalfTy()
                 ? "phase 2 models llvm.is.fpclass.f16 only as a branch "
                   "condition: "
             : cast<CallInst>(I).getArgOperand(0)->getType()->isDoubleTy()
                 ? "phase 2 models llvm.is.fpclass.f64 only as a branch "
                   "condition: "
                 : "phase 2 models llvm.is.fpclass.f32 only as a branch "
                   "condition: ");
        break;
      }
    }
    return !HalfIntegerCasts.empty();
  }
};

} // namespace

char LGGPUUnmodelledCheck::ID = 0;
INITIALIZE_PASS(LGGPUUnmodelledCheck, DEBUG_TYPE,
                "Reject shapes phase 2 does not model", false, false)

FunctionPass *llvm::createLGGPUUnmodelledCheckPass() {
  return new LGGPUUnmodelledCheck();
}
