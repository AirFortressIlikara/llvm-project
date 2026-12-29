//===-- LGGPUOpenCLLowering.cpp - bounded OpenCL execution ABI
//-------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Native OpenCL executes a serial single-wave group per launch. Two geometry
// contracts exist:
//
//  * v3/v4 (legacy): one-dimensional NDRange. The launcher patches seven
//    uniform words into reserved v120-v126 before entry; only local_id comes
//    from hardware.
//  * v5: one-, two- or three-dimensional NDRange. The compiler reads the
//    complete uniform geometry record from the launcher's read-only argument
//    buffer at a fixed address, so no value is limited to one dimension and no
//    extra VGPR is reserved. The launcher still submits one linear group; the
//    local index is decomposed from the hardware thread ID with an unrolled
//    restoring division (local sizes are bounded by the 32-lane wave).
//
// Both contracts deliberately avoid depending on undocumented hardware
// group-ID selectors. IR admission and final wave-uniform control checks are
// separate steps.

#include "LGGPU.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsLGGPU.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Transforms/Utils/Cloning.h"

using namespace llvm;

/// Refuse a user-facing shape, naming the entry point that asked for it.
///
/// This stays a fatal error instead of becoming DiagnosticInfoUnsupported on
/// purpose: llc's LLCDiagnosticHandler prints a DS_Error and returns, so the
/// rejected function continues into the legalizer and fails again with a less
/// specific message (the measured pair is "error: ... not implemented" followed
/// by "LLVM ERROR: phase 2 does not model ...", see the note in
/// LGGPUUnmodelledCheck.cpp).  Keep one line, and keep it fatal.
[[noreturn]] static void reportUnsupported(const Function &F,
                                           const Twine &Msg) {
  std::string Text;
  raw_string_ostream OS(Text);
  OS << Msg << " (in @" << F.getName() << ")";
  OS.flush();
  report_fatal_error(StringRef(Text), /*GenCrashDiag=*/false);
}

/// Metadata tag: this value is the same in every work-item of the group.
///
/// The native launcher hands one argument record to the whole group, so a read
/// from it cannot differ between lanes.  The lowering below turns kernel
/// arguments into such reads.  Without the tag the uniformity admission check
/// classifies them as ordinary loads -- which are NeverUniform, because a load
/// may observe another lane's write -- and then rejects every branch on a
/// scalar kernel argument, which is what an ordinary bounds check looks like.
static const char LGGPUUniformMD[] = "lggpu.uniform";

static void markLGGPUUniform(Instruction *I) {
  I->setMetadata(LGGPUUniformMD, MDNode::get(I->getContext(), {}));
}

/// Tag every load that reads through \p Base, following the GEP/cast chain a
/// by-value struct argument is accessed with.  This is only for the argument
/// record itself: a pointer *argument* is uniform, but the loads through it
/// touch per-work-item memory and must keep the ordinary load rule.  The depth
/// bound only protects against a pathological IR shape.
static void markLGGPUUniformLoads(Value *Base, unsigned Depth = 0) {
  if (Depth > 8)
    return;
  for (User *U : Base->users()) {
    if (auto *Load = dyn_cast<LoadInst>(U)) {
      // stripPointerCasts() also folds a zero-offset GEP, so compare the direct
      // use first: the load's pointer may be the chain node itself.
      Value *Ptr = Load->getPointerOperand();
      if (Ptr == Base || Ptr->stripPointerCasts() == Base)
        markLGGPUUniform(Load);
      continue;
    }
    auto *I = dyn_cast<Instruction>(U);
    if (!I || !I->getType()->isPointerTy())
      continue;
    if (isa<GetElementPtrInst>(I) || isa<BitCastInst>(I) ||
        isa<AddrSpaceCastInst>(I))
      markLGGPUUniformLoads(I, Depth + 1);
  }
}

bool llvm::isLGGPUNativeAtomicRMW(const AtomicRMWInst &I) {
  const Function *F = I.getFunction();
  if (!F->hasFnAttribute("lggpu-opencl-kernarg-base") ||
      !F->hasFnAttribute("lggpu-opencl-workspace-base"))
    return false;
  // i32 only; the flat row reads and writes one word. Address space 3 is the
  // driver's work-group local pool, which the launcher places at a real GPU
  // address and which ordinary local loads/stores already reach with flat
  // instructions, so the same flat atomic row applies to both.
  unsigned AS = I.getPointerAddressSpace();
  if ((AS != 1 && AS != 3) || !I.getType()->isIntegerTy(32) ||
      I.getAlign() < Align(4))
    return false;
  // The hardware row updates one cell and returns what was there, which is
  // monotonic atomicity for that cell. It is not a fence for other memory, so
  // nothing stronger than monotonic may be admitted on the strength of it.
  if (I.getOrdering() != AtomicOrdering::Monotonic ||
      I.getSyncScopeID() != SyncScope::System)
    return false;
  // `volatile` asks that the access not be folded away; an atomic already has
  // that property, so a volatile atomic pointer is not a reason to refuse. CTS
  // writes every one of its atomic kernels that way ("volatile __global int
  // *"), and refusing them is what turned the whole atomics suite into build
  // errors.
  switch (I.getOperation()) {
  case AtomicRMWInst::Add:
  case AtomicRMWInst::Sub:
  case AtomicRMWInst::Xor:
  case AtomicRMWInst::And:
  case AtomicRMWInst::Or:
  case AtomicRMWInst::Xchg:
  case AtomicRMWInst::Min:
  case AtomicRMWInst::Max:
  case AtomicRMWInst::UMin:
  case AtomicRMWInst::UMax:
  case AtomicRMWInst::UIncWrap:
  case AtomicRMWInst::UDecWrap:
    return true;
  default:
    return false;
  }
}

static cl::opt<bool>
    OneGroup("lggpu-opencl-one-group", cl::Hidden,
             cl::desc("OpenCL ABI: one 1D work-group with global offset zero"));

static cl::opt<bool> NativeGeometry(
    "lggpu-opencl-native", cl::Hidden,
    cl::desc("OpenCL native ABI: groups with runtime-supplied geometry"));

// Which instruction supplies get_local_id.  The default is the work-item id the
// dispatch preloads into v0, read as a live-in copy; this switch takes
// v_threadid instead, which is what the shipped int8 image does and is the one
// remaining semantic difference between it and ours (2026-11-13,
// work/tmp/d28/report_align.md).  It exists to answer one question on hardware:
// does the preloaded v0 hold the lane in the dispatch path we use, or does the
// kernel have to read it from the hardware register itself?
static cl::opt<bool> LocalIdFromThreadId(
    "lggpu-local-id-from-threadid", cl::Hidden, cl::init(false),
    cl::desc(
        "Lower get_local_id through v_threadid instead of the preloaded v0"));

// The launcher owns this GPU buffer. An explicit address keeps the compiler
// independent of Mesa's allocation policy and leaves ordinary llc ABI intact.
static cl::opt<bool> KernargIntrinsic(
    "lggpu-opencl-kernarg-intrinsic",
    cl::desc("Read kernel arguments once at entry through an intrinsic so the "
             "work-group loop hoists them"),
    cl::init(false));

static cl::opt<uint64_t>
    KernelArgumentBase("lggpu-opencl-kernarg-base", cl::Hidden,
                       cl::desc("Native OpenCL argument-buffer GPU address"),
                       cl::init(0));

// ABI 6: do not bake the argument record's address into the code. The firmware
// preloads the kernarg VA from the dispatch packet's STSCFG(0x58,2) word into
// s6:s7 before the shader starts, and the same code object then runs on any of
// the launcher's ring slots. Measured on hardware for slot 0 and slot 1:
// slot 0 read back
// s6:s7 = 0x00010000:0x00000007 and slot 1 0x00080000:0x00000007, i.e. exactly
// di.kernarg_va. With this on, every argument and the geometry record are
// addressed as s6:s7 + offset, and the absolute base options below must not be
// used in the same compilation.
static cl::opt<bool> KernargDynamic(
    "lggpu-opencl-kernarg-dynamic", cl::Hidden,
    cl::desc("Native OpenCL ABI 6: kernarg base comes from s6:s7 at run time"),
    cl::init(false));

// Byte offset of the public argument record from the preloaded base. The
// launcher puts the kernel's arguments at KARG_VA + 0x800
// (lggpu_kcd_launch.h: LGGPU_KCD_KI_COPY_OFF).
static cl::opt<uint64_t> KernargOffset(
    "lggpu-opencl-kernarg-offset", cl::Hidden,
    cl::desc("ABI 6: byte offset of the argument record from s6:s7"),
    cl::init(0x800));

// Byte offset of the uniform geometry record from the *argument record*. The
// record sits inside the same kernarg blob at (public argument size - 100), so
// the driver passes `kernarg_size - 100` here and the backend adds
// KernargOffset to get the offset from s6:s7.
static cl::opt<uint64_t> GeometryOffset(
    "lggpu-opencl-geometry-offset", cl::Hidden,
    cl::desc(
        "ABI 6: byte offset of the geometry record from the argument record"),
    cl::init(0));

// ABI 6 has no absolute per-lane workspace address: the workspace is a fixed
// offset from the same preloaded pair the argument record uses
// (`0x700011000 - 0x700010000` for the cleanroom launcher), so the SIMT
// scheduler computes its frames from s6:s7 + offset instead of a constant.
static cl::opt<uint64_t> WorkspaceOffset(
    "lggpu-opencl-workspace-offset", cl::Hidden,
    cl::desc("ABI 6: byte offset of the per-lane workspace from s6:s7"),
    cl::init(0));

/// ABI 6: the argument record's base, read from the SGPR pair the dispatch
/// preloads. Two 32-bit reads are how the ISA exposes a user SGPR without a
/// scalar destination, and GetSGPR is the already-tested path for that. The
/// value is per-dispatch, not per-work-item: the same two
/// numbers arrive in every lane, so the loads through it stay uniform and the
/// wide-load merge keeps working.
///
/// The calls are side-effecting by contract, so this is created once, at the
/// top of the entry block, and every argument shares the value. That also keeps
/// the per-group loop from re-reading s6:s7 at every iteration: the group-loop
/// pass only hoists loop-invariant *loads*, and it must not move a
/// side-effecting read.
///
/// The builder is passed in because the SIMT logical-PC pass runs later and
/// inserts its own entry block; it materialises the base there so the read
/// dominates every frame address it creates.
Value *llvm::createLGGPUDynamicKernargBase(IRBuilderBase &B) {
  Function *F = B.GetInsertBlock()->getParent();
  Function *Read = Intrinsic::getOrInsertDeclaration(F->getParent(),
                                                     Intrinsic::lggpu_getsgpr);
  Value *Lo = B.CreateCall(Read, B.getInt32(6));
  Value *Hi = B.CreateCall(Read, B.getInt32(7));
  markLGGPUUniform(cast<Instruction>(Lo));
  markLGGPUUniform(cast<Instruction>(Hi));
  // s6 is the low word: the dispatch packet's kernarg VA is little-endian in
  // that pair (Gate 0 read back 0x00010000:0x00000007 for 0x700010000).
  Value *Lo64 = B.CreateZExt(Lo, B.getInt64Ty());
  Value *Hi64 = B.CreateShl(B.CreateZExt(Hi, B.getInt64Ty()), 32);
  Value *Base = B.CreateOr(Lo64, Hi64);
  if (auto *Inst = dyn_cast<Instruction>(Base))
    markLGGPUUniform(Inst);
  return Base;
}

// v5 only: absolute GPU address of the uniform geometry record that follows
// the naturally aligned public arguments. Zero keeps the v3/v4 register
// contract. The record layout is fixed by Mesa's lggpu_native.h and written by
// Rusticl before every dispatch:
//   0..23  global offsets, x/y/z (u64 each)
//  24..47  group offsets, x/y/z (u64 each, low word read)
//  48..71  global sizes, x/y/z (u64 each)
//  72..83  number of groups, x/y/z (u32 each)
//  84      work_dim (u32; the launcher writes one byte plus zero padding)
//  88..99  local sizes, x/y/z (u32 each)
static cl::opt<uint64_t>
    GeometryBase("lggpu-opencl-geometry-base", cl::Hidden,
                 cl::desc("Native OpenCL v5 geometry-record GPU address"),
                 cl::init(0));

// v5 only: base GPU address of the driver-owned work-group local pool. Static
// local variables are placed there by the compiler and the launcher; the
// pool is cleared/owned by the driver for the duration of one group.
static cl::opt<uint64_t>
    LocalBase("lggpu-opencl-local-base", cl::Hidden,
              cl::desc("Native OpenCL v5 work-group local-pool GPU address"),
              cl::init(0));

// Per-work-item private frames live in a launcher-owned pool: 32 lanes of
// PrivateStride bytes. The compiler turns each static alloca into an address
// in that frame; the launcher maps the whole pool once.
static cl::opt<uint64_t> PrivateBase(
    "lggpu-opencl-private-base", cl::Hidden,
    cl::desc("Native OpenCL per-work-item private-pool GPU address"),
    cl::init(0));
static constexpr uint64_t PrivateStride = 4096;

static cl::opt<uint64_t> WorkspaceBase(
    "lggpu-opencl-workspace-base", cl::Hidden,
    cl::desc("Native OpenCL per-lane control workspace GPU address"),
    cl::init(0));

static bool isLaneVector(Type *T) {
  if (!T->isVectorTy())
    return false;
  Type *E = T->getScalarType();
  return (E->isIntegerTy() && E->getIntegerBitWidth() <= 64) || E->isHalfTy() ||
         E->isFloatTy() || E->isDoubleTy();
}

static bool isNarrowVector(Type *T) {
  if (!T->isVectorTy())
    return false;
  Type *E = T->getScalarType();
  return (E->isIntegerTy() && E->getIntegerBitWidth() < 32) || E->isHalfTy();
}

// Whole-vector memory rows exist for 32-bit lanes only at 3, 4 and (via a
// widened i64/f64 view) 2 lanes; 8/16-lane i32 vectors and the 2-lane i32
// vector fall through the selector. Those shapes are scalarised as well.
static bool isUnselectableVector(Type *T) {
  if (!T->isVectorTy())
    return false;
  Type *E = T->getScalarType();
  unsigned N = cast<VectorType>(T)->getElementCount().getKnownMinValue();
  return E->isIntegerTy(32) && (N == 2 || N >= 8);
}

static Type *laneType(Type *Vec) {
  Type *E = Vec->getScalarType();
  if (E->isHalfTy())
    return Type::getInt16Ty(Vec->getContext());
  return E;
}

// A 32-bit-lane vector whose *width row* the selector really has: 96 and 128
// bits map to load_v_flat_b96/b128 and store_v_flat_b96/b128.  Those are the
// four-lane f32 GEMM operand rows: one instruction per 16-byte row instead of
// four b32 loads plus three 64-bit address adds each, which is what the fp32
// kernel measured as its dominant cost: a b64 load costs
// the same as a b32 one, so the loop is limited by load *instructions*, and 16
// of them per k iteration cost 4x the 64 FMAs).
//
// Such a load must survive this pass: the lane machinery scalarises every lane
// vector as soon as the kernel contains any extractelement (HasLaneOps), and
// scalarising the load while the extract is skipped left the extract's operand
// out of the lane map -- that is the "narrow vector operand" abort.  Keeping
// both the load and its constant-index extracts leaves them to instruction
// selection, where the geometry is already correct (checked: `load <4 x i32>`
// plus four extracts selects one load_v_flat_b128 and renames v0..v3, no
// copies).
static bool isWideMemoryVector(Type *T) {
  if (!T->isVectorTy())
    return false;
  Type *E = T->getScalarType();
  if (!E->isIntegerTy(32) && !E->isFloatTy())
    return false;
  unsigned N = cast<VectorType>(T)->getElementCount().getKnownMinValue();
  return N == 3 || N == 4;
}

[[noreturn]] static void rejectNarrow(const Function &F, const char *What) {
  reportUnsupported(F, Twine("native OpenCL narrow vector ") + What +
                           " is not implemented");
}

// Flatten a module-constant initialiser (integers, floats, arrays, structs,
// vectors, zero/undef aggregates) into little-endian bytes.
static bool flattenConstantBytes(Constant *C, SmallVectorImpl<uint8_t> &Bytes,
                                 const DataLayout &DL) {
  if (auto *CI = dyn_cast<ConstantInt>(C)) {
    APInt V = CI->getValue();
    for (unsigned B = 0; B < V.getBitWidth() / 8; ++B)
      Bytes.push_back(uint8_t(V.lshr(8 * B).getZExtValue()));
    return true;
  }
  if (auto *FP = dyn_cast<ConstantFP>(C)) {
    APInt V = FP->getValueAPF().bitcastToAPInt();
    for (unsigned B = 0; B < V.getBitWidth() / 8; ++B)
      Bytes.push_back(uint8_t(V.lshr(8 * B).getZExtValue()));
    return true;
  }
  if (isa<ConstantAggregateZero>(C) || isa<UndefValue>(C) ||
      isa<PoisonValue>(C)) {
    uint64_t Size = DL.getTypeAllocSize(C->getType());
    Bytes.append(Size, 0);
    return true;
  }
  if (auto *Seq = dyn_cast<ConstantDataSequential>(C)) {
    for (unsigned I = 0; I < Seq->getNumElements(); ++I)
      if (!flattenConstantBytes(Seq->getElementAsConstant(I), Bytes, DL))
        return false;
    return true;
  }
  if (auto *Agg = dyn_cast<ConstantAggregate>(C)) {
    for (Value *Op : Agg->operands())
      if (!flattenConstantBytes(cast<Constant>(Op), Bytes, DL))
        return false;
    return true;
  }
  if (auto *CE = dyn_cast<ConstantExpr>(C)) {
    if (CE->isCast() && CE->getOperand(0)->getType()->isIntegerTy())
      return flattenConstantBytes(cast<Constant>(CE->getOperand(0)), Bytes, DL);
    return false;
  }
  return false;
}

namespace {
// The catalogue's conversion rows only connect 32-bit integers and floats, so
// f32 -> i64 has no row of its own and needs none: an f32 value is exactly
// M * 2^(E-150) with the implicit 24-bit significand M, so the integer is
// assembled from the value's own fields with integer shifts only. That is
// exact (no rounding) for every value whose integer part fits in 64 bits, and
// the two clamps keep each count below the 64-bit width where a larger count is
// poison; a shift by 63 already clears the 24-bit significand. Out-of-range and
// non-finite inputs stay undefined exactly as OpenCL leaves them.
static Value *lggpuF32ToI64(IRBuilder<> &B, Value *Source, bool Signed) {
  Type *I32 = B.getInt32Ty();
  Type *I64 = B.getInt64Ty();
  Value *Bits = B.CreateBitCast(Source, I32);
  Value *Exponent = B.CreateAnd(B.CreateLShr(Bits, 23), B.getInt32(0xff));
  Value *Significand =
      B.CreateOr(B.CreateAnd(Bits, B.getInt32(0x7fffff)), B.getInt32(0x800000));
  Value *Zero = B.getInt32(0);
  Value *Limit = B.getInt32(63);
  Value *Shift = B.CreateSub(Exponent, B.getInt32(150));
  Value *Negated = B.CreateSub(Zero, Shift);
  auto clamp = [&](Value *Count) {
    return B.CreateSelect(
        B.CreateICmpSGT(Count, Zero),
        B.CreateSelect(B.CreateICmpSLT(Count, Limit), Count, Limit), Zero);
  };
  Value *Left = clamp(Shift);
  Value *Right = clamp(Negated);
  Value *Magnitude = B.CreateLShr(
      B.CreateShl(B.CreateZExt(Significand, I64), B.CreateZExt(Left, I64)),
      B.CreateZExt(Right, I64));
  if (Signed) {
    Value *Sign = B.CreateSExt(B.CreateICmpSLT(Bits, Zero), I64);
    Magnitude = B.CreateSub(B.CreateXor(Magnitude, Sign), Sign);
  }
  return Magnitude;
}

static bool lggpuScalarizeVectorValues(Function &F, const DataLayout &Layout,
                                       uint64_t ArgBase) {
  // 32-bit-lane vectors are left alone unless the kernel actually does lane
  // manipulation; whole-vector arithmetic is selected by the ISA's vector
  // rows, but shuffles/extracts/inserts have no lowering.
  // Vector arithmetic, comparisons and selects also scalarise per lane:
  // the backend has no whole-vector rows for them (only some loads/stores).
  // A kernel that reaches for the tensor unit keeps its vector form: the MMA
  // rows consume and produce a register quad, which the selector models
  // directly. Scalarising the surrounding v4i32 dataflow would take the
  // quad apart, so such a kernel is left to the ISA rows.
  for (Instruction &I : instructions(F))
    if (auto *C = dyn_cast<CallInst>(&I))
      if (Function *Callee = C->getCalledFunction())
        if (Callee->getIntrinsicID() != Intrinsic::not_intrinsic &&
            Callee->getName().starts_with("llvm.lggpu.mma."))
          return false;
  // Same escape hatch for a kernel whose vector work is only memory traffic
  // plus constant-index lane views: `__lggpu_keep_vectors()` keeps the vector
  // form and is erased here, so nothing reaches codegen.  A per-component
  // exponential is an insertelement chain, which is why this pass otherwise
  // takes such a kernel's stores apart and a computed output could never reach
  // STORE_V_FLAT_B128 the way the GEMM kernels do.
  for (Instruction &I : instructions(F))
    if (auto *C = dyn_cast<CallInst>(&I))
      if (Function *Callee = C->getCalledFunction())
        if (Callee->getName() == "__lggpu_keep_vectors") {
          C->eraseFromParent();
          return false;
        }
  bool HasLaneOps = false;
  for (Instruction &I : instructions(F)) {
    Type *VecTy = nullptr;
    if (auto *EE = dyn_cast<ExtractElementInst>(&I))
      VecTy = EE->getVectorOperandType();
    else if (isa<ShuffleVectorInst>(I) || isa<InsertElementInst>(I))
      VecTy = I.getType();
    else if (auto *BO = dyn_cast<BinaryOperator>(&I)) {
      if (BO->getType()->isVectorTy())
        VecTy = BO->getType();
    } else if (auto *Cmp = dyn_cast<CmpInst>(&I)) {
      if (Cmp->getOperand(0)->getType()->isVectorTy())
        VecTy = Cmp->getOperand(0)->getType();
    } else if (auto *Sel = dyn_cast<SelectInst>(&I)) {
      if (Sel->getType()->isVectorTy())
        VecTy = Sel->getType();
    } else if (auto *Phi = dyn_cast<PHINode>(&I)) {
      if (Phi->getType()->isVectorTy())
        VecTy = Phi->getType();
    } else if (auto *U = dyn_cast<UnaryOperator>(&I)) {
      if (U->getOpcode() == Instruction::FNeg && U->getType()->isVectorTy())
        VecTy = U->getType();
    } else if (auto *CI = dyn_cast<CastInst>(&I)) {
      if (!isa<BitCastInst>(CI) && CI->getType()->isVectorTy())
        VecTy = CI->getType();
    } else if (auto *C = dyn_cast<CallInst>(&I)) {
      if (C->getType()->isVectorTy())
        VecTy = C->getType();
    }
    if (VecTy && isLaneVector(VecTy))
      HasLaneOps = true;
  }
  auto scalarize = [&](Type *T) {
    return isNarrowVector(T) || isUnselectableVector(T) ||
           (HasLaneOps && isLaneVector(T));
  };
  // A wide vector store with element alignment must be scalarised; when its
  // value is a load, that load has to be scalarised too even though it could
  // have used the wide row. Decide before the instruction walk, because the
  // load is visited first.
  DenseSet<Value *> ForceScalarLoads;
  for (Instruction &I : instructions(F)) {
    auto *SI = dyn_cast<StoreInst>(&I);
    if (!SI)
      continue;
    Type *V = SI->getValueOperand()->getType();
    if (!V->isVectorTy())
      continue;
    if (SI->getAlign().value() < Layout.getTypeAllocSize(V).getFixedValue())
      if (auto *LI = dyn_cast<LoadInst>(SI->getValueOperand()))
        ForceScalarLoads.insert(LI);
  }
  // A wide row read by a shufflevector has to be expanded as well.  clang's SLP
  // turns R row loads into one <R*C x float> load and then shuffles 4-lane
  // groups out of it; the shuffle below is expanded lane by lane, and lanesOf()
  // aborts with "narrow vector operand" if the row it reads was left in the
  // wide-memory set instead.  Deciding here is what makes the order work: the
  // load is visited before the shuffle that uses it.
  for (Instruction &I : instructions(F)) {
    auto *SV = dyn_cast<ShuffleVectorInst>(&I);
    if (!SV)
      continue;
    for (Value *Op : SV->operands())
      if (auto *LI = dyn_cast<LoadInst>(Op))
        if (isWideMemoryVector(LI->getType()))
          ForceScalarLoads.insert(LI);
  }
  // A 96/128-bit memory row is one register, and the lanes read out of it are
  // subregister renames, so the load and the extracts that view it must both
  // survive this pass: instruction selection already has the width rows
  // (`load <4 x i32>` plus four extracts selects one load_v_flat_b128 and
  // renames v0..v3, with no copies).  Two one-sided exemptions were measured
  // to be wrong: scalarising the load but not the extract aborts as "narrow
  // vector operand", and keeping only the load aborts later as "narrow vector
  // load".  So collect the whole view (load -> bitcast -> extractelement) up
  // front and keep it out of both the rewrite and the final refusal.
  DenseSet<Instruction *> WideMem;
  // A full-width aligned vector *store* is a wide memory row too, and so is the
  // chain that builds its value.  The pass used to protect only loads, which is
  // why a kernel that computes its output could never reach STORE_V_FLAT_B128
  // while a pure copy could: the lane rewrite took the store apart, and four
  // word stores are what survived.  The extracts this chain reads out of a wide
  // load are already protected with the load, and constant-index extraction is
  // a supported row.
  //
  // The protection is only valid while the stored value *is* the memory row: a
  // wide load, or an insert/bitcast chain over one.  A value built by vector
  // arithmetic (`and`/`mul`/`or` of int4, which q4unpack.cl writes) has no
  // whole-vector row, so the pass has to scalarise the arithmetic and the store
  // together; protecting the store there erased a value that was still stored
  // and aborted with "Use still stuck around after Def is destroyed".
  for (Instruction &I : instructions(F)) {
    auto *SI = dyn_cast<StoreInst>(&I);
    if (!SI || !SI->isSimple() ||
        !SI->getValueOperand()->getType()->isVectorTy())
      continue;
    if (!isWideMemoryVector(SI->getValueOperand()->getType()) ||
        SI->getAlign().value() < 16)
      continue;
    SmallVector<Instruction *, 8> Work;
    SmallVector<Instruction *, 8> Chain;
    DenseSet<Instruction *> Seen;
    if (auto *V = dyn_cast<Instruction>(SI->getValueOperand()))
      Work.push_back(V);
    bool Protectable = true;
    while (!Work.empty()) {
      Instruction *Cur = Work.pop_back_val();
      if (!Seen.insert(Cur).second)
        continue;
      if (isa<InsertElementInst>(Cur) || isa<BitCastInst>(Cur)) {
        Chain.push_back(Cur);
        for (Value *Op : Cur->operands())
          if (auto *OI = dyn_cast<Instruction>(Op))
            if (OI->getType()->isVectorTy())
              Work.push_back(OI);
        continue;
      }
      if (auto *LI = dyn_cast<LoadInst>(Cur))
        if (isWideMemoryVector(LI->getType()) && LI->getAlign().value() >= 16 &&
            !ForceScalarLoads.count(LI))
          continue; // protected with the load below (same 16-byte row)
      Protectable = false;
      break;
    }
    if (!Protectable)
      continue;
    WideMem.insert(SI);
    WideMem.insert(Chain.begin(), Chain.end());
  }
  for (Instruction &I : instructions(F)) {
    // The offset-carrying buffer rows are wide memory too: one instruction
    // moves 16 bytes into a single 128-bit register, and the pass must keep it
    // and its extractelement view out of the lane machinery exactly like a
    // vector load.
    bool IsBufferRow = false;
    if (auto *CB = dyn_cast<CallInst>(&I))
      if (const Function *Callee = CB->getCalledFunction()) {
        // Match the whole buffer family by name rather than listing rows: the
        // list had grown one entry per new descriptor form, and a form the pass
        // did not know about fell through to the lane machinery and aborted
        // with "narrow vector operand" even though the row itself lowered fine
        // (the shipped extent-64 descriptor and the b128 offset load were both
        // in the list, and work/tmp/sweep/mini_buff.cl still failed).  Anything
        // that reads or writes through a buffer descriptor is a wide memory
        // operation the instruction selects directly, so none of it belongs in
        // the lane rewrite.
        StringRef N = Callee->getName();
        // The four-plane matrix read joins the wide memory rows: it returns <4
        // x i32>, its result is consumed by constant-index extracts, and
        // instruction selection already knows how to turn that pair into one
        // load_sm_matrix_x4.  Leaving it out of this set is what made the
        // lowering abort with "narrow vector ... call is not implemented".
        //
        // The scalar flat rows join for the same reason and with the same
        // failure when left out: they deliver a native quad from SGPRs -- one
        // instruction for the whole wave -- and its consumers read it by
        // constant index, so it is not a per-lane vector the lane rewrite
        // should split.
        IsBufferRow =
            N.contains(".buffer.") || N.contains("buffer.descriptor") ||
            N.contains("load.scalar.flat.") || N.contains("load.sm.matrix.x4");
      }
    auto *LI = dyn_cast<LoadInst>(&I);
    if (IsBufferRow && isWideMemoryVector(I.getType())) {
      WideMem.insert(&I);
      SmallVector<Instruction *, 4> Work{&I};
      while (!Work.empty()) {
        Instruction *V = Work.pop_back_val();
        for (User *U : V->users()) {
          auto *UI = dyn_cast<Instruction>(U);
          if (!UI || WideMem.count(UI))
            continue;
          if (isa<BitCastInst>(UI) || isa<ExtractElementInst>(UI)) {
            WideMem.insert(UI);
            Work.push_back(UI);
          }
        }
      }
      continue;
    }
    if (!LI || !isWideMemoryVector(LI->getType()) || ForceScalarLoads.count(LI))
      continue;
    WideMem.insert(LI);
    SmallVector<Instruction *, 4> Work{LI};
    while (!Work.empty()) {
      Instruction *V = Work.pop_back_val();
      for (User *U : V->users()) {
        auto *UI = dyn_cast<Instruction>(U);
        if (!UI || WideMem.count(UI))
          continue;
        // Only lane-preserving views of the row: a bitcast keeps every lane,
        // an extractelement takes one.  Anything else keeps the lane
        // machinery it had.
        if (isa<BitCastInst>(UI) || isa<ExtractElementInst>(UI)) {
          WideMem.insert(UI);
          Work.push_back(UI);
        }
      }
    }
  }
  // Operands of those instructions are the wide rows themselves, never a
  // scalarised vector, so the operand refusal has to skip them too.
  auto isWideMemValue = [&](Value *V) {
    auto *UI = dyn_cast<Instruction>(V);
    return UI != nullptr && WideMem.count(UI) != 0;
  };
  using LaneVec = SmallVector<Value *, 16>;
  DenseMap<Value *, LaneVec> Lanes;
  // Vector phis are created with per-lane phis whose incoming values are
  // patched after the walk, because a loop backedge's producer is visited
  // later than the phi itself.
  struct PendingPhi {
    PHINode *Phi;
    LaneVec LanePhis;
  };
  SmallVector<PendingPhi, 4> PendingPhis;
  DenseSet<Instruction *> Deferred;
  SmallVector<Instruction *, 4> DeferredOrder;
  SmallVector<Instruction *, 16> Erase;
  bool Changed = false;

  // Record offsets of the function arguments (same layout as the selector).
  SmallVector<uint64_t, 16> Offsets;
  uint64_t Offset = 0;
  for (const Argument &Arg : F.args()) {
    Offset = alignTo(Offset, Layout.getABITypeAlign(Arg.getType()));
    Offsets.push_back(Offset);
    Offset += Layout.getTypeAllocSize(Arg.getType()).getFixedValue();
  }

  auto argLanes = [&](Argument *Arg) -> LaneVec & {
    auto It = Lanes.find(Arg);
    if (It != Lanes.end())
      return It->second;
    if (ArgBase == 0)
      rejectNarrow(F, "argument");
    unsigned Index = Arg->getArgNo();
    Type *Vec = Arg->getType();
    Type *Lane = laneType(Vec);
    uint64_t Bits = Layout.getTypeSizeInBits(Lane).getFixedValue();
    IRBuilder<> EntryB(&*F.getEntryBlock().getFirstInsertionPt());
    LaneVec Loads;
    for (unsigned
             L = 0,
             N = cast<VectorType>(Vec)->getElementCount().getKnownMinValue();
         L < N; ++L) {
      Value *Addr = ConstantInt::get(Type::getInt64Ty(F.getContext()),
                                     ArgBase + Offsets[Index] + (L * Bits) / 8);
      LoadInst *Load = EntryB.CreateLoad(
          Lane, EntryB.CreateIntToPtr(Addr, EntryB.getPtrTy()));
      Load->setAlignment(Align(Bits / 8));
      Loads.push_back(Load);
    }
    return Lanes[Arg] = Loads;
  };

  DenseMap<Value *, LaneVec> ConstLanes;
  auto lanesOf = [&](Value *V) -> LaneVec & {
    if (auto *Arg = dyn_cast<Argument>(V))
      return argLanes(Arg);
    if (auto *CV = dyn_cast<Constant>(V)) {
      if (auto *VT = dyn_cast<VectorType>(CV->getType())) {
        LaneVec LanesCV;
        for (unsigned L = 0, N = VT->getElementCount().getKnownMinValue();
             L < N; ++L) {
          Constant *Elt = CV->getAggregateElement(L);
          LanesCV.push_back(isa<UndefValue>(Elt)
                                ? UndefValue::get(laneType(V->getType()))
                                : Elt);
        }
        return ConstLanes.try_emplace(CV, LanesCV).first->second;
      }
    }
    if (isa<UndefValue>(V) || isa<PoisonValue>(V)) {
      auto It = ConstLanes.find(V);
      if (It == ConstLanes.end()) {
        LaneVec Zeros;
        for (unsigned L = 0, N = cast<VectorType>(V->getType())
                                     ->getElementCount()
                                     .getKnownMinValue();
             L < N; ++L)
          Zeros.push_back(UndefValue::get(laneType(V->getType())));
        It = ConstLanes.try_emplace(V, Zeros).first;
      }
      return It->second;
    }
    auto It = Lanes.find(V);
    if (It != Lanes.end())
      return It->second;
    // A value the wide-memory set already claimed does not need a lane mapping:
    // every use of it is an instruction this pass skips on purpose, and
    // instruction selection turns the row into one load plus register renames.
    // The bitcast that retypes a loaded row
    // (`bitcast <4 x i32> %9 to <4 x float>`) is reached here even though the
    // traversal below adds it to the set, which is why the offset-carrying
    // buffer kernels stopped compiling with "narrow vector operand" while
    // everything in the set looked correct. Returning undefined lanes keeps the
    // pass going; nothing consumes them.
    if (auto *WI = dyn_cast<Instruction>(V); WI && WideMem.count(WI)) {
      // A wide-memory value has no lane mapping of its own, but something
      // outside the set may still consume it: clang's SLP turns `a.x + b.x`
      // over two loaded rows into a `fadd <4 x float>`, and that instruction
      // does need lanes.  Producing one extractelement per lane right after the
      // value gives it exactly what scalarising a narrow vector expects, and
      // the extracts are the same renames instruction selection already does.
      // Returning undefined lanes instead made the pass continue and crash
      // inside lggpuScalarizeVectorValues.
      LaneVec Produced;
      IRBuilder<> B(WI->getNextNode());
      auto *VecTy = cast<VectorType>(V->getType());
      for (unsigned L = 0, N = VecTy->getElementCount().getKnownMinValue();
           L < N; ++L)
        Produced.push_back(B.CreateExtractElement(WI, B.getInt32(L)));
      auto Ins = Lanes.try_emplace(V, Produced);
      return Ins.first->second;
    }
    if (auto *VI = dyn_cast<Instruction>(V)) {
      std::string Text;
      raw_string_ostream OS(Text);
      VI->print(OS);
      errs() << "LGGPU narrow vector operand: " << OS.str() << "\n";
    }
    rejectNarrow(F, "operand");
    return It->second;
  };

  for (Instruction &I : instructions(F)) {
    if (WideMem.count(&I))
      continue;
    if (auto *LI = dyn_cast<LoadInst>(&I)) {
      bool NeedScalar = scalarize(LI->getType()) || ForceScalarLoads.count(LI);
      if (!NeedScalar && LI->getType()->isVectorTy() &&
          LI->getAlign().value() <
              Layout.getTypeAllocSize(LI->getType()).getFixedValue()) {
        // vload of an element-aligned address: the wide row wants align 16.
        // Only the straight copy pattern is rewritten; any other use keeps
        // the wide-access refusal.
        for (User *U : LI->users())
          if (!isa<StoreInst>(U))
            rejectNarrow(F, "unaligned vector load");
        NeedScalar = true;
      }
      if (!NeedScalar)
        continue;
      Type *Vec = LI->getType();
      Type *Lane = laneType(Vec);
      uint64_t Bits = Layout.getTypeSizeInBits(Lane).getFixedValue();
      IRBuilder<> B(LI);
      LaneVec Loads;
      for (unsigned
               L = 0,
               N = cast<VectorType>(Vec)->getElementCount().getKnownMinValue();
           L < N; ++L) {
        // The GEP index is in lane elements; using the byte offset here
        // addressed every other short lane at four-byte steps.
        Value *Ptr =
            B.CreateGEP(Lane, LI->getPointerOperand(),
                        ConstantInt::get(Type::getInt64Ty(F.getContext()), L));
        LoadInst *Load = B.CreateLoad(Lane, Ptr);
        // The lane address is naturally aligned for its own type; align 1
        // made the DAG split every i32 lane into four byte loads. Preserve the
        // wider vector alignment on lane 0 so LGGPUWideLoad can re-form a b128
        // load for split <2 x i64> loads.
        Load->setAlignment(L == 0 ? std::max(LI->getAlign(), Align(Bits / 8))
                                  : Align(Bits / 8));
        Loads.push_back(Load);
      }
      Lanes[LI] = Loads;
      Erase.push_back(LI);
      Changed = true;
      continue;
    }
    if (auto *SV = dyn_cast<ShuffleVectorInst>(&I)) {
      // A 4-lane result is a "wide memory vector" (it could be one 16-byte
      // load), so scalarize() says no -- but this one is not a load: clang's
      // SLP merges R row loads into one <R*C x float> load and then shuffles
      // 4-lane groups out of it.  The source is already expanded into lanes
      // here, so the shuffle can be expanded the same way; skipping it leaves
      // the value out of the lane map and the FMA consumer aborts with "narrow
      // vector operand".
      if (!scalarize(SV->getType()) && !isWideMemoryVector(SV->getType()))
        continue;
      LaneVec &A = lanesOf(SV->getOperand(0));
      LaneVec &B = lanesOf(SV->getOperand(1));
      unsigned NA = A.size();
      LaneVec Result;
      for (int Mask : SV->getShuffleMask()) {
        if (Mask < 0) {
          // The mask lane is undef/poison: an i8/i16 constant would reach
          // the selector as an i16 Constant node, which it cannot select.
          Result.push_back(UndefValue::get(laneType(SV->getType())));
        } else if ((unsigned)Mask < NA) {
          Result.push_back(A[Mask]);
        } else {
          Result.push_back(B[Mask - NA]);
        }
      }
      Lanes[SV] = Result;
      Erase.push_back(SV);
      Changed = true;
      continue;
    }
    if (auto *IE = dyn_cast<InsertElementInst>(&I)) {
      if (!scalarize(IE->getType()))
        continue;
      LaneVec Base = lanesOf(IE->getOperand(0));
      Value *New = IE->getOperand(1);
      Value *Index = IE->getOperand(2);
      unsigned N = Base.size();
      LaneVec Result;
      IRBuilder<> B(IE);
      if (auto *CI = dyn_cast<ConstantInt>(Index)) {
        unsigned At = CI->getZExtValue();
        for (unsigned L = 0; L < N; ++L)
          Result.push_back(L == At ? New : Base[L]);
      } else {
        for (unsigned L = 0; L < N; ++L) {
          Value *IsL =
              B.CreateICmpEQ(Index, ConstantInt::get(Index->getType(), L));
          Result.push_back(B.CreateSelect(IsL, New, Base[L]));
        }
      }
      Lanes[IE] = Result;
      Erase.push_back(IE);
      Changed = true;
      continue;
    }
    if (auto *EE = dyn_cast<ExtractElementInst>(&I)) {
      if (!scalarize(EE->getVectorOperandType()))
        continue;
      if (EE->getType()->isHalfTy())
        rejectNarrow(F, "half extract");
      LaneVec &Base = lanesOf(EE->getVectorOperand());
      IRBuilder<> B(EE);
      Value *Index = EE->getIndexOperand();
      Value *Result = nullptr;
      if (auto *CI = dyn_cast<ConstantInt>(Index)) {
        Result = Base[CI->getZExtValue()];
      } else {
        for (unsigned L = 0; L < Base.size(); ++L) {
          Value *IsL =
              B.CreateICmpEQ(Index, ConstantInt::get(Index->getType(), L));
          Result = Result ? B.CreateSelect(IsL, Base[L], Result) : Base[L];
        }
      }
      EE->replaceAllUsesWith(Result);
      Erase.push_back(EE);
      Changed = true;
      continue;
    }
    if (auto *CI = dyn_cast<CastInst>(&I)) {
      if (isa<BitCastInst>(CI) || !CI->getType()->isVectorTy() ||
          !scalarize(CI->getType()))
        continue;
      Type *SrcTy = CI->getOperand(0)->getType();
      Type *DstTy = CI->getType();
      if (!SrcTy->isVectorTy() ||
          cast<VectorType>(SrcTy)->getElementCount() !=
              cast<VectorType>(DstTy)->getElementCount())
        rejectNarrow(F, "vector cast");
      LaneVec &A = lanesOf(CI->getOperand(0));
      LaneVec Result;
      IRBuilder<> B(CI);
      Type *DstLane = laneType(DstTy);
      auto narrowTo32 = [&](Value *L, bool Signed) -> Value * {
        if (!L->getType()->isIntegerTy() ||
            L->getType()->getIntegerBitWidth() >= 32)
          return L;
        return Signed ? B.CreateSExt(L, B.getInt32Ty())
                      : B.CreateZExt(L, B.getInt32Ty());
      };
      for (Value *L : A) {
        unsigned Op = CI->getOpcode();
        Value *V = nullptr;
        if (L->getType()->isIntegerTy(64) && DstLane->isFloatingPointTy() &&
            !(DstLane->isFloatTy() &&
              (Op == Instruction::SIToFP || Op == Instruction::UIToFP)))
          reportUnsupported(F, "native OpenCL 64-bit integer <-> float "
                               "conversion is not implemented");
        if (DstLane->isIntegerTy(64) && L->getType()->isFloatTy()) {
          V = lggpuF32ToI64(B, L, Op == Instruction::FPToSI);
          Result.push_back(V);
          continue;
        }
        if (DstLane->isIntegerTy(64) && L->getType()->isFloatingPointTy())
          reportUnsupported(F, "native OpenCL 64-bit integer <-> float "
                               "conversion is not implemented");
        switch (Op) {
        case Instruction::SIToFP:
          V = B.CreateSIToFP(narrowTo32(L, true), DstLane);
          break;
        case Instruction::UIToFP:
          V = B.CreateUIToFP(narrowTo32(L, false), DstLane);
          break;
        case Instruction::FPToSI: {
          Value *Wide = B.CreateFPToSI(L, B.getInt32Ty());
          V = DstLane->getIntegerBitWidth() < 32 ? B.CreateTrunc(Wide, DstLane)
                                                 : Wide;
          break;
        }
        case Instruction::FPToUI: {
          Value *Wide = B.CreateFPToUI(L, B.getInt32Ty());
          V = DstLane->getIntegerBitWidth() < 32 ? B.CreateTrunc(Wide, DstLane)
                                                 : Wide;
          break;
        }
        case Instruction::SExt:
          V = B.CreateSExt(narrowTo32(L, true), DstLane);
          break;
        case Instruction::ZExt:
          V = B.CreateZExt(narrowTo32(L, false), DstLane);
          break;
        case Instruction::Trunc:
          V = B.CreateTrunc(L, DstLane);
          break;
        case Instruction::FPTrunc:
          V = B.CreateFPTrunc(L, DstLane);
          break;
        case Instruction::FPExt:
          V = B.CreateFPExt(L, DstLane);
          break;
        default:
          break;
        }
        if (!V)
          rejectNarrow(F, "vector cast");
        Result.push_back(V);
      }
      Lanes[CI] = Result;
      Erase.push_back(CI);
      Changed = true;
      continue;
    }
    if (auto *BC = dyn_cast<BitCastInst>(&I)) {
      if (!scalarize(BC->getType()))
        continue;
      Type *Src = BC->getSrcTy();
      if (!scalarize(Src) ||
          Layout.getTypeSizeInBits(Src) !=
              Layout.getTypeSizeInBits(BC->getType()) ||
          Layout.getTypeSizeInBits(laneType(Src)) !=
              Layout.getTypeSizeInBits(laneType(BC->getType())))
        rejectNarrow(F, "bitcast");
      LaneVec &Source = lanesOf(BC->getOperand(0));
      Type *DstLane = laneType(BC->getType());
      LaneVec Result;
      IRBuilder<> B(BC);
      for (Value *L : Source)
        Result.push_back(L->getType() == DstLane ? L
                                                 : B.CreateBitCast(L, DstLane));
      Lanes[BC] = Result;
      Erase.push_back(BC);
      Changed = true;
      continue;
    }
    if (auto *SI = dyn_cast<StoreInst>(&I)) {
      Type *StoredTy = SI->getValueOperand()->getType();
      bool NeedScalar =
          scalarize(StoredTy) || Lanes.count(SI->getValueOperand());
      if (!NeedScalar && StoredTy->isVectorTy() &&
          SI->getAlign().value() <
              Layout.getTypeAllocSize(StoredTy).getFixedValue())
        NeedScalar = true; // vstore of an element-aligned address
      if (!NeedScalar)
        continue;
      Type *Vec = SI->getValueOperand()->getType();
      Type *Lane = laneType(Vec);
      uint64_t Bits = Layout.getTypeSizeInBits(Lane).getFixedValue();
      LaneVec &Stored = lanesOf(SI->getValueOperand());
      IRBuilder<> B(SI);
      for (unsigned L = 0; L < Stored.size(); ++L) {
        Value *Ptr =
            B.CreateGEP(Lane, SI->getPointerOperand(),
                        ConstantInt::get(Type::getInt64Ty(F.getContext()), L));
        StoreInst *Store = B.CreateStore(Stored[L], Ptr);
        Store->setAlignment(Align(Bits / 8));
      }
      Erase.push_back(SI);
      Changed = true;
      continue;
    }
    if (auto *Phi = dyn_cast<PHINode>(&I)) {
      if (!scalarize(Phi->getType()))
        continue;
      // A narrow vector phi is fine: its per-lane phis carry i8/i16 scalars
      // that the store/shuffle side already handles.
      unsigned N = cast<VectorType>(Phi->getType())
                       ->getElementCount()
                       .getKnownMinValue();
      Type *LaneTy = laneType(Phi->getType());
      LaneVec LanePhis;
      for (unsigned L = 0; L < N; ++L) {
        PHINode *LP =
            PHINode::Create(LaneTy, Phi->getNumIncomingValues(),
                            Phi->getName() + ".lane", Phi->getIterator());
        for (unsigned i = 0; i < Phi->getNumIncomingValues(); ++i)
          LP->addIncoming(UndefValue::get(LaneTy), Phi->getIncomingBlock(i));
        LanePhis.push_back(LP);
      }
      Lanes[Phi] = LanePhis;
      PendingPhis.push_back({Phi, LanePhis});
      Deferred.insert(Phi);
      DeferredOrder.push_back(Phi);
      // Do not queue the vector phi for erasure: a user we cannot scalarise
      // would then be destroyed with it. The pre-erase scan rejects such a
      // remaining use by name instead.
      Changed = true;
      continue;
    }
    if (auto *BO = dyn_cast<BinaryOperator>(&I)) {
      if (!BO->getType()->isVectorTy() || !scalarize(BO->getType()))
        continue;
      // Narrow lanes scalarise per lane. Floating lanes have their own
      // half rows; narrow *integer* lanes now have the widened i32 model, so
      // add/sub/mul and the bitwise rows are fine (every lane becomes the
      // scalar shape LGGPUNarrowIntOps promotes). Division and shifts keep
      // their named rejection: a scalar i8/i16 divide has no row, and a
      // narrow shift needs a source extension the selector does not model.
      if (isNarrowVector(BO->getType()) &&
          !BO->getType()->getScalarType()->isFloatingPointTy()) {
        switch (BO->getOpcode()) {
        case Instruction::Add:
        case Instruction::Sub:
        case Instruction::Mul:
        case Instruction::And:
        case Instruction::Or:
        case Instruction::Xor:
          break;
        default:
          rejectNarrow(F, BO->getOpcodeName());
        }
      }
      LaneVec &A = lanesOf(BO->getOperand(0));
      LaneVec &C = lanesOf(BO->getOperand(1));
      LaneVec Result;
      IRBuilder<> B(BO);
      for (unsigned L = 0; L < A.size(); ++L) {
        Value *V = nullptr;
        switch (BO->getOpcode()) {
        case Instruction::Add:
          V = B.CreateAdd(A[L], C[L]);
          break;
        case Instruction::Sub:
          V = B.CreateSub(A[L], C[L]);
          break;
        case Instruction::Mul:
          V = B.CreateMul(A[L], C[L]);
          break;
        case Instruction::SDiv:
          V = B.CreateSDiv(A[L], C[L]);
          break;
        case Instruction::UDiv:
          V = B.CreateUDiv(A[L], C[L]);
          break;
        case Instruction::SRem:
          V = B.CreateSRem(A[L], C[L]);
          break;
        case Instruction::URem:
          V = B.CreateURem(A[L], C[L]);
          break;
        case Instruction::And:
          V = B.CreateAnd(A[L], C[L]);
          break;
        case Instruction::Or:
          V = B.CreateOr(A[L], C[L]);
          break;
        case Instruction::Xor:
          V = B.CreateXor(A[L], C[L]);
          break;
        case Instruction::Shl:
          V = B.CreateShl(A[L], C[L]);
          break;
        case Instruction::LShr:
          V = B.CreateLShr(A[L], C[L]);
          break;
        case Instruction::AShr:
          V = B.CreateAShr(A[L], C[L]);
          break;
        case Instruction::FAdd:
          V = B.CreateFAdd(A[L], C[L]);
          break;
        case Instruction::FSub:
          V = B.CreateFSub(A[L], C[L]);
          break;
        case Instruction::FMul:
          V = B.CreateFMul(A[L], C[L]);
          break;
        case Instruction::FDiv:
          V = B.CreateFDiv(A[L], C[L]);
          break;
        case Instruction::FRem:
          V = B.CreateFRem(A[L], C[L]);
          break;
        default:
          break;
        }
        if (!V)
          rejectNarrow(F, BO->getOpcodeName());
        Result.push_back(V);
      }
      Lanes[BO] = Result;
      Erase.push_back(BO);
      Changed = true;
      continue;
    }
    if (auto *Cmp = dyn_cast<ICmpInst>(&I)) {
      Type *VT = Cmp->getOperand(0)->getType();
      if (!VT->isVectorTy() || !scalarize(Cmp->getType()))
        continue;
      if (isNarrowVector(VT))
        rejectNarrow(F, "icmp");
      LaneVec &A = lanesOf(Cmp->getOperand(0));
      LaneVec &C = lanesOf(Cmp->getOperand(1));
      LaneVec Result;
      IRBuilder<> B(Cmp);
      for (unsigned L = 0; L < A.size(); ++L)
        Result.push_back(B.CreateICmp(Cmp->getPredicate(), A[L], C[L]));
      Lanes[Cmp] = Result;
      Erase.push_back(Cmp);
      Changed = true;
      continue;
    }
    if (auto *Cmp = dyn_cast<FCmpInst>(&I)) {
      Type *VT = Cmp->getOperand(0)->getType();
      if (!VT->isVectorTy() || !scalarize(Cmp->getType()))
        continue;
      if (isNarrowVector(VT))
        rejectNarrow(F, "fcmp");
      LaneVec &A = lanesOf(Cmp->getOperand(0));
      LaneVec &C = lanesOf(Cmp->getOperand(1));
      LaneVec Result;
      IRBuilder<> B(Cmp);
      for (unsigned L = 0; L < A.size(); ++L)
        Result.push_back(B.CreateFCmp(Cmp->getPredicate(), A[L], C[L]));
      Lanes[Cmp] = Result;
      Erase.push_back(Cmp);
      Changed = true;
      continue;
    }
    if (auto *Sel = dyn_cast<SelectInst>(&I)) {
      if (!Sel->getType()->isVectorTy() || !scalarize(Sel->getType()))
        continue;
      if (isNarrowVector(Sel->getType()))
        rejectNarrow(F, "select");
      LaneVec &T = lanesOf(Sel->getOperand(1));
      LaneVec &F = lanesOf(Sel->getOperand(2));
      LaneVec Result;
      IRBuilder<> B(Sel);
      if (Sel->getCondition()->getType()->isVectorTy()) {
        LaneVec &C = lanesOf(Sel->getCondition());
        for (unsigned L = 0; L < T.size(); ++L)
          Result.push_back(B.CreateSelect(C[L], T[L], F[L]));
      } else {
        for (unsigned L = 0; L < T.size(); ++L)
          Result.push_back(B.CreateSelect(Sel->getCondition(), T[L], F[L]));
      }
      Lanes[Sel] = Result;
      Erase.push_back(Sel);
      Changed = true;
      continue;
    }
    if (auto *C = dyn_cast<CallInst>(&I)) {
      if (!C->getType()->isVectorTy() || !scalarize(C->getType()))
        continue;
      // The offset-carrying buffer rows and their descriptor return the 128-bit
      // operand itself; they are selected as single instructions and must not
      // be split into per-lane values here.
      if (const Function *CF = C->getCalledFunction()) {
        StringRef N = CF->getName();
        if (N == "llvm.lggpu.load.buffer.b128.off" ||
            N == "llvm.lggpu.buffer.descriptor" ||
            N == "llvm.lggpu.buffer.descriptor64")
          continue;
      }
      if (isNarrowVector(C->getType()))
        rejectNarrow(F, "vector call");
      Function *Callee = C->getCalledFunction();
      Intrinsic::ID ID =
          Callee ? Callee->getIntrinsicID() : Intrinsic::not_intrinsic;
      // A fused multiply-add has one scalar row per lane and the same shape
      // for every element, so it scalarises directly: clpeak's single
      // precision kernel is a chain of `llvm.fmuladd.vNf32` calls, and the
      // generic rejection below used to abort the whole program on it
      // (2026-11-01).
      if (ID == Intrinsic::fmuladd && C->arg_size() == 3) {
        LaneVec &A = lanesOf(C->getArgOperand(0));
        LaneVec &Bv = lanesOf(C->getArgOperand(1));
        LaneVec &Cv = lanesOf(C->getArgOperand(2));
        IRBuilder<> B(C);
        Function *Scalar = Intrinsic::getOrInsertDeclaration(
            C->getModule(), Intrinsic::fmuladd,
            {C->getType()->getScalarType()});
        LaneVec Result;
        for (unsigned L = 0; L < A.size(); ++L)
          Result.push_back(B.CreateCall(Scalar, {A[L], Bv[L], Cv[L]}));
        Lanes[C] = Result;
        Erase.push_back(C);
        Changed = true;
        continue;
      }
      if (C->arg_size() != 2 ||
          (ID != Intrinsic::smin && ID != Intrinsic::smax &&
           ID != Intrinsic::umin && ID != Intrinsic::umax)) {
        rejectNarrow(F, "vector call");
      }
      LaneVec &A = lanesOf(C->getArgOperand(0));
      LaneVec &Bv = lanesOf(C->getArgOperand(1));
      LaneVec Result;
      IRBuilder<> B(C);
      for (unsigned L = 0; L < A.size(); ++L) {
        Value *Cond = nullptr;
        switch (ID) {
        case Intrinsic::smin:
          Cond = B.CreateICmpSLT(A[L], Bv[L]);
          break;
        case Intrinsic::smax:
          Cond = B.CreateICmpSGT(A[L], Bv[L]);
          break;
        case Intrinsic::umin:
          Cond = B.CreateICmpULT(A[L], Bv[L]);
          break;
        case Intrinsic::umax:
          Cond = B.CreateICmpUGT(A[L], Bv[L]);
          break;
        default:
          break;
        }
        Result.push_back(B.CreateSelect(Cond, A[L], Bv[L]));
      }
      Lanes[C] = Result;
      Erase.push_back(C);
      Changed = true;
      continue;
    }
    if (auto *U = dyn_cast<UnaryOperator>(&I)) {
      if (U->getOpcode() != Instruction::FNeg || !U->getType()->isVectorTy() ||
          !scalarize(U->getType()))
        continue;
      if (isNarrowVector(U->getType()))
        rejectNarrow(F, "fneg");
      LaneVec &A = lanesOf(U->getOperand(0));
      LaneVec Result;
      IRBuilder<> B(U);
      for (Value *L : A)
        Result.push_back(B.CreateFNeg(L));
      Lanes[U] = Result;
      Erase.push_back(U);
      Changed = true;
      continue;
    }
    // Any other producer or user of a scalarised vector value is not
    // modelled (e.g. vector arithmetic mixed with lane manipulation).
    if (scalarize(I.getType()))
      rejectNarrow(F, I.getOpcodeName());
    for (const Use &U : I.operands())
      if (scalarize(U->getType()) && !isWideMemValue(U)) {
        // Name both ends.  "narrow vector operation is not implemented" alone
        // does not say which instruction or which operand, and in a 452-MMA
        // kernel there is no way to find it by eye -- the 4-bit GEMM spent a
        // day attributed to the wrong layer for want of this line.
        std::string Text, OperandText;
        raw_string_ostream OS(Text), OperandOS(OperandText);
        I.print(OS);
        U->print(OperandOS);
        errs() << "LGGPU narrow vector operand of: " << OS.str()
               << "\n    operand: " << OperandOS.str() << "\n";
        rejectNarrow(F, "operation");
      }
  }
  // Users were collected after their producers, so erase in reverse order to
  // drop each use before its definition.
  // Patch the deferred phi incoming values now that every producer has a
  // lane record.
  for (PendingPhi &P : PendingPhis) {
    for (unsigned i = 0; i < P.Phi->getNumIncomingValues(); ++i) {
      LaneVec &Incoming = lanesOf(P.Phi->getIncomingValue(i));
      for (unsigned L = 0; L < Incoming.size(); ++L)
        cast<PHINode>(P.LanePhis[L])->setIncomingValue(i, Incoming[L]);
    }
    if (P.Phi->use_empty())
      P.Phi->eraseFromParent();
  }
  // Anything still touching a scalarised vector was not rewritten; refuse it
  // by name before erasing the producers it still uses.
  DenseSet<Instruction *> Handled;
  for (Instruction *I : Erase)
    Handled.insert(I);
  // Target intrinsics whose result is a register quad (the MMA rows) are
  // selected directly and must survive the scalariser untouched.
  for (Instruction &I : instructions(F)) {
    auto *C = dyn_cast<CallInst>(&I);
    if (!C)
      continue;
    Function *Callee = C->getCalledFunction();
    if (Callee && Callee->getIntrinsicID() != Intrinsic::not_intrinsic &&
        Callee->getName().starts_with("llvm.lggpu."))
      Handled.insert(&I);
  }
  SmallVector<Instruction *, 4> LateErase;
  for (Instruction &I : instructions(F)) {
    if (Handled.count(&I) || Deferred.count(&I) || WideMem.count(&I))
      continue;
    if (scalarize(I.getType())) {
      // A value whose users are all being erased is dead once they are gone;
      // delete it after the main pass instead of refusing it. Vector phis
      // deliberately stay out of Erase so an unmodelled user is reported by
      // name rather than aborting during deletion.
      bool AllUsersErased = true;
      for (User *U : I.users()) {
        auto *UI = dyn_cast<Instruction>(U);
        if (!UI || !Handled.count(UI)) {
          AllUsersErased = false;
          break;
        }
      }
      if (AllUsersErased) {
        LateErase.push_back(&I);
        continue;
      }
      rejectNarrow(F, I.getOpcodeName());
    }
    for (const Use &U : I.operands())
      if (scalarize(U->getType()) && !isWideMemValue(U)) {
        // Same naming as the first site: without it the refusal is anonymous.
        std::string Text, OperandText;
        raw_string_ostream OS(Text), OperandOS(OperandText);
        I.print(OS);
        U->print(OperandOS);
        errs() << "LGGPU narrow vector operand of (late): " << OS.str()
               << "\n    operand: " << OperandOS.str() << "\n";
        rejectNarrow(F, "operation");
      }
  }
  // Erase in use-def order: an instruction can go once every user is gone.
  // Program order is not enough because a vector phi uses values defined in
  // its latch while its own users may be selects that also consume the phi.
  DenseSet<Instruction *> Pending(Erase.begin(), Erase.end());
  for (Instruction *I : DeferredOrder)
    Pending.insert(I);
  bool Progress = true;
  while (Progress && !Pending.empty()) {
    Progress = false;
    SmallVector<Instruction *, 16> Snapshot(Pending.begin(), Pending.end());
    for (Instruction *I : Snapshot) {
      if (!Pending.count(I))
        continue;
      // An instruction can only be destroyed once nothing uses it.  "Every user
      // is also Pending" is not the same thing: a user outside Pending -- an
      // llvm.lggpu.* call, which this pass keeps -- never goes away, so
      // deleting its operand aborts in ~Value with "Use still stuck around
      // after Def is destroyed".  Such a value is refused by name below
      // instead.
      if (!I->use_empty())
        continue;
      Pending.erase(I);
      I->eraseFromParent();
      Progress = true;
    }
  }
  // A vector phi pair can reference each other (header uses the latch value
  // and vice versa), so the use-def loop above cannot empty that cycle. All
  // users of the cycle are inside Pending by construction, so poison the
  // remaining uses and delete the whole cycle.
  SmallVector<Instruction *, 8> Cycle;
  for (Instruction *I : Pending) {
    bool AllInside = true;
    for (User *U : I->users()) {
      auto *UI = dyn_cast<Instruction>(U);
      if (!UI || !Pending.count(UI)) {
        AllInside = false;
        break;
      }
    }
    if (AllInside)
      Cycle.push_back(I);
  }
  for (Instruction *I : Cycle)
    I->replaceAllUsesWith(PoisonValue::get(I->getType()));
  for (Instruction *I : Cycle)
    I->eraseFromParent();
  // Anything still in Pending has a user this pass does not rewrite, so it
  // cannot be scalarised.  Refuse it by name rather than leaving a vector to
  // reach the selector, which has no row for it.
  for (Instruction *I : Pending)
    if (!I->use_empty())
      rejectNarrow(F, I->getOpcodeName());
  for (Instruction *I : LateErase)
    I->eraseFromParent();
  return Changed;
}

/// Byte size of the element type encoded in an async copy mangled name, e.g.
/// ..copyPU3AS3Dv16_fPU3AS1KS_.. -> 64, ..copyPU3AS3cPU3AS1Kc.. -> 1.
static unsigned lggpuAsyncCopyElementBytes(StringRef Name) {
  // The first pointer is local for one direction and global for the other, so
  // take whichever address space comes first and skip a const qualifier.
  size_t Pos = Name.find("PU3AS");
  if (Pos == StringRef::npos || Pos + 6 > Name.size())
    return 0;
  StringRef Rest = Name.substr(Pos + 6);
  if (Rest.starts_with("K"))
    Rest = Rest.drop_front();
  unsigned Count = 1;
  if (Rest.starts_with("Dv")) {
    Rest = Rest.drop_front(2);
    size_t Underscore = Rest.find('_');
    if (Underscore == StringRef::npos ||
        Rest.take_front(Underscore).getAsInteger(10, Count) || !Count)
      return 0;
    Rest = Rest.drop_front(Underscore + 1);
  }
  if (Rest.empty())
    return 0;
  unsigned Base = 0;
  switch (Rest.front()) {
  case 'c':
  case 'a':
  case 'h':
    Base = 1;
    break;
  case 's':
  case 't':
    Base = 2;
    break;
  case 'i':
  case 'j':
  case 'f':
    Base = 4;
    break;
  case 'l':
  case 'm':
  case 'd':
    Base = 8;
    break;
  default:
    return 0;
  }
  // OpenCL three-element vectors occupy four slots.
  return Base * (Count == 3 ? 4u : Count);
}

class LGGPUOpenCLLowering : public FunctionPass {
public:
  static char ID;
  LGGPUOpenCLLowering() : FunctionPass(ID) {}

  // Narrow-element vectors (<N x i8/i16/half>) are scalarised lane by lane:
  // the backend has byte/half flat loads and stores but no vector lane
  // construction. A half vector is handled as i16 bits because the selector
  // has no f16 memory rows.

  bool runOnFunction(Function &F) override {
    // Helper functions keep their ordinary SSA arguments and calls; the
    // kernarg/geometry contract only applies to kernel entry points.
    if (F.getCallingConv() != CallingConv::SPIR_KERNEL)
      return false;
    // Record a declared group wider than one wave.  The spill layout is one
    // 32-lane slab per slot, so such a group cannot spill; the hooks that
    // decide that read the metadata directly (declaredGroupLanes) and this
    // attribute is the same fact in the form other passes and tools can see. It
    // is derived from the kernel's own declaration -- nothing else in the tree
    // produced this attribute, which is why the spill gate it was written for
    // never fired.
    if (declaredGroupLanes(F) > 32)
      F.addFnAttr("lggpu-multi-wave-group");
    if (!OneGroup && !NativeGeometry)
      return false;
    if (OneGroup && NativeGeometry)
      reportUnsupported(F, "select exactly one LGGPU OpenCL ABI");
    // ABI 6 replaces the compile-time argument/geometry base with s6:s7. The
    // absolute and dynamic forms describe the same bytes, so asking for both is
    // a contradiction, not a merge.
    const bool Dynamic = KernargDynamic;
    if (Dynamic && (KernelArgumentBase || GeometryBase || WorkspaceBase))
      reportUnsupported(F, "dynamic kernarg base cannot be combined with an "
                           "absolute -lggpu-opencl-{kernarg,geometry}-base or "
                           "-lggpu-opencl-workspace-base");
    if (Dynamic && !NativeGeometry)
      reportUnsupported(F, "ABI 6 requires the native OpenCL kernel ABI");
    bool LoadGeometry = NativeGeometry &&
                        (GeometryBase != 0 || (Dynamic && GeometryOffset != 0));
    bool LegacyGeometry = NativeGeometry && !LoadGeometry;
    if (LoadGeometry && !(KernelArgumentBase || Dynamic))
      reportUnsupported(F,
                        "v5 geometry requires the native argument-buffer base");

    // Buffer arguments are 4096-byte aligned by construction, and the IR does
    // not know it.
    //
    // The driver allocates every resource through lggpu_resource_create, which
    // asks for `uint32_t alignment = 4096; /* page-sized BOs match the carrier
    // contract */`
    // (mesa/work/rt-src/src/gallium/drivers/lggpu/lggpu_resource.c:61).  The
    // pointer that reaches the kernel is such a buffer's base, so a 16-byte
    // claim is weaker than what the runtime already provides -- but the front
    // end lowers these arguments as align 4, and that is what stops the wide
    // access rows from being usable: LGGPUWideLoad requires 16 to merge four
    // adjacent i32 loads into one b128, and the backend refuses a wide access
    // without it.
    //
    // Recorded here rather than assumed silently, and only for kernel entry
    // points on the native ABI, which is the path that driver serves.  If a
    // carrier ever hands a kernel an interior pointer, this claim is where it
    // would be wrong.
    bool AlignedArgs = false;
    for (Argument &A : F.args()) {
      if (!A.getType()->isPointerTy())
        continue;
      if (A.getParamAlign() && A.getParamAlign()->value() >= 16)
        continue;
      A.addAttr(Attribute::getWithAlignment(F.getContext(), Align(16)));
      AlignedArgs = true;
    }
    bool AddedGeometry =
        (LegacyGeometry && !F.hasFnAttribute("lggpu-opencl-geometry")) ||
        (LoadGeometry && !F.hasFnAttribute("lggpu-opencl-geometry-base"));
    // The legacy attribute reserves v120-v126 and selects the register slots;
    // the v5 attribute selects fixed-address loads and leaves those registers
    // to the allocator.
    if (LegacyGeometry)
      F.addFnAttr("lggpu-opencl-geometry");
    if (LoadGeometry) {
      // Static mode stores the record's absolute GPU address. ABI 6 stores the
      // same number minus the page base, i.e. the record's offset from s6:s7;
      // the selector reads it as an offset when the dynamic marker is present.
      const uint64_t GeometryAddress =
          GeometryBase != 0 ? GeometryBase : KernargOffset + GeometryOffset;
      F.addFnAttr("lggpu-opencl-geometry-base", Twine(GeometryAddress).str());
    }
    if (KernelArgumentBase || Dynamic) {
      if (!NativeGeometry || F.getCallingConv() != CallingConv::SPIR_KERNEL)
        reportUnsupported(F, "buffer arguments require a native OpenCL kernel");
      // The presence of the attribute is what the rest of the backend uses to
      // recognise the native OpenCL contract (uniformity, atomics, the group
      // loop, ISel's store fence), so ABI 6 keeps it and adds the dynamic
      // marker. Its numeric value is meaningless in dynamic mode; every reader
      // that turns it into an address checks the marker first.
      const uint64_t StaticBase = KernelArgumentBase;
      F.addFnAttr("lggpu-opencl-kernarg-base",
                  Twine(Dynamic ? uint64_t(0) : StaticBase).str());
      if (Dynamic) {
        F.addFnAttr("lggpu-opencl-kernarg-dynamic");
        F.addFnAttr("lggpu-opencl-kernarg-offset", Twine(KernargOffset).str());
        if (GeometryOffset)
          F.addFnAttr("lggpu-opencl-geometry-offset",
                      Twine(GeometryOffset).str());
      }
      AddedGeometry = true;
      if (WorkspaceBase)
        F.addFnAttr("lggpu-opencl-workspace-base", Twine(WorkspaceBase).str());
      if (Dynamic && WorkspaceOffset) {
        // The launcher's per-lane workspace follows the same preloaded page
        // (0x700011000 = 0x700010000 + 0x1000 for the cleanroom launcher), so
        // in ABI 6 the scheduler addresses it as s6:s7 + offset. The "0" base
        // attribute is not an address here: isLGGPUNativeAtomicRMW requires
        // both attributes to admit the native RMW row, and the SIMT pass
        // switches to the dynamic form when the kernarg attribute is present.
        F.addFnAttr("lggpu-opencl-workspace-base", Twine(uint64_t(0)).str());
        F.addFnAttr("lggpu-opencl-workspace-offset",
                    Twine(WorkspaceOffset).str());
      }
    }
    // Module-level variables need storage this backend only provides for the
    // work-group local pool (addrspace 3, ABI 5). Private and constant module
    // globals are refused by name instead of aborting on GlobalAddress; the
    // SIMT scheduler's own frames are created after this pass and promoted
    // back to SSA.
    bool StaticLocal = false;
    SmallVector<GlobalVariable *, 4> ModuleConstants;
    SmallVector<uint8_t, 64> TmpBytes;
    for (GlobalVariable &GV : F.getParent()->globals()) {
      unsigned AS = GV.getType()->getAddressSpace();
      // The extractor keeps constant initializers, so an unused global may be
      // present without ever being lowered.
      if (GV.use_empty())
        continue;
      if (AS == 0)
        reportUnsupported(
            F,
            Twine("native OpenCL private module global is not implemented: ") +
                GV.getName());
      if (AS == 2) {
        if (!GV.hasInitializer() ||
            !flattenConstantBytes(GV.getInitializer(), TmpBytes,
                                  F.getParent()->getDataLayout()))
          reportUnsupported(F, Twine("native OpenCL module constant has an "
                                     "unsupported initialiser: ") +
                                   GV.getName());
        ModuleConstants.push_back(&GV);
        continue;
      }
      if (AS != 3)
        reportUnsupported(
            F, Twine("native OpenCL module-level global is not implemented: ") +
                   GV.getName());
      StaticLocal = true;
    }
    if (StaticLocal) {
      if (!NativeGeometry || GeometryBase == 0 || LocalBase == 0)
        reportUnsupported(F, "native OpenCL static local memory requires ABI 5 "
                             "and the local pool base");
      F.addFnAttr("lggpu-opencl-local-base", Twine(LocalBase).str());
    }

    if (!ModuleConstants.empty()) {
      if (!NativeGeometry || GeometryBase == 0 || LocalBase == 0)
        reportUnsupported(F, "native OpenCL module constants require ABI 5 and "
                             "the local pool base");
      F.addFnAttr("lggpu-opencl-local-base", Twine(LocalBase).str());
      const DataLayout &DL = F.getParent()->getDataLayout();
      // Same layout rule as the selector and the image builder: module order
      // over addrspace(2)/(3) globals, ABI alignment, allocation size, with
      // module constants padded to a full wave.
      DenseMap<GlobalVariable *, uint64_t> Offsets;
      uint64_t Offset = 0;
      for (GlobalVariable &GV : F.getParent()->globals()) {
        unsigned AS = GV.getType()->getAddressSpace();
        if (AS != 2 && AS != 3)
          continue;
        Offset = alignTo(Offset, DL.getABITypeAlign(GV.getValueType()));
        if (AS == 2)
          Offsets[&GV] = Offset;
        uint64_t Size = DL.getTypeAllocSize(GV.getValueType());
        Offset += AS == 2 ? alignTo(Size, 32) : Size;
      }
      // The launcher pre-fills the pool, so every work item writes the whole
      // padded slot (identical values, so the concurrent writes are benign)
      // and a work-group barrier publishes it.
      BasicBlock *OldEntry = &F.getEntryBlock();
      BasicBlock *InitBB =
          BasicBlock::Create(F.getContext(), "const.init", &F, OldEntry);
      IRBuilder<> B(InitBB);
      for (GlobalVariable *GV : ModuleConstants) {
        uint64_t N = DL.getTypeAllocSize(GV->getValueType());
        if (N == 0)
          continue;
        if (N > 4096)
          reportUnsupported(F, "native OpenCL module constants larger than "
                               "4096 bytes are not implemented");
        auto *SlotTy = PointerType::get(F.getContext(), 3);
        Value *BaseAddr =
            B.CreateIntToPtr(B.getInt64(LocalBase + Offsets[GV]), SlotTy);
        SmallVector<uint8_t, 64> Bytes;
        if (!flattenConstantBytes(GV->getInitializer(), Bytes, DL))
          reportUnsupported(
              F,
              "native OpenCL module constant has an unsupported initialiser");
        N = Bytes.size();
        // 64-bit stores instead of bytes: the initialisation is unrolled, so a
        // byte loop costs one instruction per byte of the constant. The CTS
        // alignment case needs constants well past the old 256-byte cap
        // (2026-10-31).
        if (N > 4096)
          reportUnsupported(F, "native OpenCL module constants larger than "
                               "4096 bytes are not implemented");
        // Every work item writes the whole padded slot, so a single-item
        // dispatch initialises the complete constant and the concurrent
        // identical writes are benign. Stores stay align-1: the slot is only
        // guaranteed to be byte aligned.
        for (uint64_t I = 0; I < alignTo(N, 32); I += 8) {
          uint64_t Word = 0;
          for (unsigned Byte = 0; Byte != 8; ++Byte)
            if (I + Byte < N)
              Word |= uint64_t(Bytes[I + Byte]) << (8 * Byte);
          Value *Slot = B.CreateGEP(B.getInt8Ty(), BaseAddr, B.getInt64(I));
          StoreInst *Store = B.CreateStore(
              B.getInt64(Word), B.CreatePointerCast(Slot, B.getPtrTy(3)));
          Store->setAlignment(Align(1));
        }
        // Uses read the pool address directly.
        GV->replaceAllUsesWith(ConstantExpr::getIntToPtr(
            B.getInt64(LocalBase + Offsets[GV]), GV->getType()));
      }
      B.CreateCall(Intrinsic::getOrInsertDeclaration(
          F.getParent(), Intrinsic::lggpu_opencl_barrier));
      B.CreateBr(OldEntry);
    }
    // Narrow-element vector *values* need lane construction (extract/insert/
    // shuffle) that this backend does not implement; only 32-bit lanes are
    // supported. Unused narrow vector arguments are fine because they never
    // become values; a used one is refused when SelectionDAG would load it.
    auto narrowVector = [](Type *Ty) {
      if (!Ty->isVectorTy())
        return false;
      Type *Elt = Ty->getScalarType();
      return (Elt->isIntegerTy() && Elt->getIntegerBitWidth() < 32) ||
             Elt->isHalfTy() || Elt->isBFloatTy();
    };
    // Private arrays (allocas) become per-lane addresses in the launcher-owned
    // private pool. Every work item owns PrivateStride bytes and the frame is
    // the same for all lanes, so the address is base + tid * stride + offset.
    SmallVector<AllocaInst *, 8> Allocas;
    for (Instruction &I : instructions(F))
      if (auto *AI = dyn_cast<AllocaInst>(&I))
        Allocas.push_back(AI);
    // clang spills volatile private arguments through a scalar alloca that is
    // stored once and loaded afterwards. Private memory is not observable
    // from the host, so forwarding the stored value removes the alloca, the
    // store and the loads -- which also keeps a kernel with many such
    // arguments inside the register file.
    if (!Allocas.empty()) {
      DominatorTree DT(F);
      for (AllocaInst *AI : Allocas) {
        Type *Ty = AI->getAllocatedType();
        if (!Ty->isSingleValueType())
          continue;
        StoreInst *OnlyStore = nullptr;
        bool Fusable = true;
        SmallVector<Instruction *, 4> Junk;
        for (User *U : AI->users()) {
          if (auto *SI = dyn_cast<StoreInst>(U)) {
            if (SI->getPointerOperand() != AI || OnlyStore) {
              Fusable = false;
              break;
            }
            OnlyStore = SI;
          } else if (isa<LoadInst>(U)) {
          } else if (auto *II = dyn_cast<IntrinsicInst>(U)) {
            if (II->isLifetimeStartOrEnd() || II->isDebugOrPseudoInst())
              Junk.push_back(II);
            else {
              Fusable = false;
              break;
            }
          } else {
            Fusable = false;
            break;
          }
        }
        if (!Fusable || !OnlyStore)
          continue;
        Value *Stored = OnlyStore->getValueOperand();
        SmallVector<LoadInst *, 8> Loads;
        for (User *U : AI->users())
          if (auto *LI = dyn_cast<LoadInst>(U)) {
            if (!DT.dominates(OnlyStore, LI)) {
              Fusable = false;
              break;
            }
            Loads.push_back(LI);
          }
        if (!Fusable)
          continue;
        for (LoadInst *LI : Loads) {
          LI->replaceAllUsesWith(Stored);
          LI->eraseFromParent();
        }
        for (Instruction *J : Junk)
          J->eraseFromParent();
        OnlyStore->eraseFromParent();
        AI->eraseFromParent();
      }
      Allocas.clear();
      for (Instruction &I : instructions(F))
        if (auto *AI = dyn_cast<AllocaInst>(&I))
          Allocas.push_back(AI);
    }
    if (!Allocas.empty()) {
      if (!NativeGeometry || PrivateBase == 0)
        reportUnsupported(
            F, "native OpenCL private memory requires the native private pool");
      const DataLayout &DL = F.getParent()->getDataLayout();
      uint64_t Frame = 0;
      for (AllocaInst *AI : Allocas) {
        if (!AI->isStaticAlloca())
          reportUnsupported(
              F, "native OpenCL dynamic private allocation is not implemented");
        Frame = alignTo(Frame, AI->getAlign().value());
        Frame += AI->getAllocationSize(DL)->getFixedValue();
      }
      if (Frame > PrivateStride)
        reportUnsupported(
            F, "native OpenCL private frame exceeds 4096 bytes per work-item");
      Function *ThreadID = Intrinsic::getOrInsertDeclaration(
          F.getParent(), Intrinsic::lggpu_thread_id);
      uint64_t Offset = 0;
      for (AllocaInst *AI : Allocas) {
        // Lifetime and debug intrinsics require a real alloca; a pool address
        // is not one.
        SmallVector<Instruction *, 4> Markers;
        for (User *U : AI->users())
          if (auto *UserI = dyn_cast<Instruction>(U))
            if (isa<LifetimeIntrinsic>(UserI) || isa<DbgInfoIntrinsic>(UserI))
              Markers.push_back(UserI);
        for (Instruction *Marker : Markers)
          Marker->eraseFromParent();
        Offset = alignTo(Offset, AI->getAlign().value());
        IRBuilder<> B(AI);
        Value *Tid = B.CreateZExt(B.CreateCall(ThreadID), B.getInt64Ty());
        Value *Address =
            B.CreateAdd(B.getInt64(PrivateBase + Offset),
                        B.CreateMul(Tid, B.getInt64(PrivateStride)));
        AI->replaceAllUsesWith(B.CreateIntToPtr(Address, AI->getType()));
        Offset += AI->getAllocationSize(DL)->getFixedValue();
        AI->eraseFromParent();
      }
    }
    // Native buffer arguments are loaded lazily at their use sites. The
    // entry-point lowering would otherwise materialise one live value per
    // used argument, and a full 1024-byte parameter list needs more than the
    // 128 VGPRs the hardware has. The offsets are the same naturally aligned
    // record layout the selector builds.
    // -lggpu-opencl-kernarg-intrinsic: read each argument once, through
    // llvm.lggpu.opencl.kernarg, at the top of the entry block.  The read is a
    // fixed-address load of a record nothing in the kernel writes, so it is
    // loop invariant and LGGPUNativeGroupLoop moves it into the work-group
    // loop preheader -- one load per dispatch instead of one per work-group.
    // The lazy per-use load below stays the default
    // because a 1024-byte parameter list cannot keep every argument live from
    // entry to exit in 128 VGPRs, so the eager form is bounded to small lists.
    // ABI 6 leaves KernelArgumentBase at zero, so this branch used to be dead
    // code there even though --abi 6 keeps the intrinsic on: every argument
    // then went through the lazy per-use load below.  That was not a style
    // problem -- the lazy shape is what produced the 148 four-word tuple spills
    // (33208 B, 4135 lines) in the MMA family, while the intrinsic shape is the
    // ~20 KB form that lifts the reads into the work-group preheader.
    if ((KernelArgumentBase || Dynamic) && KernargIntrinsic) {
      const DataLayout &Layout = F.getParent()->getDataLayout();
      SmallVector<uint64_t, 16> Offsets;
      uint64_t Offset = 0;
      for (const Argument &Arg : F.args()) {
        Align Alignment = Layout.getABITypeAlign(Arg.getType());
        uint64_t Size = Layout.getTypeAllocSize(Arg.getType()).getFixedValue();
        if (Arg.hasByValAttr()) {
          Size = Layout
                     .getTypeAllocSize(
                         Arg.getAttribute(Attribute::ByVal).getValueAsType())
                     .getFixedValue();
          Alignment = Align(Size);
        }
        Offset = alignTo(Offset, Alignment);
        Offsets.push_back(Offset);
        Offset += Size;
      }
      unsigned Used = 0;
      bool Simple = true;
      for (const Argument &Arg : F.args()) {
        if (Arg.use_empty())
          continue;
        ++Used;
        Type *Ty = Arg.getType();
        if (Ty->isVectorTy() || Arg.hasByValAttr())
          Simple = false;
      }
      if (Simple && Used <= 8) {
        Function *Read = Intrinsic::getOrInsertDeclaration(
            F.getParent(), Intrinsic::lggpu_opencl_kernarg);
        IRBuilder<> B(&*F.getEntryBlock().getFirstInsertionPt());
        for (unsigned i = 0; i < F.arg_size(); ++i) {
          Argument *Arg = F.getArg(i);
          if (Arg->use_empty())
            continue;
          Type *Ty = Arg->getType();
          Value *Word = B.CreateCall(Read, B.getInt32(uint32_t(Offsets[i])));
          // The read is from the shared argument record; see LGGPUUniformMD.
          markLGGPUUniform(cast<Instruction>(Word));
          Value *Value = nullptr;
          if (Ty->isPointerTy()) {
            Value = B.CreateIntToPtr(Word, Ty);
            // Buffer arguments are 4096-byte aligned (lggpu_resource.c:61
            // allocates every resource with `uint32_t alignment = 4096`), and
            // the pointer above is such a buffer's base.  The parameter
            // attribute that said so is gone by now -- this call replaced the
            // argument -- so the fact is re-stated as an assumption the
            // optimiser can still see.  Without it, an address derived from a
            // runtime index looks 4-aligned and the wide-load merge declines.
            auto *AsInt = B.CreatePtrToInt(Value, B.getInt64Ty());
            auto *Masked = B.CreateAnd(AsInt, B.getInt64(15));
            B.CreateAssumption(B.CreateICmpEQ(Masked, B.getInt64(0)));
          } else if (Ty->isIntegerTy(64))
            Value = Word;
          else if (Ty->isIntegerTy(32) || Ty->isIntegerTy(16) ||
                   Ty->isIntegerTy(8))
            Value = B.CreateTrunc(Word, Ty);
          else if (Ty->isFloatTy())
            Value = B.CreateBitCast(B.CreateTrunc(Word, B.getInt32Ty()), Ty);
          else if (Ty->isDoubleTy())
            Value = B.CreateBitCast(Word, Ty);
          if (!Value)
            reportUnsupported(F,
                              "LGGPU kernarg intrinsic: unsupported argument");
          Arg->replaceAllUsesWith(Value);
        }
      }
    }
    if (KernelArgumentBase || Dynamic) {
      // ABI 6: one runtime base value, shared by every argument read below.
      // Static mode keeps the compile-time constants it always had, so the
      // default path is untouched.
      Value *DynamicBase = nullptr;
      // Created lazily.  With -lggpu-opencl-kernarg-intrinsic every argument is
      // read through llvm.lggpu.opencl.kernarg, whose address the selector
      // materialises itself, so an eagerly created base would leave a
      // side-effecting getsgpr(s6:s7) pair that nothing reads.
      auto dynamicBase = [&]() -> Value * {
        if (!DynamicBase) {
          IRBuilder<> EntryBuilder(&*F.getEntryBlock().getFirstInsertionPt());
          DynamicBase = createLGGPUDynamicKernargBase(EntryBuilder);
        }
        return DynamicBase;
      };
      // Static mode: a constant absolute address, exactly as before. ABI 6: the
      // argument record's offset inside the page the dispatch preloaded, so the
      // code object is independent of which kernarg slot the launcher fills.
      // s6:s7 is the *page* base (0x700010000); the record starts at
      // KernargOffset (0x800) inside it, which is the offset the geometry
      // record and the selector's intrinsic path both add.  Leaving it out read
      // arguments from page+0, where the launcher's hidden grid/work-group
      // block lives, and went unnoticed only because that launcher copies the
      // blob to both addresses.
      auto argumentAddress = [&](IRBuilder<> &B, uint64_t Byte) -> Value * {
        if (Dynamic) {
          Value *Base = dynamicBase();
          // The base is created at the top of the entry block. A builder that
          // was placed at that same point would insert the address *before* the
          // base it uses, so move it just past the base. A builder sitting at a
          // later use site already dominates the base and stays where it is.
          if (auto *BaseInst = dyn_cast<Instruction>(Base)) {
            BasicBlock *BB = B.GetInsertBlock();
            BasicBlock::iterator It = B.GetInsertPoint();
            const bool BeforeBase = BB == BaseInst->getParent() &&
                                    (It == BB->end() || &*It == BaseInst ||
                                     !BaseInst->comesBefore(&*It));
            if (BeforeBase)
              B.SetInsertPoint(BaseInst->getNextNode());
          }
          // One shared base, created once at the top of the entry block.
          // Re-reading the pair per use was measured too: it bloats the image
          // (31528 B, 148 sm spills) and lands in the same slow shape, so the
          // base stays a single value.
          return B.CreateAdd(Base, B.getInt64(KernargOffset + Byte));
        }
        return ConstantInt::get(Type::getInt64Ty(F.getContext()),
                                KernelArgumentBase + Byte);
      };
      const DataLayout &Layout = F.getParent()->getDataLayout();
      SmallVector<uint64_t, 16> Offsets;
      uint64_t Offset = 0;
      for (const Argument &Arg : F.args()) {
        Align Alignment = Layout.getABITypeAlign(Arg.getType());
        uint64_t Size = Layout.getTypeAllocSize(Arg.getType()).getFixedValue();
        if (Arg.hasByValAttr()) {
          // A by-value struct is copied inline: its own size, not the pointer,
          // is what the record holds. The launcher aligns such a record to its
          // (power-of-two) size, so both sides agree without a second table.
          Size = Layout
                     .getTypeAllocSize(
                         Arg.getAttribute(Attribute::ByVal).getValueAsType())
                     .getFixedValue();
          Alignment = Align(Size);
        }
        Offset = alignTo(Offset, Alignment);
        Offsets.push_back(Offset);
        Offset += Size;
      }
      for (unsigned i = 0; i < F.arg_size(); ++i) {
        Argument *Arg = F.getArg(i);
        if (Arg->use_empty())
          continue;
        Type *Ty = Arg->getType();
        if (!(Ty->isPointerTy() || Ty->isIntegerTy(8) || Ty->isIntegerTy(16) ||
              Ty->isIntegerTy(32) || Ty->isIntegerTy(64) || Ty->isFloatTy() ||
              Ty->isDoubleTy() || Ty->isVectorTy()))
          continue; // the selector reports a used unsupported type by name
        uint64_t Byte = Offsets[i];
        if (Arg->hasByValAttr()) {
          // The struct's bytes are the argument: point the parameter at them
          // and let the existing loads read the fields in place.
          IRBuilder<> B(&*F.getEntryBlock().getFirstInsertionPt());
          Value *Address = argumentAddress(B, Byte);
          Value *Ptr = B.CreateIntToPtr(Address, Ty);
          Arg->replaceAllUsesWith(Ptr);
          // The struct lives in the shared argument record; its field loads are
          // the same for every work-item.
          markLGGPUUniformLoads(Ptr);
          continue;
        }
        Align LoadAlign = Layout.getABITypeAlign(Ty);
        // A pointer argument becomes one value, materialised in the entry
        // block, and every use shares it.
        //
        // Two facts depend on that.  LGGPUWideLoad merges four adjacent i32
        // loads only when they share a base with constant offsets, so a fresh
        // reload per use makes every use a different base and the merge can
        // never fire.  And its alignment gate reads the promise from an
        // `llvm.assume` of the shape `(ptrtoint p & 15) == 0`
        // (LGGPUWideLoad.cpp:170-193), which has to name the same value the
        // loads use.  Both were lost when this path started reloading the
        // pointer word per use.
        //
        // The promise itself is the driver's: every buffer is page-aligned
        // (lggpu_resource.c:61 asks for 4096), which is the same claim the
        // align attribute above makes on the argument.
        if (Ty->isPointerTy()) {
          IRBuilder<> B(&*F.getEntryBlock().getFirstInsertionPt());
          Value *Address = argumentAddress(B, Byte);
          Value *Ptr = B.CreateIntToPtr(Address, B.getPtrTy());
          LoadInst *Load = B.CreateLoad(Ty, Ptr);
          Load->setAlignment(LoadAlign);
          // Read from the shared argument record: uniform across the group.
          markLGGPUUniform(Load);
          Value *AsInt = B.CreatePtrToInt(Load, B.getInt64Ty());
          B.CreateAssumption(B.CreateICmpEQ(B.CreateAnd(AsInt, B.getInt64(15)),
                                            B.getInt64(0)));
          Arg->replaceAllUsesWith(Load);
          continue;
        }
        // Scalar arguments keep the per-use reload: they are never a memory
        // base, so nothing needs a shared value, and keeping their live ranges
        // short is the reason this shape exists.
        while (!Arg->use_empty()) {
          Use &U = *Arg->use_begin();
          auto *User = cast<Instruction>(U.getUser());
          Instruction *Insert = User;
          if (auto *Phi = dyn_cast<PHINode>(User))
            Insert = Phi->getIncomingBlock(U)->getTerminator();
          IRBuilder<> B(Insert);
          Value *Address = argumentAddress(B, Byte);
          Value *Ptr = B.CreateIntToPtr(Address, B.getPtrTy());
          LoadInst *Load = B.CreateLoad(Ty, Ptr);
          Load->setAlignment(LoadAlign);
          // Every lane re-reads the same argument word: uniform by contract.
          markLGGPUUniform(Load);
          U.set(Load);
        }
      }
    }
    // SelectionDAG may turn a small memcpy/memset into a libcall, which is
    // invalid for a non-zero address space (and this backend has no call ABI).
    // Expand them into plain loads and stores instead; the private-memory
    // rewrite above already turned a private buffer into a pool address.
    {
      SmallVector<CallInst *, 4> MemoryOps;
      for (Instruction &I : instructions(F)) {
        auto *Call = dyn_cast<CallInst>(&I);
        Function *Callee = Call ? Call->getCalledFunction() : nullptr;
        if (!Callee)
          continue;
        switch (Callee->getIntrinsicID()) {
        case Intrinsic::memcpy:
        case Intrinsic::memmove:
          // A forward copy is used for both; overlapping moves are not
          // modelled (the constant-length loops seen in kernels copy between
          // disjoint objects).
        case Intrinsic::memset:
          MemoryOps.push_back(Call);
          break;
        default:
          break;
        }
      }
      for (CallInst *Call : MemoryOps) {
        Intrinsic::ID MemoryID = Call->getCalledFunction()->getIntrinsicID();
        bool IsSet = MemoryID == Intrinsic::memset;
        Value *Dst = Call->getArgOperand(0);
        Value *SrcOrVal = Call->getArgOperand(1);
        auto *Len = dyn_cast<ConstantInt>(Call->getArgOperand(2));
        if (!Len)
          reportUnsupported(
              F,
              "native OpenCL variable-length memcpy/memset is not implemented");
        uint64_t N = Len->getZExtValue();
        if (N > 65536)
          reportUnsupported(F, "native OpenCL memcpy/memset is too large");
        IRBuilder<> B(Call);
        uint64_t Off = 0;
        if (IsSet) {
          auto *Val = dyn_cast<ConstantInt>(SrcOrVal);
          if (!Val)
            reportUnsupported(
                F,
                "native OpenCL memset with a runtime value is not implemented");
          uint8_t Byte = uint8_t(Val->getZExtValue());
          uint32_t Word = Byte * 0x01010101u;
          for (; Off + 4 <= N; Off += 4) {
            Value *Ptr = B.CreateGEP(B.getInt8Ty(), Dst, B.getInt64(Off));
            // Same align-1 rule as the memcpy words: the destination may start
            // at an odd offset.
            StoreInst *S = B.CreateStore(
                B.getInt32(Word), B.CreatePointerCast(Ptr, B.getPtrTy()));
            S->setAlignment(Align(1));
          }
          for (; Off < N; ++Off) {
            Value *Ptr = B.CreateGEP(B.getInt8Ty(), Dst, B.getInt64(Off));
            B.CreateStore(B.getInt8(Byte), Ptr);
          }
        } else {
          for (; Off + 4 <= N; Off += 4) {
            Value *SrcP = B.CreateGEP(B.getInt8Ty(), SrcOrVal, B.getInt64(Off));
            Value *DstP = B.CreateGEP(B.getInt8Ty(), Dst, B.getInt64(Off));
            // The byte loop may start at an odd offset: state align 1 so the
            // DAG cannot assume the natural word alignment and round it.
            LoadInst *L = B.CreateLoad(B.getInt32Ty(),
                                       B.CreatePointerCast(SrcP, B.getPtrTy()));
            L->setAlignment(Align(1));
            StoreInst *S =
                B.CreateStore(L, B.CreatePointerCast(DstP, B.getPtrTy()));
            S->setAlignment(Align(1));
          }
          for (; Off < N; ++Off) {
            Value *SrcP = B.CreateGEP(B.getInt8Ty(), SrcOrVal, B.getInt64(Off));
            Value *DstP = B.CreateGEP(B.getInt8Ty(), Dst, B.getInt64(Off));
            B.CreateStore(B.CreateLoad(B.getInt8Ty(), SrcP), DstP);
          }
        }
        Call->eraseFromParent();
      }
    }
    // The DAG splits an unaligned 32-bit store into two 16-bit stores and the
    // high half ends up at the low address with the low half lost (seen with
    // an align-1 store at dst+2). Rewrite unaligned integer accesses wider
    // than a byte into per-byte accesses so the split never happens.
    {
      SmallVector<Instruction *, 16> Unaligned;
      for (Instruction &I : instructions(F)) {
        if (auto *LI = dyn_cast<LoadInst>(&I)) {
          Type *T = LI->getType();
          if (T->isIntegerTy() && T->getIntegerBitWidth() > 8 &&
              LI->getAlign().value() < T->getPrimitiveSizeInBits() / 8)
            Unaligned.push_back(&I);
        } else if (auto *SI = dyn_cast<StoreInst>(&I)) {
          Type *T = SI->getValueOperand()->getType();
          if (T->isIntegerTy() && T->getIntegerBitWidth() > 8 &&
              SI->getAlign().value() < T->getPrimitiveSizeInBits() / 8)
            Unaligned.push_back(&I);
        }
      }
      for (Instruction *I : Unaligned) {
        if (auto *LI = dyn_cast<LoadInst>(I)) {
          Type *T = LI->getType();
          unsigned Bytes = T->getPrimitiveSizeInBits() / 8;
          IRBuilder<> B(LI);
          // Assemble in a 32-bit (or 64-bit) accumulator: the i16 model
          // rejects shifts on i16 values.
          Type *AccTy =
              T->getIntegerBitWidth() <= 32 ? B.getInt32Ty() : B.getInt64Ty();
          Value *Acc = nullptr;
          for (unsigned Byte = 0; Byte < Bytes; ++Byte) {
            Value *Ptr = B.CreateGEP(B.getInt8Ty(), LI->getPointerOperand(),
                                     B.getInt64(Byte));
            LoadInst *L = B.CreateLoad(B.getInt8Ty(), Ptr);
            L->setAlignment(Align(1));
            Value *Wide = B.CreateZExt(L, AccTy);
            if (!Acc)
              Acc = Wide;
            else
              Acc = B.CreateOr(Acc, B.CreateShl(Wide, 8 * Byte));
          }
          if (Acc->getType() != T)
            Acc = B.CreateTrunc(Acc, T);
          LI->replaceAllUsesWith(Acc);
          LI->eraseFromParent();
        } else {
          auto *SI = cast<StoreInst>(I);
          Value *Val = SI->getValueOperand();
          Type *T = Val->getType();
          unsigned Bytes = T->getPrimitiveSizeInBits() / 8;
          IRBuilder<> B(SI);
          Type *AccTy =
              T->getIntegerBitWidth() <= 32 ? B.getInt32Ty() : B.getInt64Ty();
          Value *Wide =
              Val->getType() == AccTy ? Val : B.CreateZExt(Val, AccTy);
          for (unsigned Byte = 0; Byte < Bytes; ++Byte) {
            Value *Ptr = B.CreateGEP(B.getInt8Ty(), SI->getPointerOperand(),
                                     B.getInt64(Byte));
            Value *Part =
                B.CreateTrunc(B.CreateLShr(Wide, 8 * Byte), B.getInt8Ty());
            StoreInst *S = B.CreateStore(Part, Ptr);
            S->setAlignment(Align(1));
          }
          SI->eraseFromParent();
        }
      }
    }
    // Switch instructions (clang turns long if/else chains into switches) are
    // lowered to conditional branch chains: the SIMT pass and the selector
    // only model branch/return control flow.
    {
      SmallVector<SwitchInst *, 4> Switches;
      for (BasicBlock &BB : F)
        if (auto *SI = dyn_cast<SwitchInst>(BB.getTerminator()))
          Switches.push_back(SI);
      for (SwitchInst *SI : Switches) {
        BasicBlock *Head = SI->getParent();
        BasicBlock *Default = SI->getDefaultDest();
        Value *Cond = SI->getCondition();
        SmallVector<std::pair<ConstantInt *, BasicBlock *>, 8> Cases;
        for (auto &Case : SI->cases())
          Cases.push_back({Case.getCaseValue(), Case.getCaseSuccessor()});
        // Rewrite phi incoming edges from Head to the new comparison blocks.
        SmallVector<BasicBlock *, 8> NewBlocks;
        BasicBlock *Next = nullptr;
        for (unsigned I = Cases.size(); I-- > 0;) {
          BasicBlock *Cmp =
              BasicBlock::Create(F.getContext(), "switch.cmp", &F, Next);
          NewBlocks.push_back(Cmp);
          IRBuilder<> CB(Cmp);
          Value *IsCase = CB.CreateICmpEQ(Cond, Cases[I].first);
          CB.CreateCondBr(IsCase, Cases[I].second, Next ? Next : Default);
          Next = Cmp;
        }
        if (NewBlocks.empty()) {
          // A switch with no cases is a plain branch to the default.
          IRBuilder<> HB(Head);
          HB.CreateBr(Default);
          SI->eraseFromParent();
          continue;
        }
        // The first comparison block is reached from Head directly; its own
        // block was created before the previous one in program order.
        BasicBlock *First = Next;
        // Fix phi nodes: each case target that used to take an edge from Head
        // now takes it from the corresponding comparison block.
        for (unsigned I = 0; I < Cases.size(); ++I) {
          BasicBlock *Target = Cases[I].second;
          BasicBlock *From = nullptr;
          // NewBlocks was filled in reverse case order.
          unsigned Index = Cases.size() - 1 - I;
          From = NewBlocks[Index];
          for (PHINode &Phi : Target->phis())
            for (unsigned In = 0; In < Phi.getNumIncomingValues(); ++In)
              if (Phi.getIncomingBlock(In) == Head) {
                Phi.setIncomingBlock(In, From);
                break;
              }
        }
        // The default target now takes its edge from the last comparison
        // block in the chain, not from Head.
        for (PHINode &Phi : Default->phis())
          for (unsigned In = 0; In < Phi.getNumIncomingValues(); ++In)
            if (Phi.getIncomingBlock(In) == Head) {
              Phi.setIncomingBlock(In, NewBlocks.front());
              break;
            }
        IRBuilder<> HB(Head);
        HB.CreateBr(First);
        SI->eraseFromParent();
      }
    }
    // The backend models casts out of i8 into a register-width integer, not an
    // i8 -> i16 cast. Express the half-width result through i32 (the trunc back
    // to i16 is modelled). Clang emits these for (short4)char conversions.
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      auto *CI = dyn_cast<CastInst>(&I);
      if (!CI || !CI->getSrcTy()->isIntegerTy(8) ||
          !CI->getDestTy()->isIntegerTy(16))
        continue;
      IRBuilder<> B(CI);
      Value *Wide = nullptr;
      if (isa<SExtInst>(CI))
        Wide = B.CreateSExt(CI->getOperand(0), B.getInt32Ty());
      else if (isa<ZExtInst>(CI))
        Wide = B.CreateZExt(CI->getOperand(0), B.getInt32Ty());
      if (!Wide)
        continue;
      CI->replaceAllUsesWith(B.CreateTrunc(Wide, B.getInt16Ty()));
      CI->eraseFromParent();
    }
    // Float <-> i16 conversions: the backend models them only at register
    // width, so convert through i32 (the i16 step is a cast the model allows).
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      IRBuilder<> B(&I);
      if (auto *CI = dyn_cast<SIToFPInst>(&I)) {
        if (!CI->getOperand(0)->getType()->isIntegerTy() ||
            CI->getOperand(0)->getType()->getIntegerBitWidth() >= 32)
          continue;
        Value *Wide = B.CreateSExt(CI->getOperand(0), B.getInt32Ty());
        CI->replaceAllUsesWith(B.CreateSIToFP(Wide, CI->getType()));
        CI->eraseFromParent();
        continue;
      }
      if (auto *CI = dyn_cast<UIToFPInst>(&I)) {
        if (!CI->getOperand(0)->getType()->isIntegerTy() ||
            CI->getOperand(0)->getType()->getIntegerBitWidth() >= 32)
          continue;
        Value *Wide = B.CreateZExt(CI->getOperand(0), B.getInt32Ty());
        CI->replaceAllUsesWith(B.CreateUIToFP(Wide, CI->getType()));
        CI->eraseFromParent();
        continue;
      }
      if (auto *CI = dyn_cast<FPToSIInst>(&I)) {
        if (!CI->getType()->isIntegerTy() ||
            CI->getType()->getIntegerBitWidth() >= 32)
          continue;
        Value *Wide = B.CreateFPToSI(CI->getOperand(0), B.getInt32Ty());
        CI->replaceAllUsesWith(B.CreateTrunc(Wide, CI->getType()));
        CI->eraseFromParent();
        continue;
      }
      if (auto *CI = dyn_cast<FPToUIInst>(&I)) {
        if (!CI->getType()->isIntegerTy() ||
            CI->getType()->getIntegerBitWidth() >= 32)
          continue;
        Value *Wide = B.CreateFPToUI(CI->getOperand(0), B.getInt32Ty());
        CI->replaceAllUsesWith(B.CreateTrunc(Wide, CI->getType()));
        CI->eraseFromParent();
        continue;
      }
    }
    // The symmetric narrowing (trunc i16 -> i8) is not modelled either; the
    // low byte is unchanged by widening the source first.
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      auto *CI = dyn_cast<TruncInst>(&I);
      if (!CI || !CI->getSrcTy()->isIntegerTy(16) ||
          !CI->getDestTy()->isIntegerTy(8))
        continue;
      IRBuilder<> B(CI);
      Value *Wide = B.CreateZExt(CI->getOperand(0), B.getInt32Ty());
      CI->replaceAllUsesWith(B.CreateTrunc(Wide, B.getInt8Ty()));
      CI->eraseFromParent();
    }

    // Scalarise narrow vector values now that the argument records are
    // known: the generic check below would otherwise reject every char/short
    // vector kernel even when it is only moving bytes.
    lggpuScalarizeVectorValues(F, F.getParent()->getDataLayout(),
                               KernelArgumentBase);
    // Vector casts are expanded into scalar ones just above, so the signed
    // 64-bit split runs after scalarisation to see every i64 -> f32 cast.
    // i64 -> f32 has no conversion row of its own: the selector rebuilds the
    // unsigned form (hi * 2^32 + lo) out of the two 32-bit rows. The signed
    // form is split here, because |x| needs an i64 negation the selector has
    // no rule for: (x ^ (x >>a 63)) - (x >>a 63) is |x| and the sign moves
    // into the f32 sign bit.
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      auto *CI = dyn_cast<SIToFPInst>(&I);
      if (!CI || !CI->getOperand(0)->getType()->isIntegerTy(64) ||
          !CI->getType()->isFloatTy())
        continue;
      IRBuilder<> B(CI);
      Value *Source = CI->getOperand(0);
      Value *Mask = B.CreateAShr(Source, 63);
      Value *Magnitude = B.CreateSub(B.CreateXor(Source, Mask), Mask);
      Value *MagnitudeF = B.CreateUIToFP(Magnitude, B.getFloatTy());
      Value *SignBit = B.CreateAnd(B.CreateTrunc(Mask, B.getInt32Ty()),
                                   B.getInt32(0x80000000u));
      Value *Bits =
          B.CreateOr(B.CreateBitCast(MagnitudeF, B.getInt32Ty()), SignBit);
      CI->replaceAllUsesWith(B.CreateBitCast(Bits, B.getFloatTy()));
      CI->eraseFromParent();
    }
    // The selector has conversion rows only between 32-bit integers/floats.
    // i64 -> f32 is the one 64-bit pair it can build out of those rows, so it
    // stays allowed; the rest are refused by name instead of letting
    // SelectionDAG abort on a node it cannot select.
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      auto *CI = dyn_cast<CastInst>(&I);
      if (!CI)
        continue;
      bool ToFP = isa<SIToFPInst>(CI) || isa<UIToFPInst>(CI);
      Type *IntTy = ToFP ? CI->getOperand(0)->getType() : CI->getType();
      Type *FpTy = ToFP ? CI->getType() : CI->getOperand(0)->getType();
      if (ToFP && IntTy->isIntegerTy(64) && FpTy->isFloatTy())
        continue;
      if (!ToFP && IntTy->isIntegerTy(64) && FpTy->isFloatTy()) {
        // float -> i64 rebuilds the integer from the value's own fields; see
        // lggpuF32ToI64. Both the signed and unsigned forms are exact.
        IRBuilder<> B(CI);
        Value *Expanded =
            lggpuF32ToI64(B, CI->getOperand(0), isa<FPToSIInst>(CI));
        CI->replaceAllUsesWith(Expanded);
        CI->eraseFromParent();
        continue;
      }
      if (IntTy->isIntegerTy(64) && FpTy->isFloatingPointTy())
        reportUnsupported(F, "native OpenCL 64-bit integer <-> float "
                             "conversion is not implemented");
    }

    // The catalogue has no half arithmetic rows (only conversions and
    // compares), so emulate f16 arithmetic through f32: extend, operate,
    // truncate. The result is rounded once more than an f16 native op would,
    // which OpenCL permits.
    {
      SmallVector<Instruction *, 8> HalfOps;
      for (Instruction &I : instructions(F))
        if (I.getType()->isHalfTy() &&
            (isa<BinaryOperator>(I) ||
             (isa<UnaryOperator>(I) &&
              cast<UnaryOperator>(I).getOpcode() == Instruction::FNeg)))
          HalfOps.push_back(&I);
      for (Instruction *I : HalfOps) {
        IRBuilder<> B(I);
        Value *T = nullptr;
        if (auto *BO = dyn_cast<BinaryOperator>(I)) {
          Value *L = B.CreateFPExt(BO->getOperand(0), B.getFloatTy());
          Value *R = B.CreateFPExt(BO->getOperand(1), B.getFloatTy());
          T = B.CreateFPTrunc(B.CreateBinOp(BO->getOpcode(), L, R),
                              B.getHalfTy());
        } else {
          Value *V = B.CreateFPExt(I->getOperand(0), B.getFloatTy());
          T = B.CreateFPTrunc(B.CreateFNeg(V), B.getHalfTy());
        }
        I->replaceAllUsesWith(T);
        I->eraseFromParent();
      }
    }
    SmallVector<CallInst *, 8> Calls;
    SmallVector<CallInst *, 4> AsyncCopies;
    // The optimizer specializes libclc's async copy definitions: the constant
    // element count and the zero event are folded into the body, which then
    // takes only the two pointers. A specialized body is already the copy loop
    // in plain IR, so inline it before the call scan sees it -- the call has no
    // arity the lowering could use, and this backend has no general call ABI.
    SmallVector<CallInst *, 4> SpecializedCopies;
    for (Instruction &I : instructions(F)) {
      auto *Call = dyn_cast<CallInst>(&I);
      if (!Call || !Call->getCalledFunction())
        continue;
      StringRef Name = Call->getCalledFunction()->getName();
      bool Strided = Name.starts_with("_Z29async_work_group_strided_copy");
      if (!Strided && !Name.starts_with("_Z21async_work_group_copy"))
        continue;
      unsigned Expected = Strided ? 5 : 4;
      if (Call->arg_size() >= Expected - 1 ||
          Call->getCalledFunction()->isDeclaration())
        continue;
      SpecializedCopies.push_back(Call);
    }
    bool InlinedCopy = false;
    SmallPtrSet<Function *, 4> SpecializedCallees;
    for (CallInst *Call : SpecializedCopies) {
      if (!Call->getParent())
        continue;
      SpecializedCallees.insert(Call->getCalledFunction());
      InlineFunctionInfo IFI;
      if (!InlineFunction(*Call, IFI).isSuccess())
        reportUnsupported(
            F, "LGGPU OpenCL async copy specialization could not be inlined");
      InlinedCopy = true;
    }
    // The specialized definition is dead once every call site is inlined; this
    // backend compiles every function in the module, and the leftover body
    // would reach the call lowering it cannot implement.
    for (Function *Callee : SpecializedCallees)
      if (Callee->getParent() && Callee->use_empty() &&
          !Callee->isDeclaration() &&
          Callee->getCallingConv() != CallingConv::SPIR_KERNEL)
        Callee->eraseFromParent();

    // Event handles carry no meaning on this path: every copy is synchronous
    // and wait_group_events is a no-op, so no event value survives. Drop them
    // before the state machine starts threading them through selects -- an
    // opaque target type has no row in the DAG builder and the select would
    // reach SelectionDAGBuilder::visitSelect as an unsupported value type.
    auto IsEventType = [](Type *T) {
      if (auto *TET = dyn_cast<TargetExtType>(T))
        return TET->getName() == "spirv.Event";
      return false;
    };
    bool DroppedCopy = false;
    SmallVector<CallInst *, 4> Waits;
    for (Instruction &I : instructions(F)) {
      auto *Call = dyn_cast<CallInst>(&I);
      if (Call && Call->getCalledFunction() &&
          Call->getCalledFunction()->getName().starts_with(
              "_Z17wait_group_events"))
        Waits.push_back(Call);
    }
    for (CallInst *Call : Waits) {
      Call->eraseFromParent();
      DroppedCopy = true;
    }
    for (bool Erased = true; Erased;) {
      Erased = false;
      SmallVector<Instruction *, 4> Events;
      for (Instruction &I : instructions(F))
        if (IsEventType(I.getType()) ||
            (isa<StoreInst>(I) &&
             IsEventType(cast<StoreInst>(I).getValueOperand()->getType())))
          Events.push_back(&I);
      for (Instruction *I : Events) {
        if (!I->use_empty())
          I->replaceAllUsesWith(PoisonValue::get(I->getType()));
        I->eraseFromParent();
        Erased = DroppedCopy = true;
      }
      // The frame slot that held the handle is dead once the store is gone.
      SmallVector<Instruction *, 4> Slots;
      for (Instruction &I : instructions(F))
        if (auto *AI = dyn_cast<AllocaInst>(&I))
          if (IsEventType(AI->getAllocatedType()))
            Slots.push_back(AI);
      for (Instruction *I : Slots) {
        if (!I->use_empty())
          continue;
        I->eraseFromParent();
        Erased = DroppedCopy = true;
      }
    }

    // A narrow vector that only ever moves from a load straight into a store is
    // a byte/word copy wearing a vector type: libclc's async copy loop becomes
    // exactly that when the driver specializes it for a constant element count
    // (2026-11-01, "narrow vector values are not implemented"). Split such a
    // copy into one scalar load and store per lane so the value never becomes a
    // vector. Any other narrow vector still fails closed below.
    {
      SmallVector<LoadInst *, 4> Split;
      for (Instruction &I : instructions(F)) {
        auto *Load = dyn_cast<LoadInst>(&I);
        if (!Load || !Load->isSimple() || !narrowVector(Load->getType()))
          continue;
        Type *Ty = Load->getType();
        FixedVectorType *Vec = dyn_cast<FixedVectorType>(Ty);
        if (!Vec)
          continue;
        unsigned Lanes = Vec->getNumElements();
        auto *Elt = dyn_cast<IntegerType>(Vec->getElementType());
        if (!Elt)
          continue;
        unsigned Bits = Elt->getBitWidth();
        if (Bits % 8 || Lanes * Bits > 64)
          continue;
        SmallVector<StoreInst *, 4> Stores;
        bool AllCopies = true;
        for (User *U : Load->users()) {
          auto *Store = dyn_cast<StoreInst>(U);
          if (!Store || !Store->isSimple() ||
              Store->getValueOperand() != Load ||
              Store->getValueOperand()->getType() != Ty) {
            AllCopies = false;
            break;
          }
          Stores.push_back(Store);
        }
        if (!AllCopies || Stores.empty())
          continue;
        Split.push_back(Load);
      }
      for (LoadInst *Load : Split) {
        auto *Vec = cast<FixedVectorType>(Load->getType());
        unsigned Lanes = Vec->getNumElements();
        unsigned Bits = cast<IntegerType>(Vec->getElementType())->getBitWidth();
        unsigned LaneBytes = Bits / 8;
        // One lane-sized load per element: a wide load plus a shift would need
        // i16/i32 shift rows in the SIMT lowering, and the i16 shift has no
        // model there ("phase 2 does not model this i16 operation: lshr").
        IRBuilder<> B(Load);
        Type *LaneType = B.getIntNTy(Bits);
        Value *Src = Load->getPointerOperand();
        SmallVector<Value *, 8> LaneValues;
        for (unsigned Lane = 0; Lane != Lanes; ++Lane)
          LaneValues.push_back(B.CreateAlignedLoad(
              LaneType,
              B.CreateGEP(B.getInt8Ty(), Src, B.getInt64(Lane * LaneBytes)),
              Align(1)));
        SmallVector<StoreInst *, 4> Stores;
        for (User *U : Load->users())
          Stores.push_back(cast<StoreInst>(U));
        for (StoreInst *Store : Stores) {
          IRBuilder<> SB(Store);
          Value *Dst = Store->getPointerOperand();
          for (unsigned Lane = 0; Lane != Lanes; ++Lane)
            SB.CreateAlignedStore(LaneValues[Lane],
                                  SB.CreateGEP(SB.getInt8Ty(), Dst,
                                               SB.getInt64(Lane * LaneBytes)),
                                  Align(1));
          Store->eraseFromParent();
        }
        Load->eraseFromParent();
      }
    }

    SmallVector<CallInst *, 4> EraseCalls;
    // Values produced by the offset-carrying buffer rows are one native 128-bit
    // register, not a per-lane vector: the load is a single instruction and its
    // consumers extract words by index.  Collect them so the operand walk below
    // does not try to split them into lanes.
    SmallPtrSet<Value *, 8> NativeWideRows;
    auto IsNativeWideRow = [](const Value *V) -> bool {
      if (auto *CB = dyn_cast<CallInst>(V))
        if (const Function *Callee = CB->getCalledFunction()) {
          StringRef N = Callee->getName();
          return N == "llvm.lggpu.load.buffer.b128.off" ||
                 N == "llvm.lggpu.load.scalar.flat.w4" ||
                 N == "llvm.lggpu.load.scalar.flat.w8" ||
                 N == "llvm.lggpu.load.scalar.flat.w16" ||
                 N == "llvm.lggpu.buffer.descriptor" ||
                 N == "llvm.lggpu.buffer.descriptor64";
        }
      return false;
    };
    for (Instruction &I : instructions(F)) {
      if (IsNativeWideRow(&I))
        NativeWideRows.insert(&I);
      if (isa<AllocaInst>(I))
        reportUnsupported(
            F, "native OpenCL private memory (alloca) is not implemented");
      // The buffer rows that carry an immediate byte offset return the 128-bit
      // operand itself.  That is the same shape as
      // the vector loads this pass already lets through, not a per-lane vector
      // value the lane map has to split, so it is exempt here.
      bool IsLGGPUBufferRow = false;
      if (auto *CB = dyn_cast<CallInst>(&I))
        if (const Function *Callee = CB->getCalledFunction())
          IsLGGPUBufferRow =
              Callee->getName() == "llvm.lggpu.load.buffer.b128.off" ||
              Callee->getName() == "llvm.lggpu.buffer.descriptor" ||
              Callee->getName() == "llvm.lggpu.buffer.descriptor64";
      if (narrowVector(I.getType()) && !IsLGGPUBufferRow)
        reportUnsupported(
            F, "native OpenCL narrow vector values are not implemented");
      for (const Use &Operand : I.operands())
        if (narrowVector(Operand->getType()) && !IsLGGPUBufferRow &&
            !NativeWideRows.count(Operand->stripPointerCasts()))
          reportUnsupported(
              F, "native OpenCL narrow vector values are not implemented");
      auto *Call = dyn_cast<CallInst>(&I);
      if (!Call || !Call->getCalledFunction())
        continue;
      StringRef Name = Call->getCalledFunction()->getName();
      if (NativeGeometry &&
          (Name == "_Z7barrierj" || Name == "_Z18work_group_barrierj" ||
           Name == "_Z18work_group_barrierj12memory_scope"))
        Calls.push_back(Call);
      else if (Name.starts_with("_Z17wait_group_events"))
        // The copy is synchronous, so waiting for it is a no-op.
        EraseCalls.push_back(Call);
      else if (Name.starts_with("_Z21async_work_group_copy") ||
               Name.starts_with("_Z29async_work_group_strided_copy"))
        AsyncCopies.push_back(Call);
      else if (Name == "_Z13get_global_idj" || Name == "_Z12get_local_idj" ||
               Name == "_Z12get_group_idj" || Name == "_Z12get_work_dimv" ||
               (NativeGeometry && (Name == "_Z15get_global_sizej" ||
                                   Name == "_Z14get_local_sizej" ||
                                   Name == "_Z23get_enqueued_local_sizej" ||
                                   Name == "_Z14get_num_groupsj" ||
                                   Name == "_Z17get_global_offsetj")))
        Calls.push_back(Call);
      else if (Call->getCalledFunction()->getIntrinsicID() ==
               Intrinsic::prefetch)
        // Prefetch is a hint with no architectural effect; a no-op is a valid
        // implementation and keeps the SIMT pass from treating it as a load.
        EraseCalls.push_back(Call);
      else if (!Call->getCalledFunction()->isIntrinsic())
        // This backend has no general call ABI. Refuse before SelectionDAG
        // tries to construct an unsupported libcall and reaches an assertion.
        reportUnsupported(F, Twine("LGGPU OpenCL call is not implemented: ") +
                                 Name);
    }
    for (CallInst *Call : Calls) {
      StringRef Name = Call->getCalledFunction()->getName();
      if (Name == "_Z7barrierj" ||
          Name.starts_with("_Z18work_group_barrierj")) {
        unsigned Args = Name.ends_with("12memory_scope") ? 2 : 1;
        if (!Call->getType()->isVoidTy() || Call->arg_size() != Args ||
            !Call->getArgOperand(0)->getType()->isIntegerTy(32))
          reportUnsupported(
              F, "LGGPU OpenCL barrier has an unsupported signature");
        if (Args == 2) {
          auto *Scope = dyn_cast<ConstantInt>(Call->getArgOperand(1));
          if (!Scope || !Scope->getType()->isIntegerTy(32) ||
              Scope->getZExtValue() != 1)
            reportUnsupported(F, "LGGPU OpenCL barrier currently requires "
                                 "work-group memory scope");
        }
        // Flags may be a run-time value. Waiting for all supported memory is
        // stronger than each valid subset, including flags=0. Keep convergence
        // and conservative memory effects through the remaining IR passes.
        // Final uniformity admission rejects divergent branches around it.
        IRBuilder<> B(Call);
        B.CreateCall(Intrinsic::getOrInsertDeclaration(
            F.getParent(), Intrinsic::lggpu_opencl_barrier));
        Call->eraseFromParent();
        continue;
      }
      bool WorkDim = Name == "_Z12get_work_dimv";
      if (!Call->getType()->isIntegerTy(WorkDim ? 32 : 64) ||
          Call->arg_size() != (WorkDim ? 0u : 1u) ||
          (!WorkDim && !Call->getArgOperand(0)->getType()->isIntegerTy(32)))
        reportUnsupported(F,
                          "LGGPU OpenCL builtin has an unsupported signature");
      unsigned Dim = 0;
      bool ConstantDim = true;
      if (!WorkDim) {
        auto *Value = dyn_cast<ConstantInt>(Call->getArgOperand(0));
        if (Value && Value->getZExtValue() <= 2)
          Dim = Value->getZExtValue();
        else
          ConstantDim = false;
      }
      IRBuilder<> B(Call);
      Value *Result = ConstantInt::get(Call->getType(), WorkDim ? 1 : 0);
      if (!LoadGeometry && !WorkDim && Dim == 0 &&
          (Name == "_Z13get_global_idj" || Name == "_Z12get_local_idj")) {
        // Use the existing convergent, chained target intrinsic so the lane
        // observation cannot be moved across execution-mask changes.
        Function *ThreadID = Intrinsic::getOrInsertDeclaration(
            F.getParent(), Intrinsic::lggpu_thread_id);
        Result = B.CreateZExt(B.CreateCall(ThreadID), Call->getType());
      }
      if (LoadGeometry) {
        // v5 slot map (32-bit words of the geometry record):
        //   0..5   global offsets x/y/z low/high
        //   6..8   group offsets x/y/z (low word; the grid splitter keeps the
        //          high half zero for this bounded group count)
        //   9..14  global sizes x/y/z low/high
        //  15..17  number of groups x/y/z
        //  18      work_dim
        //  19..21  local sizes x/y/z
        // Every read is uniform for the group, so the uniformity analysis can
        // treat the intrinsic as such; only the thread ID is lane-dependent.
        // Slots 9..21 describe the launch itself (global sizes, number of
        // groups, work_dim, local size) and cannot change while the kernel
        // runs, so one read at function entry serves every use.
        // LGGPUNativeGroupLoop already moves these reads into the loop
        // preheader; caching them here additionally collapses repeated queries
        // (`get_local_size` twice, say) into one intrinsic call, so the
        // preheader holds one load per slot instead of one per query.  The
        // group offsets (slots 6..8) are deliberately not cached: the
        // work-group loop rewrites those per iteration.
        DenseMap<unsigned, Value *> GeometryCache;
        auto Geometry = [&](unsigned Slot) -> Value * {
          if (Slot > 21)
            reportUnsupported(F, "LGGPU v5 geometry slot is out of range");
          const bool Invariant = Slot >= 9;
          if (Invariant) {
            auto It = GeometryCache.find(Slot);
            if (It != GeometryCache.end())
              return It->second;
          }
          Function *Read = Intrinsic::getOrInsertDeclaration(
              F.getParent(), Intrinsic::lggpu_opencl_geometry);
          Value *V = nullptr;
          if (Invariant) {
            // Insert at the entry block so the value dominates the whole
            // function, including the loop the work-group pass will add later.
            BasicBlock &EntryB = F.getEntryBlock();
            IRBuilder<> EntryBld(&*EntryB.getFirstInsertionPt());
            V = EntryBld.CreateCall(Read, EntryBld.getInt32(Slot));
            GeometryCache[Slot] = V;
          } else {
            V = B.CreateCall(Read, B.getInt32(Slot));
          }
          return V;
        };
        auto Wide = [&](Value *V) -> Value * {
          return B.CreateZExt(V, B.getInt64Ty());
        };
        auto Pair = [&](unsigned Low) -> Value * {
          return B.CreateOr(Wide(Geometry(Low)),
                            B.CreateShl(Wide(Geometry(Low + 1)), 32));
        };
        // Divide a lane index by a runtime local size. There is no integer
        // divide instruction and local sizes are bounded by the 32-lane wave,
        // so five unrolled restoring-division steps are exact and branch-free.
        auto DivideLane = [&](Value *N, Value *D) -> Value * {
          Value *Rem = N, *Quotient = B.getInt32(0);
          for (int Bit = 4; Bit >= 0; --Bit) {
            Value *Trial = B.CreateSub(Rem, B.CreateShl(D, B.getInt32(Bit)));
            Value *Keep = B.CreateICmpSGE(Trial, B.getInt32(0));
            Rem = B.CreateSelect(Keep, Trial, Rem);
            Quotient = B.CreateSelect(
                Keep, B.CreateOr(Quotient, B.getInt32(1u << Bit)), Quotient);
          }
          return Quotient;
        };
        auto LocalId = [&](unsigned D) -> Value * {
          // Two intrinsics can supply this, and they differ in *how* they read
          // the value rather than in what the value means on this machine:
          // both v_threadid_u32 and v0 return the wave lane 0..31.  The v0 form
          // is the default because the selector marks V0 live-in and anchors
          // the copy at the entry node, so it is well defined even when the
          // scheduler sinks the copy; the earlier retreat to v_threadid was
          // made to clear an undefined-register error in SM kernels and cost
          // the fp32 GEMM 36%.
          Function *ThreadID = Intrinsic::getOrInsertDeclaration(
              F.getParent(), LocalIdFromThreadId
                                 ? Intrinsic::lggpu_thread_id
                                 : Intrinsic::lggpu_workitem_id);
          Value *Tid = B.CreateZExt(B.CreateCall(ThreadID), B.getInt32Ty());
          Value *Lx = Geometry(19), *Ly = Geometry(20);
          Value *Qx = DivideLane(Tid, Lx);
          Value *Lid0 = B.CreateSub(Tid, B.CreateMul(Qx, Lx));
          if (D == 0)
            return Lid0;
          Value *Qy = DivideLane(Qx, Ly);
          Value *Lid1 = B.CreateSub(Qx, B.CreateMul(Qy, Ly));
          return D == 1 ? Lid1 : Qy;
        };
        // One dimension's value; the runtime-dimension case below composes
        // the three into a select chain, which is what a loop over
        // get_work_dim() needs.
        auto ForDim = [&](unsigned D) -> Value * {
          if (Name == "_Z13get_global_idj") {
            Value *Group = Wide(Geometry(6 + D));
            Value *Size = Wide(Geometry(19 + D));
            return B.CreateAdd(
                Pair(2 * D),
                B.CreateAdd(B.CreateMul(Group, Size), Wide(LocalId(D))));
          }
          if (Name == "_Z12get_local_idj")
            return Wide(LocalId(D));
          if (Name == "_Z12get_group_idj")
            return Wide(Geometry(6 + D));
          // Sizes are at least one by definition; the launcher leaves axes
          // past the enqueued work_dim at zero, and the spec still asks for 1
          // there.
          auto AtLeastOne = [&](Value *V) -> Value * {
            Value *IsZero = B.CreateICmpEQ(V, B.getInt64(0));
            return B.CreateSelect(IsZero, B.getInt64(1), V);
          };
          if (Name == "_Z14get_local_sizej" ||
              Name == "_Z23get_enqueued_local_sizej")
            return AtLeastOne(Wide(Geometry(19 + D)));
          if (Name == "_Z15get_global_sizej")
            return AtLeastOne(Pair(9 + 2 * D));
          if (Name == "_Z14get_num_groupsj")
            return AtLeastOne(Wide(Geometry(15 + D)));
          if (Name == "_Z17get_global_offsetj")
            return Pair(2 * D);
          return B.getInt64(0);
        };
        if (WorkDim) {
          Result = Geometry(18);
        } else if (ConstantDim) {
          Result = ForDim(Dim);
        } else {
          Value *DimValue = Call->getArgOperand(0);
          // A dimension past the enqueued work_dim is out of range: sizes and
          // group counts are one, identifiers and offsets are zero.
          bool SizeQuery = Name == "_Z15get_global_sizej" ||
                           Name == "_Z14get_local_sizej" ||
                           Name == "_Z23get_enqueued_local_sizej" ||
                           Name == "_Z14get_num_groupsj";
          Result = B.getInt64(SizeQuery ? 1 : 0);
          for (int D = 2; D >= 0; --D) {
            Value *IsD = B.CreateICmpEQ(DimValue, B.getInt32(D));
            Result = B.CreateSelect(IsD, ForDim(D), Result);
          }
        }
      } else if (NativeGeometry && !WorkDim) {
        // Slots: offset low/high, group ID, local size, global size low/high,
        // group count. Rusticl splits the API grid into single-group launches.
        auto Geometry = [&](unsigned Slot) -> Value * {
          Function *Read = Intrinsic::getOrInsertDeclaration(
              F.getParent(), Intrinsic::lggpu_opencl_geometry);
          return B.CreateZExt(B.CreateCall(Read, B.getInt32(Slot)),
                              B.getInt64Ty());
        };
        auto Pair = [&](unsigned Low) -> Value * {
          return B.CreateOr(Geometry(Low), B.CreateShl(Geometry(Low + 1), 32));
        };
        auto ForDim = [&](unsigned D) -> Value * {
          if (D != 0) {
            bool Size = Name == "_Z15get_global_sizej" ||
                        Name == "_Z14get_local_sizej" ||
                        Name == "_Z23get_enqueued_local_sizej" ||
                        Name == "_Z14get_num_groupsj";
            return B.getInt64(Size ? 1 : 0);
          }
          // get_local_id was already materialised as the thread id by the
          // common prelude; ForDim must return it rather than the default 0.
          if (Name == "_Z12get_local_idj")
            return Result;
          if (Name == "_Z13get_global_idj")
            return B.CreateAdd(
                Pair(0),
                B.CreateAdd(Result, B.CreateMul(Geometry(2), Geometry(3))));
          if (Name == "_Z12get_group_idj")
            return Geometry(2);
          if (Name == "_Z14get_local_sizej" ||
              Name == "_Z23get_enqueued_local_sizej")
            return B.CreateSelect(B.CreateICmpEQ(Geometry(3), B.getInt64(0)),
                                  B.getInt64(1), Geometry(3));
          if (Name == "_Z15get_global_sizej")
            return B.CreateSelect(B.CreateICmpEQ(Pair(4), B.getInt64(0)),
                                  B.getInt64(1), Pair(4));
          if (Name == "_Z14get_num_groupsj")
            return B.CreateSelect(B.CreateICmpEQ(Geometry(6), B.getInt64(0)),
                                  B.getInt64(1), Geometry(6));
          if (Name == "_Z17get_global_offsetj")
            return Pair(0);
          return B.getInt64(0);
        };
        if (ConstantDim) {
          Result = ForDim(Dim);
        } else {
          Value *DimValue = Call->getArgOperand(0);
          // A dimension past the enqueued work_dim is out of range: sizes and
          // group counts are one, identifiers and offsets are zero.
          bool SizeQuery = Name == "_Z15get_global_sizej" ||
                           Name == "_Z14get_local_sizej" ||
                           Name == "_Z23get_enqueued_local_sizej" ||
                           Name == "_Z14get_num_groupsj";
          Result = B.getInt64(SizeQuery ? 1 : 0);
          for (int D = 2; D >= 0; --D) {
            Value *IsD = B.CreateICmpEQ(DimValue, B.getInt32(D));
            Result = B.CreateSelect(IsD, ForDim(D), Result);
          }
        }
      }
      Call->replaceAllUsesWith(Result);
      Call->eraseFromParent();
    }
    for (CallInst *Call : EraseCalls)
      Call->eraseFromParent();
    // async_work_group_copy / async_work_group_strided_copy. The KCD submit is
    // synchronous, so a lane-strided sequential copy implements "start the
    // copy, hand back an event" exactly. libclc ships these as real functions
    // and this backend has no call ABI, and inlining a copy loop into the
    // kernel overruns the no-spill register budget (2026-10-31), so the copy
    // is built here with one pointer pair and a 32-bit index live.
    for (CallInst *Call : AsyncCopies) {
      StringRef Name = Call->getCalledFunction()->getName();
      bool Strided = Name.starts_with("_Z29async_work_group_strided_copy");
      unsigned Bytes = lggpuAsyncCopyElementBytes(Name);
      unsigned Expected = Strided ? 5 : 4;
      if (!Bytes)
        reportUnsupported(F,
                          Twine("LGGPU OpenCL async copy element type is not "
                                "supported: ") +
                              Name);
      if (!LoadGeometry)
        reportUnsupported(F, "LGGPU OpenCL async copy needs loaded geometry");
      // The event operand is dropped when the caller does not keep the handle
      // (async_work_group_copy(.., 0)), so both arities are valid.
      bool HasEvent = Call->arg_size() == Expected;
      if (Call->arg_size() != Expected && Call->arg_size() != Expected - 1)
        reportUnsupported(F, Twine("LGGPU OpenCL async copy arity is not "
                                   "supported: ") +
                                 Name + " argc=" + Twine(Call->arg_size()) +
                                 " want=" + Twine(Expected));
      Value *Dst = Call->getArgOperand(0);
      Value *Src = Call->getArgOperand(1);
      Value *N = Call->getArgOperand(2);
      Value *Event = HasEvent ? Call->getArgOperand(Expected - 1) : nullptr;
      if (!Dst->getType()->isPointerTy() || !Src->getType()->isPointerTy() ||
          !N->getType()->isIntegerTy())
        reportUnsupported(F, Twine("LGGPU OpenCL async copy operands are not "
                                   "supported: ") +
                                 Name);

      BasicBlock *Head = Call->getParent();
      BasicBlock *Exit = Head->splitBasicBlock(Call, "async.copy.exit");
      BasicBlock *Body =
          BasicBlock::Create(F.getContext(), "async.copy.body", &F, Exit);
      Head->getTerminator()->eraseFromParent();

      IRBuilder<> B(Head);
      // The loop must be uniform: this backend lowers no divergent control
      // flow, so every lane walks the whole copy. The stores are idempotent
      // (all lanes write the same bytes), which costs redundant traffic but
      // keeps the control flow admissible.
      Value *Count = B.CreateZExtOrTrunc(N, B.getInt32Ty());
      if (Strided) {
        // OpenCL 1.2 s6.12.10.2: the stride is the number of elements between
        // consecutive elements in *global* memory; the local side is packed.
        // Applying it to both sides silently doubles every second index, which
        // the probe caught as "odd elements stay zero" (2026-10-31).
        Value *ByteStride = B.CreateMul(
            B.getInt32(Bytes),
            B.CreateZExtOrTrunc(Call->getArgOperand(3), B.getInt32Ty()));
        bool StridedSource = Src->getType()->getPointerAddressSpace() == 1;
        B.CreateBr(Body);
        B.SetInsertPoint(Body);
        PHINode *Index = B.CreatePHI(B.getInt32Ty(), 2);
        Index->addIncoming(B.getInt32(0), Head);
        Value *Packed = B.CreateMul(Index, B.getInt32(Bytes));
        Value *Strided = B.CreateMul(Index, ByteStride);
        // Same width rule as the contiguous copy: four-byte words when the
        // element is a multiple of four, two-byte words for two-byte elements
        // (char2/uchar2/short/ushort/half) and bytes otherwise. A four-byte
        // step over a two-byte element reads the next element and writes two
        // bytes past the end of the last one (2026-11-01).
        unsigned Step = (Bytes % 4 == 0) ? 4 : (Bytes % 2 == 0 ? 2 : 1);
        Type *StepType = B.getIntNTy(Step * 8);
        for (unsigned At0 = 0; At0 != Bytes; At0 += Step) {
          Value *SrcAt =
              B.CreateAdd(StridedSource ? Strided : Packed, B.getInt32(At0));
          Value *DstAt =
              B.CreateAdd(StridedSource ? Packed : Strided, B.getInt32(At0));
          Value *DstPtr = B.CreateGEP(B.getInt8Ty(), Dst, DstAt);
          Value *SrcPtr = B.CreateGEP(B.getInt8Ty(), Src, SrcAt);
          B.CreateStore(B.CreateLoad(StepType, SrcPtr), DstPtr);
        }
        Value *Next = B.CreateAdd(Index, B.getInt32(1));
        Index->addIncoming(Next, Body);
        B.CreateCondBr(B.CreateICmpULT(Next, Count), Body, Exit);
      } else {
        // Contiguous: walk the buffer with pointer induction variables and the
        // widest step the element allows. Recomputing the address from a base
        // plus a scaled index costs a multiply and two GEPs per byte and made
        // every dispatch about nine times slower (2026-10-31).
        // Two-byte elements (char2/uchar2/short/ushort/half) must not fall
        // back to one-byte steps: Count is the element count, so a one-byte
        // chunk copies only half of every element and the tail stays zero.
        // CTS basic/async_copy_local_to_global caught exactly that on char2,
        // uchar2, short and ushort (2026-11-01); byte-sized elements keep the
        // one-byte step and vec3 types are four slots wide, so they were
        // already correct.
        unsigned Chunk = (Bytes % 4 == 0) ? 4 : (Bytes % 2 == 0 ? 2 : 1);
        Type *ChunkType = B.getIntNTy(Chunk * 8);
        if (Chunk > 1)
          Count = B.CreateUDiv(B.CreateMul(Count, B.getInt32(Bytes)),
                               B.getInt32(Chunk));
        B.CreateBr(Body);
        B.SetInsertPoint(Body);
        PHINode *Index = B.CreatePHI(B.getInt32Ty(), 2);
        PHINode *SrcPtr = B.CreatePHI(Src->getType(), 2);
        PHINode *DstPtr = B.CreatePHI(Dst->getType(), 2);
        Index->addIncoming(B.getInt32(0), Head);
        SrcPtr->addIncoming(Src, Head);
        DstPtr->addIncoming(Dst, Head);
        B.CreateStore(B.CreateLoad(ChunkType, SrcPtr), DstPtr);
        Value *Step = B.getInt32(Chunk);
        SrcPtr->addIncoming(B.CreateGEP(B.getInt8Ty(), SrcPtr, Step), Body);
        DstPtr->addIncoming(B.CreateGEP(B.getInt8Ty(), DstPtr, Step), Body);
        Value *Next = B.CreateAdd(Index, B.getInt32(1));
        Index->addIncoming(Next, Body);
        B.CreateCondBr(B.CreateICmpULT(Next, Count), Body, Exit);
      }

      // wait_group_events was already dropped (the copy is synchronous). Only
      // an integer event can be replaced by a value; target("spirv.Event") has
      // no null constant, so an unused handle is simply erased.
      if (!Call->use_empty()) {
        if (Call->getType()->isIntegerTy() && Event &&
            Call->getType() == Event->getType())
          Call->replaceAllUsesWith(Event);
        else if (Call->getType()->isIntegerTy())
          Call->replaceAllUsesWith(Constant::getNullValue(Call->getType()));
        else
          reportUnsupported(F, Twine("LGGPU OpenCL async copy event is used by "
                                     "unsupported code: ") +
                                   Name);
      }
      // llvm-extract pulled libclc's definition in because the call existed at
      // extract time. Once the call is gone that definition is dead, but ilc's
      // codegen pipeline does not run GlobalDCE, so its own get_local_size /
      // get_local_id calls would reach ISel from a function without the kernel
      // attributes and abort in LowerCall. Drop the body instead of deleting
      // the function (the pass manager is iterating the module).
      Function *Callee = Call->getCalledFunction();
      Call->eraseFromParent();
      if (Callee && Callee->use_empty() && !Callee->isDeclaration())
        Callee->deleteBody();
    }
    return InlinedCopy || DroppedCopy || AddedGeometry || AlignedArgs ||
           !Calls.empty() || !AsyncCopies.empty();
  }
};
} // namespace

char LGGPUOpenCLLowering::ID = 0;
INITIALIZE_PASS(LGGPUOpenCLLowering, "lggpu-opencl-lowering",
                "LGGPU OpenCL builtin lowering", false, false)
FunctionPass *llvm::createLGGPUOpenCLLoweringPass() {
  return new LGGPUOpenCLLowering();
}

namespace {
/// The SIMT control pass introduces whole-vector selects (and possibly other
/// vector shapes) after the OpenCL lowering ran, so scalarise what it leaves
/// behind as well. The same lane expansion is used; anything it cannot model
/// is refused by name.
class LGGPUVectorScalarize : public FunctionPass {
public:
  static char ID;
  LGGPUVectorScalarize() : FunctionPass(ID) {}
  bool runOnFunction(Function &F) override {
    if (!NativeGeometry && !OneGroup)
      return false;
    return lggpuScalarizeVectorValues(F, F.getParent()->getDataLayout(),
                                      KernelArgumentBase);
  }
};
} // namespace

char LGGPUVectorScalarize::ID = 0;
INITIALIZE_PASS(LGGPUVectorScalarize, "lggpu-vector-scalarize",
                "Scalarise vector values left after SIMT control", false, false)
FunctionPass *llvm::createLGGPUVectorScalarizePass() {
  return new LGGPUVectorScalarize();
}
