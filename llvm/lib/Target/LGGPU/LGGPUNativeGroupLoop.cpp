//===-- LGGPUNativeGroupLoop.cpp - one dispatch covers many work-groups ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The launcher submits one KCD packet per work-group, and a packet costs
// 131-239 us of round-trip latency while the wave itself runs for about 13 us
// (2026-11-01 measurements, journal/lg200/lacm-vs-native-20261101.md). Throughput
// is therefore fixed by "32 work-items per submission", not by the GPU.
//
// Give the shader the loop instead: the launcher keeps sending one dispatch,
// reports the number of work-groups in the geometry record it already writes,
// and the same wave visits every group in turn. Only the work-group offsets
// move: every other record field (global size, local size, work_dim) is
// identical for all groups of one launch, so `global_id` recomputed from
// `group_offset + g` is exactly the id a per-group dispatch produced.
//
// The loop is emitted for every native kernel and runs once when the record
// says one group, so a launcher that still submits per group is unaffected.
//
//===----------------------------------------------------------------------===//

#include "LGGPU.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicsLGGPU.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Support/CommandLine.h"

using namespace llvm;

namespace {

// Geometry record slots; keep in sync with the Words[] table in
// LGGPUISelDAGToDAG.cpp and with the 100-byte v5 record in lggpu_native.h.
enum {
  SlotGroupOffsetX = 6,
  SlotGroupOffsetY = 7,
  SlotGroupOffsetZ = 8,
  SlotNumGroupsX = 15,
  // word 84 carries work_dim in its low byte and the number of work-groups
  // this submission carries in bits 8..23; the frontend fills both per launch.
  SlotPackedGeometry = 22,
  SlotWorkDim = 18,
};


// Move pure instructions of the loop body into the preheader. Only the block
// that used to be the entry is considered: it dominates the whole region, so
// its instructions execute once per dispatch either way, and moving them up
// cannot introduce a value that is undefined on some path.
static void HoistLoopInvariants(BasicBlock &Body, BasicBlock *Preheader) {
  bool Changed = true;
  while (Changed) {
    Changed = false;
    for (Instruction &I : make_early_inc_range(Body)) {
      if (isa<PHINode>(I) || I.isTerminator() || isa<AllocaInst>(I))
        continue;
      // A call that may write memory (a store builtin, a fence) has to stay
      // where it is; so does anything that reads memory the loop just wrote.
      // The lane number is per-wave state: it is constant for every group in
      // this loop, so reading it once before the loop is both cheaper (the
      // lane -> lane % wg / wg expansion costs about forty instructions, the
      // ISA has no integer divide) and more faithful than re-reading it inside
      // a possibly narrowed mask. Every other side-effecting instruction stays.
      if (auto *Call = dyn_cast<CallInst>(&I))
        if (Function *Callee = Call->getCalledFunction())
          if (Callee->getIntrinsicID() == Intrinsic::lggpu_thread_id ||
              Callee->getIntrinsicID() == Intrinsic::lggpu_workitem_id) {
            I.moveBefore(Preheader->getTerminator());
            Changed = true;
            continue;
          }
      if (I.mayHaveSideEffects() || I.mayReadFromMemory())
        continue;
      // The group-offset reads are the one thing in this block that does vary
      // with the loop counter; they are rewritten below, and their consumer
      // names the loop index, so they must stay in the body.
      if (auto *Call = dyn_cast<CallInst>(&I))
        if (Function *Callee = Call->getCalledFunction())
          if (Callee->getIntrinsicID() == Intrinsic::lggpu_opencl_geometry)
            continue;
      bool Invariant = true;
      for (Value *Operand : I.operands()) {
        auto *OperandInst = dyn_cast<Instruction>(Operand);
        if (!OperandInst)
          continue; // argument or constant
        if (OperandInst->getParent() != Preheader) {
          Invariant = false;
          break;
        }
      }
      if (!Invariant)
        continue;
      I.moveBefore(Preheader->getTerminator());
      Changed = true;
    }
  }
}


// How many work-groups one iteration of the fast path covers. Four is sized by
// the completion CHECK: each one drains the wave's memory pipeline, so a body
// with four independent loads amortises that drain over four groups while the
// unrolled block stays small enough to keep in the instruction cache.
// Off by default: inlining four groups does produce one block with four loads,
// but the fence pass still emits one CHECK per load, because the store of each
// group sits between two loads and a store ends a load run. Making that pay off
// needs the loads batched ahead of the stores, which requires proving the
// buffers do not alias (journal section 78). Keep the code so the measurement
// can be repeated with -lggpu-native-group-unroll=4 once that exists.
static llvm::cl::opt<unsigned> GroupUnroll(
    "lggpu-native-group-unroll",
    llvm::cl::desc("Work-groups inlined per iteration of the native group loop"),
    llvm::cl::init(0));

// One wave, one 128-byte request: that is the ceiling this target hits on a
// streaming kernel, and it is not a fence problem -- `tools/opencl_vec_probe.c`
// measures the same copy at 509 MB/s with one float per work-item and 1279 MB/s
// with a float4 (journal section 84). Four times the bytes per wave buys 2.5x,
// so the way up is to make each lane move a small vector of adjacent items.
//
// With V items per lane the id mapping becomes `id = (group * 32 + lane) * V +
// k`, k in [0, V). Lane 0 owns ids 0..V-1, lane 1 owns V..2V-1, so a wave still
// reads one contiguous 32*V*4-byte span: the access stays coalesced and the
// group count just drops by V.
//
// This recognises the shape that makes the rewrite exact -- every memory access
// in the kernel indexes with one value, that value comes from the geometry
// record, and nothing else uses it:
//
//   %i  = get_global_id(0)                 -> geometry arithmetic
//   %p  = getelementptr float, ptr %base, i64 %i
//   ... load %p / store ..., %p
//
// Then `%i` is a vector index: `getelementptr <V x float>, ptr %base, i64 %i`
// addresses the V items this lane owns, and the computation between the loads
// and the store is widened with it (uniform operands are splatted). Widening
// only the memory would leave a scalar tree behind and the backend would
// scalarise the access again.
//
// Refused, deliberately: a kernel that reads the global offset (the vector
// index cannot absorb it), one whose id feeds anything but an address, and any
// op in the value tree with no elementwise vector form. Those keep V = 1 and
// behave exactly as before.
static llvm::cl::opt<bool> LoadPairs(
    "lggpu-wide-load-pairs",
    llvm::cl::desc("Load a widened float value as 64-bit pairs"),
    llvm::cl::Hidden, llvm::cl::init(true));

static llvm::cl::opt<bool> CopyRows(
    "lggpu-wide-copy-rows",
    llvm::cl::desc("Copy a widened load through 128-bit rows"),
    llvm::cl::Hidden, llvm::cl::init(false));

// Load the wide value as 128-bit rows.  Off by default: the row load needs the
// same sixteen-byte alignment the row store gets for free from an array base,
// so the rewrite only takes it when the access promises that alignment.  It
// halves the load instruction count of a copy kernel (journal section 86.32).
static llvm::cl::opt<bool> LoadRows(
    "lggpu-wide-load-rows",
    llvm::cl::desc("Load a widened value as 128-bit rows"), llvm::cl::init(false));

static llvm::cl::opt<bool> StoreRows(
    "lggpu-wide-store-rows",
    llvm::cl::desc("Store a widened value through 128-bit rows"),
    llvm::cl::Hidden, llvm::cl::init(true));

// Default 1 (scalar), not 0 (choose per kernel).
//
// A width above one is not a local optimisation: it changes how many work-items one iteration of the loop covers, and
// therefore what the *launcher* must have put in the geometry record.  A launcher that does not implement wide items --
// the ONNX Runtime provider is one -- silently gets a kernel that does sixteen times the work.  Measured 2026-11-13:
// the 112-block int8 GEMM picked 16 here and ran the whole GEMM body sixteen times per work-group, which was the second
// half of D28 (journal/lg200/d28-wide-items-20261113.md).  The auto-pick remains available as -lggpu-wide-items=0, and
// the streaming kernels in journal section 86.21 keep their widths by asking for them explicitly (4, 8, 16).
static llvm::cl::opt<unsigned> WideItems(
    "lggpu-wide-items",
    llvm::cl::desc("Work-items one lane handles per iteration "
                   "(0 = choose per kernel, 1 = scalar, the default)"),
    llvm::cl::init(1));

// Auto width: a kernel that reads two arrays and writes one moves twelve bytes
// per item, and doubling the items per lane halves the number of group
// iterations that pay the drain.  A copy moves eight and is already down to two
// rows on the store side, so it stays narrow - measured: Triad 2096-2177 MB/s at
// 16 against 1660-1788 at 8, copy 1429-1463 at 8 against 182-1397 at 16
// (journal section 86.21).
// Every value the item index is built from.  A geometry read inside this set is
// reproduced by the rewrite; one outside it is not.
static void indexTree(Value *V, SmallPtrSetImpl<Value *> &Set,
                      unsigned Depth = 0) {
  if (Depth > 32 || !Set.insert(V).second)
    return;
  if (auto *I = dyn_cast<Instruction>(V))
    for (Value *Op : I->operands())
      indexTree(Op, Set, Depth + 1);
}

// The record words that change with the work-item: the three group offsets.
// Everything else - global sizes, group counts, work_dim, local sizes and the
// global work offset - is launch-wide, so a splat is exact.
static bool isGroupOffsetRead(CallInst *Call) {
  Function *Callee = Call->getCalledFunction();
  if (!Callee || Callee->getIntrinsicID() != Intrinsic::lggpu_opencl_geometry)
    return false;
  auto *Slot = dyn_cast<ConstantInt>(Call->getArgOperand(0));
  if (!Slot)
    return true;
  const uint64_t Index = Slot->getZExtValue();
  return Index >= SlotGroupOffsetX && Index <= SlotGroupOffsetZ;
}

// True when V reads the geometry record through a call the rewrite does not
// reproduce.  Such a read varies per work-item, and widening splats it to the
// lane's value: `out[i] = get_global_linear_id()` stored the same id V times
// (CTS basic global_linear_id, get_linear_ids).  Only the index chain is safe.
static bool readsGeometryOutsideIndex(Value *V,
                                      const SmallPtrSetImpl<Value *> &Tree,
                                      unsigned Depth = 0) {
  if (Depth > 32)
    return true;
  if (auto *Call = dyn_cast<CallInst>(V))
    if (isGroupOffsetRead(Call))
      return !Tree.count(V);
  if (auto *I = dyn_cast<Instruction>(V))
    for (Value *Op : I->operands())
      if (readsGeometryOutsideIndex(Op, Tree, Depth + 1))
        return true;
  return false;
}

// True when the kernel reads the geometry record only through the values its
// memory operations are indexed by.  Those reads are the ones the rewrite
// reproduces exactly; any other read (a size, an offset, a linear id) is per
// item and comes out as the lane's value once the group covers V items, so the
// scalar shape has to stay.  CTS basic global_linear_id and get_linear_ids both
// compute an id from the record and store it.
static bool geometryOnlyInIndexes(Function &F) {
  SmallPtrSet<Value *, 32> Tree;
  bool SawIndex = false;
  for (Instruction &I : instructions(F)) {
    Value *Ptr = nullptr;
    if (auto *L = dyn_cast<LoadInst>(&I))
      Ptr = L->getPointerOperand();
    else if (auto *S = dyn_cast<StoreInst>(&I))
      Ptr = S->getPointerOperand();
    else
      continue;
    auto *GEP = dyn_cast<GEPOperator>(Ptr);
    if (!GEP || GEP->getNumIndices() != 1)
      continue;
    SawIndex = true;
    indexTree(GEP->getOperand(1), Tree);
  }
  if (!SawIndex)
    return true;
  for (Instruction &I : instructions(F)) {
    auto *Call = dyn_cast<CallInst>(&I);
    if (Call && isGroupOffsetRead(Call) && !Tree.count(Call))
      return false;
  }
  return true;
}

static unsigned effectiveWidth(Function &F, unsigned Requested) {
  // 1 is the explicit off switch: it must stay off, or there is no way to
  // compile a kernel the wide shape does not fit.
  if (Requested == 1)
    return 1;
  if (Requested > 1)
    return Requested;
  // Count only the accesses whose address carries the work-item index: the
  // geometry record is read through a constant address and would otherwise
  // push a plain copy over the threshold.
  unsigned MemOps = 0;
  for (Instruction &I : instructions(F)) {
    Value *Ptr = nullptr;
    if (auto *L = dyn_cast<LoadInst>(&I))
      Ptr = L->getPointerOperand();
    else if (auto *S = dyn_cast<StoreInst>(&I))
      Ptr = S->getPointerOperand();
    else
      continue;
    auto *GEP = dyn_cast<GEPOperator>(Ptr);
    if (GEP && !isa<ConstantInt>(GEP->getOperand(GEP->getNumOperands() - 1)))
      ++MemOps;
  }
  return MemOps >= 3 ? 16 : 8;
}

struct WidePlan {
  SmallVector<LoadInst *, 4> Loads;
  SmallVector<StoreInst *, 4> Stores;
  Value *Index = nullptr;
  Value *Offset = nullptr;   // global_work_offset, uniform
  Type *Elem = nullptr;
  llvm::Align VecAlign{1};
};

// The address of the V items this lane owns.
//
// `Index` is the work-item id the kernel computed, so it already contains the
// global_work_offset; the vector index does not. Subtract the offset (a uniform
// value from the record) to get the vector index, and shift the base by the
// same offset in scalar elements -- then lane l, item k lands on
// `offset + l*V + k`, which is exactly the id the scalar kernel would use.
static Value *vectorAddress(IRBuilder<> &B, const WidePlan &Plan, Value *Ptr,
                            Type *VecTy, unsigned AS) {
  auto *GEP = cast<GEPOperator>(Ptr);
  Value *Base = GEP->getPointerOperand();
  Value *Idx = Plan.Index;
  if (Plan.Offset) {
    Value *Shifted = B.CreateGEP(Plan.Elem, Base, Plan.Offset, "wide.base");
    Base = Shifted;
    // The record word is i32 while the id the kernel computed can be i64.
    Value *Off = Plan.Offset;
    if (Off->getType() != Idx->getType())
      Off = B.CreateZExt(Off, Idx->getType(), "wide.offset");
    Idx = B.CreateSub(Idx, Off, "wide.index");
  }
  Value *BaseVec = B.CreateBitCast(Base, VecTy->getPointerTo(AS));
  return B.CreateGEP(VecTy, BaseVec, Idx, "wide.addr");
}

// Is \p V computed from the geometry record? The work-item index is
// `group * local_size + local_id + offset`, so its tree contains a geometry
// intrinsic call.
static bool isGeometryDerived(Value *V, unsigned Depth = 0) {
  if (Depth > 16)
    return false;
  if (auto *Call = dyn_cast<CallInst>(V))
    if (Function *Callee = Call->getCalledFunction())
      return Callee->getIntrinsicID() == Intrinsic::lggpu_opencl_geometry;
  auto *O = dyn_cast<Operator>(V);
  if (!O)
    return false;
  for (Value *Op : O->operands())
    if (isGeometryDerived(Op, Depth + 1))
      return true;
  return false;
}

// The vector width of a splat is only known from the vector type; keeps the
// call sites readable.
static unsigned elementsOf(Type *VecTy) {
  return cast<FixedVectorType>(VecTy)->getNumElements();
}

// The same value in every lane of the vector: a literal, a kernel argument, a
// load whose address does not depend on the work-item index, or the kernarg
// intrinsic. Anything else has to be rebuilt as a vector op.
static bool isUniform(Value *V) {
  if (isa<Constant>(V) || isa<Argument>(V))
    return true;
  if (auto *L = dyn_cast<LoadInst>(V))
    return !isGeometryDerived(L);
  if (auto *Call = dyn_cast<CallInst>(V))
    if (Function *Callee = Call->getCalledFunction())
      return Callee->getIntrinsicID() == Intrinsic::lggpu_opencl_kernarg;
  // Arithmetic over uniforms stays uniform, and folding it as a scalar keeps
  // wide types out of the vector registers: `trunc i64 %arg to i32` becomes one
  // scalar trunc and a splat of the i32, instead of a <4 x i64> splat the
  // backend has no register class for.
  if (auto *C = dyn_cast<CastInst>(V))
    return isUniform(C->getOperand(0));
  if (auto *BO = dyn_cast<BinaryOperator>(V))
    return isUniform(BO->getOperand(0)) && isUniform(BO->getOperand(1));
  return false;
}

// Can every user of \p V be rebuilt elementwise? Memoised over the value tree,
// because one load can feed several nodes.
static bool widenable(Value *V, const WidePlan &Plan, unsigned Depth,
                      SmallPtrSetImpl<Value *> &Seen) {
  static const bool Debug = getenv("LGGPU_WIDE_DEBUG") != nullptr;
  auto no = [&](const char *Why) {
    if (Debug) {
      errs() << "lggpu-wide:   not widenable (" << Why << "): ";
      V->printAsOperand(errs(), false);
      errs() << "\n";
    }
    return false;
  };
  if (Depth > 24)
    return no("depth");
  if (!Seen.insert(V).second)
    return true;
  if (isUniform(V))
    return true;   // splatted
  if (auto *L = dyn_cast<LoadInst>(V))
    return llvm::is_contained(Plan.Loads, L) ? true : no("load outside the plan");
  // `a[i] = b[i] + s * c[i]` comes out of clang as llvm.fmuladd, which is
  // elementwise and has a vector form.
  if (auto *Call = dyn_cast<CallInst>(V)) {
    Function *Callee = Call->getCalledFunction();
    if (!Callee || Callee->getIntrinsicID() != Intrinsic::fmuladd)
      return no("call is not elementwise");
    for (Value *Arg : Call->args())
      if (!widenable(Arg, Plan, Depth + 1, Seen))
        return false;
    return true;
  }
  auto *O = dyn_cast<Operator>(V);
  if (!O)
    return no("not an operator");
  switch (O->getOpcode()) {
  case Instruction::FAdd:
  case Instruction::FSub:
  case Instruction::FMul:
  case Instruction::FDiv:
  case Instruction::Add:
  case Instruction::Sub:
  case Instruction::Mul:
  case Instruction::Shl:
  case Instruction::LShr:
  case Instruction::AShr:
  case Instruction::And:
  case Instruction::Or:
  case Instruction::Xor:
  case Instruction::SIToFP:
  case Instruction::UIToFP:
  case Instruction::FPToSI:
  case Instruction::FPToUI:
  case Instruction::SExt:
  case Instruction::ZExt:
  case Instruction::Trunc:
  case Instruction::FPExt:
  case Instruction::FPTrunc:
  case Instruction::BitCast:
    break;
  default:
    return no("opcode has no vector form");
  }
  for (Value *Op : O->operands())
    if (!widenable(Op, Plan, Depth + 1, Seen))
      return false;
  return true;
}

static constexpr unsigned WideRowBytes = 16;

static bool canSplitRows(Type *VecTy, unsigned V) {
  auto *VT = dyn_cast<FixedVectorType>(VecTy);
  if (!VT || V % 4 != 0 || V < 8)
    return false;
  Type *E = VT->getElementType();
  return E->isFloatTy() || E->isIntegerTy(32);
}

// Store the wide value as 128-bit rows.  A store of an illegal 32-byte vector
// is split into eight b32 rows by ISel, each with its own 64-bit address; the
// quad type is a legal value here (VGPR128), so building the rows explicitly
// turns eight stores and eight addresses into two of each.  The lane
// extract/insert pair folds into the scalar registers the value already lives
// in (journal section 86.16).
static void storeRowValues(IRBuilder<> &B, Value *Val, Value *VecAddr,
                           unsigned V, Align A, unsigned AS) {
  Type *I32 = B.getInt32Ty();
  Type *RowI = FixedVectorType::get(I32, 4);
  for (unsigned R = 0; R < V / 4; ++R) {
    Value *Row = PoisonValue::get(RowI);
    for (unsigned K = 0; K < 4; ++K) {
      Value *E = B.CreateExtractElement(Val, R * 4 + K);
      if (E->getType() != I32)
        E = B.CreateBitCast(E, I32);
      Row = B.CreateInsertElement(Row, E, K);
    }
    Value *Bytes =
        B.CreateBitCast(VecAddr, PointerType::get(B.getInt8Ty(), AS));
    Value *P = B.CreateGEP(B.getInt8Ty(), Bytes,
                           B.getInt32(R * WideRowBytes), "wide.srow");
    B.CreateAlignedStore(Row, B.CreateBitCast(P, RowI->getPointerTo(AS)), A);
  }
}


// A store whose value is exactly one of the plan's loads needs no wide value
// at all: the rows can go straight from the load to the store, which keeps the
// quad type on both sides and turns sixteen addresses into four for a copy
// kernel (journal section 86.16).
static void copyRows(IRBuilder<> &B, Value *LoadAddr, Value *StoreAddr,
                     unsigned V, Align A, unsigned AS) {
  Type *RowI = FixedVectorType::get(B.getInt32Ty(), 4);
  for (unsigned R = 0; R < V / 4; ++R) {
    Value *LBytes =
        B.CreateBitCast(LoadAddr, PointerType::get(B.getInt8Ty(), AS));
    Value *SBase =
        B.CreateBitCast(StoreAddr, PointerType::get(B.getInt8Ty(), AS));
    Value *LP = B.CreateGEP(B.getInt8Ty(), LBytes,
                            B.getInt32(R * WideRowBytes), "wide.cpld");
    Value *Row = B.CreateAlignedLoad(
        RowI, B.CreateBitCast(LP, RowI->getPointerTo(AS)), A, "wide.cpval");
    Value *SP = B.CreateGEP(B.getInt8Ty(), SBase,
                            B.getInt32(R * WideRowBytes), "wide.cpst");
    B.CreateAlignedStore(Row, B.CreateBitCast(SP, RowI->getPointerTo(AS)), A);
  }
}

// Load \p V items of a 32-bit element as 128-bit rows and reassemble the wide
// value.  The lane extracts fold into the scalar registers the quad already
// occupies, exactly as the store side does, so four b32 loads and four
// addresses collapse into one of each (journal section 86.32).
static Value *loadRows(IRBuilder<> &B, const WidePlan &Plan, LoadInst *L,
                       Type *VecTy, unsigned AS) {
  const unsigned V = elementsOf(VecTy);
  Type *I32 = B.getInt32Ty();
  Type *RowI = FixedVectorType::get(I32, 4);
  Value *VecAddr = vectorAddress(B, Plan, L->getPointerOperand(), VecTy, AS);
  Value *Bytes = B.CreateBitCast(VecAddr, PointerType::get(B.getInt8Ty(), AS));
  Value *Acc = PoisonValue::get(VecTy);
  for (unsigned R = 0; R < V / 4; ++R) {
    Value *P = B.CreateGEP(B.getInt8Ty(), Bytes, B.getInt32(R * WideRowBytes),
                           "wide.lrow");
    Value *Row = B.CreateAlignedLoad(
        RowI, B.CreateBitCast(P, RowI->getPointerTo(AS)), Align(WideRowBytes),
        "wide.lval");
    for (unsigned K = 0; K < 4; ++K) {
      Value *E = B.CreateExtractElement(Row, K);
      if (Plan.Elem != I32)
        E = B.CreateBitCast(E, Plan.Elem);
      Acc = B.CreateInsertElement(Acc, E, R * 4 + K);
    }
  }
  return Acc;
}

// The vector form of \p V: loads become vector loads, arithmetic becomes the
// same opcode over vector operands, everything uniform is splatted.
// Load \p V items of a 32-bit element as V/2 pairs.  A wide load of an illegal
// float vector is split into one b32 load per element, each with its own 64-bit
// address; an i64 load is a real b64 row, and its two halves are read as
// subregisters for free, so half the loads and half the addresses disappear.
// The arithmetic still happens on scalars (journal section 86.20).
static Value *loadPairs(IRBuilder<> &B, const WidePlan &Plan, LoadInst *L,
                        Type *VecTy, unsigned AS) {
  Type *I64 = B.getInt64Ty();
  Type *Elem = Plan.Elem;
  const unsigned V = elementsOf(VecTy);
  Value *VecAddr = vectorAddress(B, Plan, L->getPointerOperand(), VecTy, AS);
  Value *Bytes = B.CreateBitCast(VecAddr, PointerType::get(B.getInt8Ty(), AS));
  Value *Acc = PoisonValue::get(VecTy);
  for (unsigned K = 0; K < V / 2; ++K) {
    Value *P = B.CreateGEP(B.getInt8Ty(), Bytes, B.getInt32(K * 8), "wide.pair");
    Value *Pair = B.CreateAlignedLoad(
        I64, B.CreateBitCast(P, I64->getPointerTo(AS)), Align(8), "wide.pval");
    Value *Lo = B.CreateTrunc(Pair, B.getInt32Ty());
    Value *Hi = B.CreateTrunc(B.CreateLShr(Pair, 32), B.getInt32Ty());
    if (!Elem->isIntegerTy(32)) {
      Lo = B.CreateBitCast(Lo, Elem);
      Hi = B.CreateBitCast(Hi, Elem);
    }
    Acc = B.CreateInsertElement(Acc, Lo, 2 * K);
    Acc = B.CreateInsertElement(Acc, Hi, 2 * K + 1);
  }
  return Acc;
}

static Value *widen(Value *V, const WidePlan &Plan, IRBuilder<> &B,
                    Type *VecTy, unsigned AS, DenseMap<Value *, Value *> &Map) {
  if (Value *Done = Map.lookup(V))
    return Done;
  Value *Result = nullptr;
  if (auto *L = dyn_cast<LoadInst>(V)) {
    // Two 32-bit elements are one legal 64-bit load whatever they hold; the
    // halves come back as free subregisters, so integers pair at the same cost
    // as floats (journal section 86.20).
    if (LoadRows && canSplitRows(VecTy, elementsOf(VecTy)) &&
        L->getAlign().value() >= WideRowBytes)
      Result = loadRows(B, Plan, L, VecTy, AS);
    else if (LoadPairs && Plan.Elem->getPrimitiveSizeInBits() == 32 &&
             elementsOf(VecTy) % 2 == 0)
      Result = loadPairs(B, Plan, L, VecTy, AS);
    else
      Result = B.CreateAlignedLoad(VecTy,
                                   vectorAddress(B, Plan, L->getPointerOperand(),
                                                 VecTy, AS),
                                   Plan.VecAlign, L->getName());
  } else if (isUniform(V)) {
    Result = B.CreateVectorSplat(elementsOf(VecTy), V);
  } else if (auto *Call = dyn_cast<CallInst>(V)) {
    SmallVector<Value *, 3> Ops;
    for (Value *Arg : Call->args())
      Ops.push_back(widen(Arg, Plan, B, VecTy, AS, Map));
    // A fused multiply-add has to stay fused: ISel expands an illegal vector
    // FMA to a multiply plus an add, and the scalar form is what selects this
    // target's fused v_mac_f32.  Emit one scalar call per element and rebuild
    // the vector; the extracts and inserts fold into the loads and stores that
    // produced and consume them (journal section 86.3).
    Function *Scalar = Intrinsic::getOrInsertDeclaration(
        Call->getModule(), Intrinsic::fmuladd, {Plan.Elem});
    const unsigned V = elementsOf(VecTy);
    Value *Acc = PoisonValue::get(VecTy);
    for (unsigned E = 0; E < V; ++E) {
      SmallVector<Value *, 3> Elems;
      for (Value *Op : Ops)
        Elems.push_back(B.CreateExtractElement(Op, E));
      Value *Fused = B.CreateCall(Scalar, Elems);
      Acc = B.CreateInsertElement(Acc, Fused, E);
    }
    Result = Acc;
  } else {
    auto *O = cast<Operator>(V);
    SmallVector<Value *, 2> Ops;
    for (Value *Op : O->operands())
      Ops.push_back(widen(Op, Plan, B, VecTy, AS, Map));
    if (auto *BO = dyn_cast<BinaryOperator>(O)) {
      Result = B.CreateBinOp(BO->getOpcode(), Ops[0], Ops[1]);
    } else {
      // A cast keeps its own element type: `trunc i64 to i32` widens to
      // <V x i64> -> <V x i32>, not to the vector type of the stored value.
      Type *DestTy = V->getType()->isVectorTy()
                        ? VecTy
                        : FixedVectorType::get(V->getType(),
                                               elementsOf(VecTy));
      Result = B.CreateCast(cast<CastInst>(O)->getOpcode(), Ops[0], DestTy);
    }
  }
  Map[V] = Result;
  return Result;
}

// Rewrite the kernel so one lane handles V adjacent work-items. Returns true
// when the shape matched and the change was made.
static bool WidenItemAccesses(Function &F, unsigned V) {
  static const bool Debug = getenv("LGGPU_WIDE_DEBUG") != nullptr;
  auto bail = [&](const char *Why) {
    if (Debug)
      errs() << "lggpu-wide: " << F.getName() << " V=" << V << ": " << Why
             << "\n";
    return false;
  };
  // 32 items per lane is the ceiling the splice below can express; the useful
  // range is 2..16, because each step halves the number of group-loop
  // iterations and the loop time is per iteration, not per byte (journal
  // section 86.8: Copy and Add take the same 1.85 us per iteration at V=8 with
  // 2 KB and 3 KB of traffic respectively).
  if (V < 2 || V > 32 || !isPowerOf2_32(V))
    return false;

  WidePlan Plan;
  for (Instruction &I : instructions(F)) {
    Value *Ptr = nullptr;
    if (auto *L = dyn_cast<LoadInst>(&I))
      Ptr = L->getPointerOperand();
    else if (auto *S = dyn_cast<StoreInst>(&I))
      Ptr = S->getPointerOperand();
    else
      continue;
    auto *GEP = dyn_cast<GEPOperator>(Ptr);
    if (!GEP || GEP->getNumIndices() != 1)
      return bail("memory op is not indexed by a single-value GEP");
    Value *Idx = GEP->getOperand(1);
    if (Plan.Index && Idx != Plan.Index)
      return bail("memory ops index with different values");
    Plan.Index = Idx;
    if (auto *L = dyn_cast<LoadInst>(&I)) {
      if (!L->getType()->isFloatingPointTy() && !L->getType()->isIntegerTy())
        return bail("load type is not scalar");
      if (Plan.Elem && Plan.Elem != L->getType())
        return bail("mixed load element types");
      Plan.Elem = L->getType();
      Plan.Loads.push_back(L);
    } else {
      auto *S = cast<StoreInst>(&I);
      if (Plan.Elem && S->getValueOperand()->getType() != Plan.Elem)
        return bail("mixed store element types");
      Plan.Elem = S->getValueOperand()->getType();
      Plan.Stores.push_back(S);
    }
  }
  const unsigned ElemBits = Plan.Elem ? Plan.Elem->getPrimitiveSizeInBits() : 0;
  if (!Plan.Index || Plan.Loads.empty() || Plan.Stores.empty())
    return bail("no loads or no stores");
  if (ElemBits != 32 && ElemBits != 64)
    return bail("element is not 32 or 64 bits");
  // A vector element (char4, short2, ...) has a primitive size of 32 or 64
  // bits too, and widening it multiplies the vector: <8 x v4i8> is a 256-bit
  // access that this target cannot select.  Only scalars widen.
  if (!Plan.Elem->isIntegerTy() && !Plan.Elem->isFloatingPointTy())
    return bail("element is a vector");
  // A row is built out of one or more 128-bit accesses; a 64-bit element at
  // V=8 would need a 512-bit load, which neither the pair path nor the row
  // split produces.  Keep those kernels scalar.
  if (ElemBits == 64 && V * ElemBits > 128)
    return bail("64-bit rows exceed one vector access");
  if (!isGeometryDerived(Plan.Index))
    return bail("index is not geometry derived");
  // global_work_offset is uniform: the vector index subtracts it and the base
  // absorbs it, so a kernel launched with an offset stays exact.
  for (Instruction &I : instructions(F))
    if (auto *Call = dyn_cast<CallInst>(&I))
      if (Function *Callee = Call->getCalledFunction())
        if (Callee->getIntrinsicID() == Intrinsic::lggpu_opencl_geometry) {
          auto *Slot = dyn_cast<ConstantInt>(Call->getArgOperand(0));
          if (!Slot)
            return bail("geometry slot is not a constant");
          if (Slot->getZExtValue() == 0)   // global offset x
            Plan.Offset = Call;
        }

  // The id may only be used as an address. Anything else is per-work-item
  // computation the rewrite cannot reproduce.
  SmallPtrSet<Value *, 8> Addressed;
  for (Instruction &I : instructions(F)) {
    Value *Ptr = nullptr;
    if (auto *L = dyn_cast<LoadInst>(&I))
      Ptr = L->getPointerOperand();
    else if (auto *S = dyn_cast<StoreInst>(&I))
      Ptr = S->getPointerOperand();
    else
      continue;
    Addressed.insert(Ptr);
  }
  for (User *U : Plan.Index->users())
    if (!Addressed.count(U))
      return bail("the work-item index has a use that is not an address");

  // Every store value must be widenable and no load may escape.
  SmallPtrSet<Value *, 32> Seen;
  for (StoreInst *S : Plan.Stores)
    if (!widenable(S->getValueOperand(), Plan, 0, Seen))
      return bail("the stored value has no elementwise vector form");
  for (LoadInst *L : Plan.Loads)
    for (User *U : L->users()) {
      // A load can feed a store directly (c[i] = a[i]); that user is one of
      // the stores the rewrite rebuilds, not a tree node.
      if (auto *S = dyn_cast<StoreInst>(U)) {
        if (!is_contained(Plan.Stores, S))
          return bail("a loaded value is stored by a store outside the plan");
        continue;
      }
      if (!widenable(U, Plan, 0, Seen))
        return bail("a loaded value has a user with no vector form");
    }

  // A stored value that reads the geometry record itself cannot be widened:
  // the rewrite reproduces the item index, not an arbitrary id computation.
  {
    SmallPtrSet<Value *, 32> Tree;
    indexTree(Plan.Index, Tree);
    for (StoreInst *S : Plan.Stores)
      if (readsGeometryOutsideIndex(S->getValueOperand(), Tree))
        return bail("a stored value reads the geometry record");
  }

  // The driver places every buffer at a page boundary, so a vector access on a
  // buffer start is aligned to the vector width. A kernel argument that is not
  // a buffer start does not reach here: the shape check above requires the
  // address to be `gep(base, id)` with `base` uniform.
  Plan.VecAlign = llvm::Align(V * ElemBits / 8);
  const unsigned AS = cast<GEPOperator>(Plan.Loads[0]->getPointerOperand())
                          ->getPointerAddressSpace();
  Type *VecTy = FixedVectorType::get(Plan.Elem, V);
  Instruction *FirstMem = Plan.Loads[0];
  if (Plan.Stores[0]->comesBefore(FirstMem))
    FirstMem = Plan.Stores[0];
  IRBuilder<> B(FirstMem);
  DenseMap<Value *, Value *> Map;
  SmallPtrSet<LoadInst *, 8> CopiedRows;
  for (StoreInst *S : Plan.Stores) {
    Value *Ptr = vectorAddress(B, Plan, S->getPointerOperand(), VecTy, AS);
    auto *Src = dyn_cast<LoadInst>(S->getValueOperand());
    if (CopyRows && StoreRows && Src && is_contained(Plan.Loads, Src) &&
        canSplitRows(VecTy, V)) {
      Value *LoadAddr =
          vectorAddress(B, Plan, Src->getPointerOperand(), VecTy, AS);
      copyRows(B, LoadAddr, Ptr, V, Plan.VecAlign, AS);
      CopiedRows.insert(Src);
      continue;
    }
    Value *Val = widen(S->getValueOperand(), Plan, B, VecTy, AS, Map);
    if (StoreRows && canSplitRows(VecTy, V))
      storeRowValues(B, Val, Ptr, V, Plan.VecAlign, AS);
    else
      B.CreateAlignedStore(Val, Ptr, Plan.VecAlign);
  }
  for (StoreInst *S : Plan.Stores)
    S->eraseFromParent();
  for (LoadInst *L : Plan.Loads)
    if (L->use_empty())
      L->eraseFromParent();
  // The scalar tree between them is dead now; drop what only fed it so the
  // group body stays small.
  bool Again = true;
  while (Again) {
    Again = false;
    for (Instruction &I : instructions(F)) {
      if (I.use_empty() && !I.isTerminator() && !isa<CallInst>(I) &&
          !I.mayHaveSideEffects()) {
        I.eraseFromParent();
        Again = true;
        break;
      }
    }
  }
  return true;
}

// Move every store in the block behind every load, when alias analysis says no
// store can be seen by a later load.
//
// This is what makes the inlined groups pay: LGGPUFlatLoadFence fuses a run of
// flat loads into one completion CHECK, but a store ends the run, so the shape
// "load, check, store, load, check, store" costs one drain per group. With the
// loads adjacent, the late-fence scan reaches over the pure address arithmetic
// and drains once for the whole batch.
static bool BatchLoadsBeforeStores(BasicBlock &Block, AAResults &AA,
                                  bool AssumeDisjoint) {
  SmallVector<LoadInst *, 8> Loads;
  SmallVector<StoreInst *, 8> Stores;
  for (Instruction &I : Block) {
    if (auto *L = dyn_cast<LoadInst>(&I))
      Loads.push_back(L);
    else if (auto *S = dyn_cast<StoreInst>(&I))
      Stores.push_back(S);
  }
  if (Loads.size() < 2 || Stores.empty())
    return false;
  // Already batched?
  if (Loads.back()->comesBefore(Stores.front()))
    return true;
  for (StoreInst *S : Stores) {
    MemoryLocation StoreLoc = MemoryLocation::get(S);
    for (LoadInst *L : Loads) {
      if (!S->comesBefore(L))
        continue; // this load is already ahead of the store
      MemoryLocation LoadLoc = MemoryLocation::get(L);
      if (!AssumeDisjoint && !AA.isNoAlias(StoreLoc, LoadLoc))
        return false;
    }
  }
  Instruction *Terminator = Block.getTerminator();
  for (StoreInst *S : Stores)
    S->moveBefore(Terminator);
  return true;
}

// Rewrite the loop so a whole K-group body runs in one block.
//
//   head:  if (index + K <= count) -> fast else -> body
//   fast:  <K inlined bodies>; -> latch (step K)
//   body:  <original body>;    -> latch (step 1)
//
// Only a single-block body is inlined: with a branch inside it the copies would
// land in different blocks and the fence fusion this is for would not happen
// anyway.
static void UnrollGroupBody(Function &F, BasicBlock &Body, BasicBlock &Preheader,
                            Instruction *GroupOffset, BasicBlock *Header,
                            BasicBlock *Latch, PHINode *Group, PHINode *Step,
                            Value *Groups, Value *BatchAllowed, AAResults &AA) {
  const unsigned K = GroupUnroll;
  if (K < 2)
    return;
  Instruction *BodyEnd = Body.getTerminator();
  if (!BodyEnd || BodyEnd->getNumSuccessors() != 1 ||
      BodyEnd->getSuccessor(0) != Latch)
    return; // the body branches somewhere else; leave the shape alone
  for (BasicBlock *Pred : predecessors(Latch))
    if (Pred != &Body)
      return; // several paths into the latch: leave the shape alone
  // A huge body would turn into K huge bodies; the win is latency, not width.
  unsigned Size = 0;
  for (Instruction &I : Body)
    if (!I.isTerminator())
      ++Size;
  if (Size > 40)
    return;

  LLVMContext &C = F.getContext();
  Type *I32 = Type::getInt32Ty(C);
  BasicBlock *Fast = BasicBlock::Create(C, "groups.fast", Latch->getParent(),
                                        Latch);

  IRBuilder<> H(Header->getTerminator());
  Value *PlusK = H.CreateAdd(Group, H.getInt32(K), "groups.next.k");
  Value *Fits = H.CreateICmpULE(PlusK, Groups, "groups.fits");
  // The batched path moves every store behind every load, which is only sound
  // when no later load can observe an earlier store. Alias analysis cannot see
  // that from two generic pointers; the driver proves it per dispatch and
  // publishes the answer in bit 24 of the packed geometry word. Take the fast
  // path only when it says so.
  if (!BatchAllowed)
    return; // nothing proved this dispatch disjoint: keep the plain loop
  Fits = H.CreateAnd(Fits, BatchAllowed, "groups.batch.fits");

  IRBuilder<> B(Fast);
  DenseMap<Value *, Value *> VMap;
  for (unsigned J = 0; J < K; ++J) {
    Value *Index = J ? B.CreateAdd(Group, B.getInt32(J), "groups.index.fast") : Group;
    for (Instruction &I : Body) {
      if (I.isTerminator())
        continue;
      if (&I == GroupOffset) {
        Value *Copy = B.CreateAdd(I.getOperand(0), Index, "groups.offset.fast");
        VMap[&I] = Copy;
        continue;
      }
      Instruction *Copy = I.clone();
      for (Use &Op : Copy->operands()) {
        auto It = VMap.find(Op.get());
        if (It != VMap.end())
          Op.set(It->second);
      }
      B.Insert(Copy);
      VMap[&I] = Copy;
    }
  }
  B.CreateBr(Latch);
  Step->addIncoming(H.getInt32(K), Fast);
  BatchLoadsBeforeStores(*Fast, AA, true);

  // Header now chooses the fast path, and the body is the scalar tail.
  Header->getTerminator()->eraseFromParent();
  IRBuilder<> H2(Header);
  H2.CreateCondBr(Fits, Fast, &Body);
  (void)Preheader;
}


class LGGPUNativeGroupLoop : public FunctionPass {
public:
  static char ID;
  LGGPUNativeGroupLoop() : FunctionPass(ID) {}
  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<AAResultsWrapperPass>();
  }

  bool runOnFunction(Function &F) override {
    // Only the native OpenCL entry has a geometry record to step through.
    if (F.isDeclaration() || !F.hasFnAttribute("lggpu-opencl-geometry-base"))
      return false;
    if (F.hasFnAttribute("lggpu-opencl-group-loop"))
      return false;

    Instruction *GroupOffset = nullptr;
    SmallVector<CallInst *, 8> Geometry;
    for (Instruction &I : instructions(F))
      if (auto *Call = dyn_cast<CallInst>(&I))
        if (Function *Callee = Call->getCalledFunction())
          if (Callee->getIntrinsicID() == Intrinsic::lggpu_opencl_geometry)
            Geometry.push_back(Call);
    if (Geometry.empty())
      return false;

    LLVMContext &C = F.getContext();
    Type *I32 = Type::getInt32Ty(C);
    // The geometry intrinsic is not overloaded: passing a type list here
    // trips the name builder's arity assertion.
    Function *Geom = Intrinsic::getOrInsertDeclaration(
        F.getParent(), Intrinsic::lggpu_opencl_geometry);

    // One lane may cover several adjacent work-items; see WideItemAccesses.
    const unsigned Width = geometryOnlyInIndexes(F)
                              ? effectiveWidth(F, WideItems)
                              : 1;
    const bool Widened = WidenItemAccesses(F, Width);
    // The record keeps the launch as the application issued it: global size,
    // group count and offsets are all in the application's units. Every divide
    // by the item width happens here, in IR, so the geometry builtins a kernel
    // reads stay faithful and the launcher never has to know the width.
    const unsigned WideShift =
        Width > 1 ? llvm::Log2_32(Width) : 0;

    BasicBlock *OldEntry = &F.getEntryBlock();
    BasicBlock *Preheader = BasicBlock::Create(C, "groups.entry", &F, OldEntry);
    BasicBlock *Header = BasicBlock::Create(C, "groups.head", &F, OldEntry);
    BasicBlock *Latch = BasicBlock::Create(C, "groups.latch", &F, OldEntry);
    BasicBlock *Exit = BasicBlock::Create(C, "groups.exit", &F, OldEntry);

    /* A kernel the vector rewrite cannot take - a reduction into an atomic, a
     * kernel with no loads at all - still has to honour the launcher's item
     * contract: with `-lggpu-wide-items=N` the driver divides the group count by
     * N, so the shader must cover N times as many items per group. Instead of
     * widening the accesses, run the whole group loop N times and stride the
     * group offset by the submitted group count: iteration j handles the ids that
     * used to belong to group (g + j * groups_in_this_piece). Every item is covered
     * exactly once and the body is untouched, which is correct for any kernel.
     * Slow, but only for the kernels the vector shape cannot describe. */
    const bool Strided = !Widened && Width > 1;
    BasicBlock *ItemHead = nullptr, *ItemLatch = nullptr;
    if (Strided) {
      ItemHead = BasicBlock::Create(C, "items.head", &F, OldEntry);
      ItemLatch = BasicBlock::Create(C, "items.latch", &F, OldEntry);
    }

    IRBuilder<> B(Preheader);
    // The loop bound is the group count of THIS submission, not the API grid:
    // rusticl splits a large grid into submissions of max_grid_size groups and
    // the shader must stop at the end of its own chunk. The packed word keeps
    // get_num_groups() reporting the API grid, which the CTS exercises.
    Value *Stride = nullptr;
    Value *Packed =
        B.CreateCall(Geom, {B.getInt32(SlotPackedGeometry)}, "groups.geometry");
    Value *ChunkField = B.CreateAnd(
        B.CreateLShr(Packed, B.getInt32(8), "groups.chunk.shift"),
        B.getInt32(0xffff), "groups.chunk");
    Value *ChunkEmpty =
        B.CreateICmpEQ(ChunkField, B.getInt32(0), "groups.chunk.empty");
    Value *Groups = B.CreateSelect(ChunkEmpty, B.getInt32(1), ChunkField,
                                   "groups.count");
    if (Width > 1)
      Groups = B.CreateLShr(B.CreateAdd(Groups, B.getInt32(Width - 1)),
                            B.getInt32(WideShift), "groups.wide");
    B.CreateBr(Strided ? ItemHead : Header);

    B.SetInsertPoint(Header);
    PHINode *Group = B.CreatePHI(I32, 2, "groups.index");
    // With the item loop the group loop starts from the item header, not from
    // the preheader, or the PHI's predecessors would not match.
    Group->addIncoming(B.getInt32(0), Strided ? ItemHead : Preheader);
    B.CreateBr(OldEntry);

    // Every return leaves the body and moves on to the next work-group.
    // Remember which block each one lived in: those are the latch's
    // predecessors, and the step PHI below has to name them. A kernel that
    // stayed on the straight path keeps its frontend CFG (the return sits in a
    // join block, not in the old entry), which is only possible since the
    // if-conversion pass started removing divergence (journal 86.39).
    SmallVector<ReturnInst *, 4> Returns;
    SmallVector<BasicBlock *, 4> ReturnBlocks;
    for (BasicBlock &BB : F) {
      // The loop blocks above are still empty at this point.
      Instruction *Terminator = BB.getTerminator();
      if (auto *Ret = Terminator ? dyn_cast<ReturnInst>(Terminator) : nullptr)
        Returns.push_back(Ret);
    }
    for (ReturnInst *Ret : Returns) {
      BasicBlock *RetBlock = Ret->getParent();
      IRBuilder<> R(Ret);
      R.CreateBr(Latch);
      Ret->eraseFromParent();
      if (!is_contained(ReturnBlocks, RetBlock))
        ReturnBlocks.push_back(RetBlock);
    }

    // The record is written once per dispatch, so every field except the group
    // offsets is loop invariant. The intrinsic is not speculatable, so nothing
    // hoists these reads out of the new loop, and each one costs a flat-load
    // completion CHECK (~1.9 us measured per load in a 32-lane wave).
    // Kernel argument reads go the same way: the record is host-written and
    // read-only for the whole dispatch, so one read in the preheader serves
    // every work-group (journal section 60).
    SmallVector<CallInst *, 8> Kernargs;
    for (Instruction &I : instructions(F)) {
      auto *Call = dyn_cast<CallInst>(&I);
      if (!Call)
        continue;
      Function *Callee = Call->getCalledFunction();
      if (Callee && Callee->getIntrinsicID() == Intrinsic::lggpu_opencl_kernarg)
        Kernargs.push_back(Call);
    }
    for (CallInst *Call : Kernargs)
      Call->moveBefore(Preheader->getTerminator());

    for (CallInst *Call : Geometry) {
      unsigned Slot = cast<ConstantInt>(Call->getArgOperand(0))->getZExtValue();
      // The x offset is the base this dispatch starts from, constant for the
      // whole chunk; only its consumers change (see the rewrite below). y and z
      // stay because the launcher refuses grids that would need them.
      if (Slot == SlotGroupOffsetY || Slot == SlotGroupOffsetZ)
        continue;
      Call->moveBefore(Preheader->getTerminator());
    }

    // Everything the record reads feed is invariant too, and the body block is
    // the old entry block, so the whole index computation would be re-executed
    // for every work-group. That computation is not cheap: `local_id` is
    // `thread_id % local_size` and the ISA has no integer divide, so the
    // lowering expands it into a trial-subtraction chain of about forty
    // instructions (journal section 77). Hoist pure instructions out of the
    // body until nothing moves: the lane number, its remainder and quotient
    // then cost one expansion per dispatch instead of one per work-group.
    B.SetInsertPoint(Latch);
    // One is the plain loop; the unrolled fast path (below) makes it K.
    PHINode *Step =
        B.CreatePHI(I32, ReturnBlocks.size(), "groups.step");
    for (BasicBlock *RetBlock : ReturnBlocks)
      Step->addIncoming(B.getInt32(1), RetBlock);
    Value *Next = B.CreateAdd(Group, Step, "groups.next");
    Group->addIncoming(Next, Latch);
    B.CreateCondBr(B.CreateICmpULT(Next, Groups), Header,
                   Strided ? ItemLatch : Exit);

    B.SetInsertPoint(Exit);
    B.CreateRetVoid();

    if (Strided) {
      /* j * num_groups is uniform, so it is computed once per item iteration in
       * the item header, outside the group loop's body. */
      IRBuilder<> J(ItemHead);
      PHINode *Item = J.CreatePHI(I32, 2, "items.index");
      Item->addIncoming(J.getInt32(0), Preheader);
      // The stride is the number of groups THIS submission walks (the divided
      // chunk), not the launch-wide count: the launcher splits a large grid
      // into pieces and each piece must tile its own range exactly.
      Stride = J.CreateMul(Item, Groups, "items.stride");
      J.CreateBr(Header);
      IRBuilder<> L(ItemLatch);
      Value *NextItem = L.CreateAdd(Item, L.getInt32(1), "items.next");
      Item->addIncoming(NextItem, ItemLatch);
      L.CreateCondBr(L.CreateICmpULT(NextItem, L.getInt32(Width)), ItemHead,
                     Exit);
    }

    // A work-group offset becomes `record + index`; the existing lowering has
    // already turned it into `group_id * local_size + local_id`, so group g
    // computes exactly the ids a per-group dispatch would have produced.
    for (CallInst *Call : Geometry) {
      auto *Slot = dyn_cast<ConstantInt>(Call->getArgOperand(0));
      if (!Slot)
        continue;
      uint64_t Index = Slot->getZExtValue();
      // Only x varies: the launcher refuses grid[1] or grid[2] other than one,
      // and adding the loop index to y/z would hand a kernel that reads
      // get_group_id(1) an address that was never in the launch.
      if (Index != SlotGroupOffsetX)
        continue;
      // The read now lives in the preheader while the index is a loop value, so
      // the add belongs at the top of the body: it dominates every use there.
      IRBuilder<> R(&*OldEntry->getFirstInsertionPt());
      Value *Offset = R.CreateAdd(Call, Group, "groups.offset");
      GroupOffset = cast<Instruction>(Offset);
      Call->replaceAllUsesWith(Offset);
      // The add itself was rewritten into a self-reference; point it back at
      // the record read so the loop index is the only varying operand.
      cast<Instruction>(Offset)->setOperand(0, Call);
      // The loop index counts groups of (32 * V) items here, so the record's
      // offset - still in application groups - shrinks by the same factor.
      // Built after the rewrite above, or it would be caught by it.
      // Only the vectorised shape works in wide groups, where group g holds
      // 32 * V items and the index is the wide group number. The strided
      // fallback keeps the application's group units - its whole point is that
      // every pass looks exactly like a normal work-group to the kernel - and
      // strides from the undivided offset instead.
      if (Widened && Width > 1) {
        Value *Base =
            R.CreateLShr(Call, R.getInt32(WideShift), "groups.wide.base");
        cast<Instruction>(Offset)->setOperand(0, Base);
      }
    }

    // The item loop strides each pass over the grid by the launch-wide group
    // count: `record + group + j * num_groups`. Folded here, after the rewrite
    // above, so the group offset stays the single varying add the loop built.
    if (Strided && GroupOffset) {
      IRBuilder<> R(GroupOffset->getNextNode());
      Value *Sum = R.CreateAdd(GroupOffset, Stride, "items.offset");
      GroupOffset->replaceAllUsesWith(Sum);
      cast<Instruction>(Sum)->setOperand(0, GroupOffset);
    }

    // The packed word above shares its storage with work_dim, so mask every
    // work_dim read back down to the low byte the frontend writes.
    for (CallInst *Call : Geometry) {
      auto *Slot = dyn_cast<ConstantInt>(Call->getArgOperand(0));
      if (!Slot || Slot->getZExtValue() != SlotWorkDim)
        continue;
      IRBuilder<> R(Call->getNextNode());
      Value *Dim = R.CreateAnd(Call, R.getInt32(0xff), "groups.workdim");
      Call->replaceAllUsesWith(Dim);
      cast<Instruction>(Dim)->setOperand(0, Call);
    }

    // Do this last: the rewrites above are what makes the group index reach
    // the address computation, so anything hoisted before them would look
    // invariant while it is not. Whatever is still pure after the rewrites --
    // the lane number and the remainder/quotient the lowering derives from it
    // -- then moves to the preheader once per dispatch instead of per group.
    HoistLoopInvariants(*OldEntry, Preheader);

    // One work-group per iteration leaves the wave waiting: a flat load costs
    // its full latency because nothing else is in flight, and the completion
    // CHECK that follows can only drain what has been issued. Inline several
    // groups into one basic block so the machine scheduler can issue their
    // loads back to back; LGGPUFlatLoadFence then fuses them into one CHECK
    // (it already fuses independent loads within a block), which is where the
    // latency hiding comes from. The tail keeps the plain loop, so the unrolled
    // path only runs when a whole K-group body fits.
    // The item loop below owns the latch, so the unrolled fast path (which
    // rewires the latch) only applies to the plain vectorised shape.
    if (Strided)
      GroupOffset = nullptr;
    if (GroupOffset) {
      IRBuilder<> F2(Preheader->getTerminator());
      // i1, so it can be and-ed with the "a whole K-group body fits" compare.
      Value *BatchBit = F2.CreateAnd(
          F2.CreateLShr(Packed, F2.getInt32(24), "groups.batch.shift"),
          F2.getInt32(1), "groups.batch.bit");
      Value *BatchAllowed = F2.CreateICmpNE(BatchBit, F2.getInt32(0),
                                           "groups.batch.allowed");
      UnrollGroupBody(F, *OldEntry, *Preheader, GroupOffset, Header, Latch,
                      Group, Step, Groups, BatchAllowed,
                      getAnalysis<AAResultsWrapperPass>().getAAResults());
    }
    HoistLoopInvariants(*OldEntry, Preheader);

    F.addFnAttr("lggpu-opencl-group-loop");
    return true;
  }
};
} // namespace

char LGGPUNativeGroupLoop::ID = 0;
INITIALIZE_PASS(LGGPUNativeGroupLoop, "lggpu-native-group-loop",
                "LGGPU native OpenCL work-group loop", false, false)

FunctionPass *llvm::createLGGPUNativeGroupLoopPass() {
  return new LGGPUNativeGroupLoop();
}
