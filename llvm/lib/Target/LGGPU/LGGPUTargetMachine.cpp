//===-- LGGPUTargetMachine.cpp - Define TargetMachine for LGGPU -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "LGGPUTargetMachine.h"
#include "LGGPU.h"
#include "LGGPUMachineFunctionInfo.h"
#include "LGGPUSchedStrategy.h"
#include "TargetInfo/LGGPUTargetInfo.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/CodeGen/Passes.h"
#include "llvm/CodeGen/TargetLoweringObjectFileImpl.h"
#include "llvm/CodeGen/TargetPassConfig.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Metadata.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/PassRegistry.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Target/TargetOptions.h"
#include <optional>

using namespace llvm;

extern "C" LLVM_ABI LLVM_EXTERNAL_VISIBILITY void LLVMInitializeLGGPUTarget() {
  RegisterTargetMachine<LGGPUTargetMachine> X(getTheLGGPUTarget());
  initializeLGGPUFlatLoadFencePass(*PassRegistry::getPassRegistry());
  initializeLGGPULoopLoadHoistPass(*PassRegistry::getPassRegistry());
  initializeLGGPUPromoteConstToSGPRPass(*PassRegistry::getPassRegistry());
  initializeLGGPUUnmodelledCheckPass(*PassRegistry::getPassRegistry());
  initializeLGGPUNarrowIntOpsPass(*PassRegistry::getPassRegistry());
  initializeLGGPUNativeGroupLoopPass(*PassRegistry::getPassRegistry());
  initializeLGGPULowerSMAtomicsPass(*PassRegistry::getPassRegistry());
  initializeLGGPUOpenCLLoweringPass(*PassRegistry::getPassRegistry());
  initializeLGGPUSIMTControlPass(*PassRegistry::getPassRegistry());
  initializeLGGPUIfConvertPass(*PassRegistry::getPassRegistry());
  initializeLGGPUVectorScalarizePass(*PassRegistry::getPassRegistry());
  initializeLGGPUWideLoadPass(*PassRegistry::getPassRegistry());
  initializeLGGPUMatrixizePass(*PassRegistry::getPassRegistry());
  initializeLGGPUDot4Pass(*PassRegistry::getPassRegistry());
  initializeLGGPUUniformControlPass(*PassRegistry::getPassRegistry());
}

static Reloc::Model getEffectiveRelocModel(std::optional<Reloc::Model> RM) {
  return RM.value_or(Reloc::Static);
}

// clang records `__attribute__((reqd_work_group_size(X, Y, Z)))` as a metadata
// node of three integer constants.  It is the only compile-time statement of
// the group width in the IR: the native OpenCL ABIs read the actual size out of
// the dispatch record, so the value is not otherwise available at compile time.
unsigned llvm::declaredGroupLanes(const Function &F) {
  const MDNode *MD = F.getMetadata("reqd_work_group_size");
  if (!MD)
    return 0;
  unsigned Lanes = 1;
  for (const MDOperand &Op : MD->operands()) {
    const auto *C = dyn_cast<ConstantAsMetadata>(Op.get());
    const auto *CI = C ? dyn_cast<ConstantInt>(C->getValue()) : nullptr;
    if (!CI)
      return 0; // Malformed metadata: do not guess a width.
    Lanes *= unsigned(CI->getZExtValue());
  }
  return Lanes;
}

LGGPUTargetMachine::LGGPUTargetMachine(const Target &T, const Triple &TT,
                                       StringRef CPU, StringRef FS,
                                       const TargetOptions &Options,
                                       std::optional<Reloc::Model> RM,
                                       std::optional<CodeModel::Model> CM,
                                       CodeGenOptLevel OL, bool JIT)
    : CodeGenTargetMachineImpl(
          T, "e-p:64:64-i16:16-i32:32-i64:64-f16:16-f32:32-f64:64-n32-S64", TT,
          CPU, FS, Options, getEffectiveRelocModel(RM),
          getEffectiveCodeModel(CM, CodeModel::Small), OL),
      Subtarget(TT, CPU, FS, *this, Options, getCodeModel(), OL),
      TLOF(std::make_unique<TargetLoweringObjectFileELF>()) {
  initAsmInfo();
}

TargetTransformInfo
LGGPUTargetMachine::getTargetTransformInfo(const Function &F) const {
  return getLGGPUTargetTransformInfo(this, F);
}

MachineFunctionInfo *LGGPUTargetMachine::createMachineFunctionInfo(
    BumpPtrAllocator &Allocator, const Function &F,
    const TargetSubtargetInfo *STI) const {
  return LGGPUMachineFunctionInfo::create<LGGPUMachineFunctionInfo>(Allocator,
                                                                    F, STI);
}

// Per-function scheduling choice, in the shape the other GPU backend uses: the
// decision is read from the machine function rather than from a global flag, so
// it can differ per subtarget and per function.
//
// 2026-11-13: this used to return nullptr unless the function carried
// lggpu-sched-strategy="occ", which meant that turning the pass on gave the
// *generic* strategy and left LGGPUMaxOccupancySchedStrategy -- the only one with the
// revert stage -- unreached. The strategy is now the target's default for every
// function whose pass runs; the attribute remains as the explicit way to ask
// for it, and is thereby redundant, but removing a knob that documents itself
// costs more than keeping it.
ScheduleDAGInstrs *
LGGPUTargetMachine::createMachineScheduler(MachineSchedContext *C) const {
  auto *DAG =
      new LGGPUScheduleDAGMILive(
          C, std::make_unique<LGGPUMaxOccupancySchedStrategy>(C),
          /*EnableTwoStage=*/true);
  // Match AMDGPU's clustering mutations so independent loads/stores targeting
  // adjacent offsets stay grouped for coalescing and combined CHECK waits.
  DAG->addMutation(createLoadClusterDAGMutation(DAG->TII, DAG->TRI));
  DAG->addMutation(createStoreClusterDAGMutation(DAG->TII, DAG->TRI));
  DAG->addMutation(createLGGPUIGroupLPMutation());
  DAG->addMutation(createLGGPUBarrierLatencyMutation());
  return DAG;
}

ScheduleDAGInstrs *
LGGPUTargetMachine::createPostMachineScheduler(MachineSchedContext *C) const {
  auto *DAG =
      new ScheduleDAGMI(C, std::make_unique<PostGenericScheduler>(C),
                        /*RemoveKillFlags=*/true);
  DAG->addMutation(createLoadClusterDAGMutation(DAG->TII, DAG->TRI));
  DAG->addMutation(createStoreClusterDAGMutation(DAG->TII, DAG->TRI));
  DAG->addMutation(createLGGPUIGroupLPMutation());
  DAG->addMutation(createLGGPUBarrierLatencyMutation());
  return DAG;
}

namespace {
class LGGPUPassConfig : public TargetPassConfig {
public:
  LGGPUPassConfig(LGGPUTargetMachine &TM, PassManagerBase &PM)
      : TargetPassConfig(TM, PM) {}

  LGGPUTargetMachine &getLGGPUTargetMachine() const {
    return getTM<LGGPUTargetMachine>();
  }

  bool addInstSelector() override;
  void addIRPasses() override;
  void addPreRegAlloc() override;
  void addPreEmitPass() override;
};
} // namespace

TargetPassConfig *LGGPUTargetMachine::createPassConfig(PassManagerBase &PM) {
  return new LGGPUPassConfig(*this, PM);
}

// The generic pipeline still owns legalization, scheduling and allocation.
// These hooks add only LGGPU-specific steps; they are not independent compiler
// implementations. In particular, do not move the late completion checks
// before scheduling, where a dependent read could be moved ahead of the wait.
bool LGGPUPassConfig::addInstSelector() {
  // CodeGenPrepare may form or change branches. Check the final IR here,
  // after generic IR preparation and before SelectionDAG creates machine CFG.
  addPass(createLGGPUUniformControlPass());
  addPass(createLGGPUISelDag(getLGGPUTargetMachine()));
  return false;
}

void LGGPUPassConfig::addIRPasses() {
  // Test-only escape hatch: this pass is unreachable behind the IR admission
  // checks (see the flag's comment), so a run that wants to see its output asks
  // for it alone instead of for the whole pipeline minus a check.
  if (LGGPUIfConvertStandalone) {
    addPass(createLGGPUIfConvertPass());
    return;
  }
  // Append our IR expansion/check to the generic IR-pass hook. Generic
  // CodeGenPrepare and ISel preparation still run afterward; this is not
  // the final IR pass. Diagnose unsupported contracts before SelectionDAG
  // legalization can turn them into an anonymous unsupported libcall.
  TargetPassConfig::addIRPasses();
  addPass(createLGGPUOpenCLLoweringPass());
  addPass(createLGGPULowerSMAtomicsPass());
  // 8- and 16-bit integers are storage types here: widen their
  // arithmetic before the unmodelled-operation check judges it.
  addPass(createLGGPUNarrowIntOpsPass());
  addPass(createLGGPUUnmodelledCheckPass());
  // Predicate the small divergent diamonds (a reduction's guarded local
  // update is the shape that matters) so the predication pass below is not
  // entered at all: once it is, the kernel becomes an item interpreter and a
  // wave costs 28 us instead of 0.02 us.
  addPass(createLGGPUIfConvertPass());
  addPass(createLGGPUSIMTControlPass());
  addPass(createLGGPUVectorScalarizePass());
  // Those two lower narrow values by introducing fresh narrow arithmetic of
  // their own, so the promotion has to run again after them.
  addPass(createLGGPUNarrowIntOpsPass());
  // Collapse "one dispatch per work-group" into a loop inside the wave. Runs
  // last so the loop encloses every lowering this file performs; the count
  // still comes from the launch record, so single-group submissions are
  // unchanged apart from one taken branch.
  addPass(createLGGPUNativeGroupLoopPass());
  // Must run after every pass that rebuilds the body -- the group-loop pass
  // above wraps the kernel in a loop and the merged load did not survive it. It
  // also has to run after the OpenCL lowering, which is what records the buffer
  // alignment the 16-byte gate needs, and after the vector scalariser, which
  // would take a wide value apart.
  addPass(createLGGPUWideLoadPass());
  // After the OpenCL lowering, like the merge above: the pattern needs to exist
  // in plain IR form, and the lowering is what turns kernel arguments into the
  // values it matches.  It fires only on the shape that is provably equivalent
  // to the tensor row -- see the header for why a looser match would be wrong.
  addPass(createLGGPUMatrixizePass());
  // The four-byte dot product must be captured before selection: by then the
  // byte extraction has been folded into a bit-field extract and the selector's
  // matcher cannot see it.
  addPass(createLGGPUDot4Pass());
}

void LGGPUPassConfig::addPreRegAlloc() {
  addPass(createLGGPUPromoteConstToSGPRPass());
  TargetPassConfig::addPreRegAlloc();
}

void LGGPUPassConfig::addPreEmitPass() {
  TargetPassConfig::addPreEmitPass();
  // Hoisting runs *after* the fence pass on purpose: the load and the CHECK
  // that fences it then exist as a pair, so both can move to the loop
  // preheader together.
  addPass(createLGGPUFlatLoadFencePass());
  addPass(createLGGPULoopLoadHoistPass());
}

// The strategy and its registration live in different files on purpose: the
// strategy needs GenericScheduler's protected interface, and the registration
// has to sit in a translation unit that is always linked in.  A registry entry
// in a file nothing references is discarded by the linker, which is how the
// first attempt at this ended up building cleanly and appearing in no flag list
// at all.  AMDGPU splits them the same way, with its registrations in
// AMDGPUTargetMachine.cpp.
//
// Selected with -misched=lggpu-occ; the default remains the target's own
// choice, so nothing changes unless asked for.
static ScheduleDAGInstrs *createLGGPUSchedStrategy(MachineSchedContext *C) {
  auto *DAG =
      new LGGPUScheduleDAGMILive(
          C, std::make_unique<LGGPUMaxOccupancySchedStrategy>(C),
          /*EnableTwoStage=*/true);
  DAG->addMutation(createLoadClusterDAGMutation(DAG->TII, DAG->TRI));
  DAG->addMutation(createStoreClusterDAGMutation(DAG->TII, DAG->TRI));
  DAG->addMutation(createLGGPUIGroupLPMutation());
  DAG->addMutation(createLGGPUBarrierLatencyMutation());
  return DAG;
}

static ScheduleDAGInstrs *createLGGPUMaxILPSchedStrategy(MachineSchedContext *C) {
  auto *DAG = new LGGPUScheduleDAGMILive(
      C, std::make_unique<LGGPUMaxILPSchedStrategy>(C));
  DAG->addMutation(createLoadClusterDAGMutation(DAG->TII, DAG->TRI));
  DAG->addMutation(createStoreClusterDAGMutation(DAG->TII, DAG->TRI));
  DAG->addMutation(createLGGPUIGroupLPMutation());
  DAG->addMutation(createLGGPUBarrierLatencyMutation());
  return DAG;
}

static ScheduleDAGInstrs *
createLGGPUMaxMemClauseSchedStrategy(MachineSchedContext *C) {
  auto *DAG = new LGGPUScheduleDAGMILive(
      C, std::make_unique<LGGPUMaxMemClauseSchedStrategy>(C));
  DAG->addMutation(createLoadClusterDAGMutation(DAG->TII, DAG->TRI));
  DAG->addMutation(createStoreClusterDAGMutation(DAG->TII, DAG->TRI));
  DAG->addMutation(createLGGPUBarrierLatencyMutation());
  return DAG;
}

static ScheduleDAGInstrs *createLGGPUMinRegSchedStrategy(MachineSchedContext *C) {
  auto *DAG = new LGGPUScheduleDAGMILive(
      C, std::make_unique<LGGPUMinRegSchedStrategy>(C));
  DAG->addMutation(createLoadClusterDAGMutation(DAG->TII, DAG->TRI));
  DAG->addMutation(createStoreClusterDAGMutation(DAG->TII, DAG->TRI));
  return DAG;
}

static MachineSchedRegistry
    LGGPUSchedRegistry("lggpu-occ",
                       "LGGPU scheduler: occupancy + two-stage load batching",
                       createLGGPUSchedStrategy);

static MachineSchedRegistry
    LGGPUMaxILPSchedRegistry("lggpu-ilp",
                             "LGGPU scheduler: ILP / latency-first",
                             createLGGPUMaxILPSchedStrategy);

static MachineSchedRegistry
    LGGPUMaxMemClauseSchedRegistry("lggpu-mem-clause",
                                   "LGGPU scheduler: maximize memory clauses",
                                   createLGGPUMaxMemClauseSchedStrategy);

static MachineSchedRegistry
    LGGPUMinRegSchedRegistry("lggpu-min-reg",
                             "LGGPU scheduler: minimum register pressure",
                             createLGGPUMinRegSchedStrategy);
