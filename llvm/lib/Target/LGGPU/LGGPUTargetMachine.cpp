//===-- LGGPUTargetMachine.cpp - Define TargetMachine for LGGPU -----------===//
#include "LGGPUTargetMachine.h"
#include "LGGPU.h"
#include "LGGPUMachineFunctionInfo.h"
#include "LGGPUSchedStrategy.h"
#include "TargetInfo/LGGPUTargetInfo.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/CodeGen/Passes.h"
#include "llvm/CodeGen/TargetLoweringObjectFileImpl.h"
#include "llvm/CodeGen/TargetPassConfig.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/PassRegistry.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Target/TargetOptions.h"
#include <optional>

using namespace llvm;

extern "C" LLVM_ABI LLVM_EXTERNAL_VISIBILITY void
LLVMInitializeLGGPUTarget() {
  RegisterTargetMachine<LGGPUTargetMachine> X(getTheLGGPUTarget());
  initializeLGGPUFlatLoadFencePass(*PassRegistry::getPassRegistry());
  initializeLGGPULoopLoadHoistPass(*PassRegistry::getPassRegistry());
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

LGGPUTargetMachine::LGGPUTargetMachine(
    const Target &T, const Triple &TT, StringRef CPU, StringRef FS,
    const TargetOptions &Options, std::optional<Reloc::Model> RM,
    std::optional<CodeModel::Model> CM, CodeGenOptLevel OL, bool JIT)
    : CodeGenTargetMachineImpl(
          T, "e-p:64:64-i16:16-i32:32-i64:64-f16:16-f32:32-f64:64-n32-S64", TT, CPU, FS, Options,
          getEffectiveRelocModel(RM),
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

// Per-function scheduling choice, in the shape the other GPU backend uses: the decision is read from the machine function
// rather than from a global flag, so it can differ per subtarget and per function.  The attribute is honoured only when it
// names the one strategy this target has; an unknown value falls back to the generic scheduler rather than failing, because
// a scheduler choice should never be able to break compilation.
//
// Nothing opts in today.  The default is nullptr (generic scheduler), so this changes no generated code; it exists so that a
// per-chip or per-kernel difference has somewhere to be expressed when a measurement calls for one.  No processor name is
// special-cased here on purpose -- neither of the two processors this backend defines has been measured to need a different
// scheduler, and inventing that distinction ahead of evidence is what the note in LGGPUSubtarget.h warns against.
//
// 2026-11-13: this used to return nullptr unless the function carried lggpu-sched-strategy="occ", which meant that turning
// the pass on gave the *generic* strategy and left LGGPUSchedStrategy -- the only one with the revert stage -- unreached.
// The strategy is now the target's default for every function whose pass runs; the attribute remains as the explicit way
// to ask for it, and is thereby redundant, but removing a knob that documents itself costs more than keeping it.
ScheduleDAGInstrs *
LGGPUTargetMachine::createMachineScheduler(MachineSchedContext *C) const {
  return new LGGPUScheduleDAGMILive(C, std::make_unique<LGGPUSchedStrategy>(C));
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
  // wave costs 28 us instead of 0.02 us (journal 86.35, 86.37).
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
  // Must run after every pass that rebuilds the body -- the group-loop pass above wraps the kernel in a loop and the
  // merged load did not survive it.  It also has to run after the OpenCL lowering, which is what records the buffer
  // alignment the 16-byte gate needs, and after the vector scalariser, which would take a wide value apart.
  addPass(createLGGPUWideLoadPass());
  // After the OpenCL lowering, like the merge above: the pattern needs to exist in plain IR form, and the lowering is what
  // turns kernel arguments into the values it matches.  It fires only on the shape that is provably equivalent to the tensor
  // row -- see the header for why a looser match would be wrong.
  addPass(createLGGPUMatrixizePass());
  // The four-byte dot product must be captured before selection: by then the byte extraction has
  // been folded into a bit-field extract and the selector's matcher cannot see it.
  addPass(createLGGPUDot4Pass());
}

void LGGPUPassConfig::addPreEmitPass() {
  TargetPassConfig::addPreEmitPass();
  // Hoisting runs *after* the fence pass on purpose: the load and the CHECK
  // that fences it then exist as a pair, so both can move to the loop
  // preheader together (journal section 58).
  addPass(createLGGPUFlatLoadFencePass());
  addPass(createLGGPULoopLoadHoistPass());
}

// The strategy and its registration live in different files on purpose: the strategy needs GenericScheduler's protected
// interface, and the registration has to sit in a translation unit that is always linked in.  A registry entry in a file
// nothing references is discarded by the linker, which is how the first attempt at this ended up building cleanly and
// appearing in no flag list at all.  AMDGPU splits them the same way, with its registrations in AMDGPUTargetMachine.cpp.
//
// Selected with -misched=lggpu-occ; the default remains the target's own choice, so nothing changes unless asked for.
static ScheduleDAGInstrs *
createLGGPUSchedStrategy(MachineSchedContext *C) {
  return new LGGPUScheduleDAGMILive(C, std::make_unique<LGGPUSchedStrategy>(C));
}

static MachineSchedRegistry
    LGGPUSchedRegistry("lggpu-occ",
                       "LGGPU scheduler: register excess outranks latency",
                       createLGGPUSchedStrategy);
