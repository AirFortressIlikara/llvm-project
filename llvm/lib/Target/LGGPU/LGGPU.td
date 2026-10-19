//===-- LGGPU.td - LG200 target definition ----------------------*- tablegen -*-===//
//
// Phase-1 MC layer definition.  Instruction encodings and operand semantics
// are generated from the instruction catalog into generated/ by
// tools/gen_td.py; this file wires the pieces together for llvm-tblgen.
//
//===----------------------------------------------------------------------===//

include "llvm/Target/Target.td"

// ---- target declaration ---------------------------------------------------
def LGGPUInstrInfo : InstrInfo;

def LGGPU : Target {
  let InstructionSet = LGGPUInstrInfo;
}

// ---- subtarget -------------------------------------------------------------
def FeatureLG200 : SubtargetFeature<"lg200", "HasLG200", "true",
                                    "LG200 ISA version 200">;
def FeatureLG210 : SubtargetFeature<"lg210", "HasLG210", "true",
                                    "LG210 ISA version 210">;

def : ProcessorModel<"lg200", NoSchedModel, [FeatureLG200]>;
def : ProcessorModel<"lg210", NoSchedModel, [FeatureLG210]>;

// ---- registers + instructions (generated) ---------------------------------
include "generated/LGGPURegisterInfo.td"
include "generated/LGGPUInstrInfo.td"

// Replace the generic pseudos' PointerLikeRegClass operands with a real
// register class (llvm-tblgen rejects target pseudos that keep ptr_rc).
defm : RemapAllTargetPseudoPointerOperands<SGPR>;

// ---- calling convention ---------------------------------------------------
include "LGGPUCallingConv.td"

// ---- phase 2 instruction patterns -----------------------------------------
include "LGGPUInstructions.td"
