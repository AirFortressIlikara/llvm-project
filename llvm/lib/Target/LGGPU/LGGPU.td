//===-- LGGPU.td - LG200 target definition ----------------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Shared MC and CodeGen target definition. Encodings and operand semantics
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

// The scheduling model is the measured one (see the include below).  It was NoSchedModel until the per-
// instruction costs were measured, which meant every instruction looked like one cycle to the machine
// scheduler and there was no reason to interleave a dependent chain.
//
// The machine model is declared here rather than in LGGPUSchedule.td because ProcessorModel names it, and
// TableGen needs the definition first; that file holds the per-instruction resources, which have to follow the
// instruction definitions instead.
def LGGPUSchedModel : SchedMachineModel {
  // One instruction issues per cycle.  Four waves share a SIMD, and this model is written from the point of
  // view of one wave, which is what every measurement used (one work-group).
  let IssueWidth = 1;
  // In-order: the measured behaviour is a stall on a dependent read, not reordering around it.
  let MicroOpBufferSize = 0;
  // Partial by design: only the 248 instructions with a measured latency are described.
  let CompleteModel = 0;
}

def : ProcessorModel<"lg200", LGGPUSchedModel, [FeatureLG200]>;
def : ProcessorModel<"lg210", LGGPUSchedModel, [FeatureLG210]>;

// ---- registers + instructions (generated) ---------------------------------
include "generated/LGGPURegisterInfo.td"
include "generated/LGGPUInstrInfo.td"

// Replace the generic pseudos' PointerLikeRegClass operands with a real
// register class (llvm-tblgen rejects target pseudos that keep ptr_rc).
defm : RemapAllTargetPseudoPointerOperands<SGPR>;

// ---- calling convention ---------------------------------------------------
include "LGGPUCallingConv.td"

// ---- compiler-only pseudos and return DAG node ----------------------------
include "LGGPUInstructions.td"

// ---- scheduling model -----------------------------------------------------
// Generated from work/bench/isa.tsv by work/ort-ep/gen_schedmodel.py, so the numbers in it are the measured
// ones rather than estimates.  It has to come after the instruction defs because its InstRW records name them.
include "LGGPUSchedule.td"
