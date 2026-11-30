//===-- LGGPUInstructions.td - Phase 2 instruction patterns ----*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Compiler-only pseudo instructions supplement the generated native rows.
// Their explicit/implicit operands describe liveness, register allocation and
// scheduling; AsmPrinter/MCInstLower expand them to the native wire format.
//
// IMPORTANT: The encoding is still driven by generated/LGGPUTables.inc via
// the table-driven MC layer.  These patterns only tell SelectionDAG which
// opcode to emit; the actual bits come from the MC encoder.
//
//===----------------------------------------------------------------------===//

// ---- operand types --------------------------------------------------------
// VGPROp and SGPROp are now defined in generated/LGGPURegisterInfo.td
// (included before this file) so that generated instruction defs can
// reference them.

// Immediate operands (phase 2: inline constants handled by the MC layer's
// general-source field encoding; here we just pass i32 immediates through).
def simm32 : Operand<i32> {
  let PrintMethod = "printSImm";
}

// Native instructions and their typed operands are generated in
// generated/LGGPUInstrInfo.td. Select() in LGGPUISelDAGToDAG.cpp chooses
// those opcodes directly; there are no handwritten arithmetic Pat records
// here. Keep this file for compiler-only pseudos whose liveness or expansion
// differs from the native wire format.
//
// Returns are also selected in C++: LGGPUISD::RET_GLUE becomes CHECK + EXIT.
// The native EXIT and NOP definitions already come from the generated file.
// This SDNode record is still required: llvm-tblgen generates the
// LGGPUISD::RET_GLUE enum and chain/glue descriptor from it, even though
// no Pat record selects it. Do not remove it as an unused arithmetic pattern.
def LGGPURetGlue : SDNode<"LGGPUISD::RET_GLUE", SDTNone,
                          [SDNPHasChain, SDNPOptInGlue, SDNPVariadic]>;

// The compiler-only mask setter lowers to one native S_MOV_IMM_B32 P0.
// A physical definition and chain order the following state observation;
// modelling it as an unrelated scalar temporary would hide the P0 change.
def SET_EXEC_MASK : Instruction {
  let Namespace = "LGGPU";
  let OutOperandList = (outs);
  let InOperandList = (ins i32imm:$mask);
  let Defs = [P0, SCC];
  let isPseudo = 1;
  let isConvergent = 1;
  let hasSideEffects = 1;
  let Size = 8;
}

// Scalar compares define the physical SCC condition, not an allocatable SGPR.
// Compiler pseudos keep that fact visible to scheduling. MC lowering
// supplies the native RD8=SCC field, preserving the public assembler syntax.
class LGGPUScalarCompare : Instruction {
  let Namespace = "LGGPU";
  let OutOperandList = (outs);
  let InOperandList = (ins SGPROp:$left, SGPROp:$right);
  let Defs = [SCC];
  let Uses = [];
  let isPseudo = 1;
  let isCompare = 1;
  let hasSideEffects = 0;
  let mayLoad = 0;
  let mayStore = 0;
  let Size = 8;
}
def SCALAR_CMP_LT_I32 : LGGPUScalarCompare;
def SCALAR_CMP_GT_U32 : LGGPUScalarCompare;

def SCALAR_CMP_EQ_I32 : LGGPUScalarCompare;
def SCALAR_CMP_NE_I32 : LGGPUScalarCompare;
def SCALAR_CMP_LE_I32 : LGGPUScalarCompare;
def SCALAR_CMP_GT_I32 : LGGPUScalarCompare;
def SCALAR_CMP_GE_I32 : LGGPUScalarCompare;
def SCALAR_CMP_LT_U32 : LGGPUScalarCompare;
def SCALAR_CMP_LE_U32 : LGGPUScalarCompare;
def SCALAR_CMP_GE_U32 : LGGPUScalarCompare;

def SCALAR_CMP_EQ_U32 : LGGPUScalarCompare;
def SCALAR_CMP_NE_U32 : LGGPUScalarCompare;

// Bit tests define SCC and share the scalar compare scheduling contract.
def SCALAR_BITCMP0_B32 : LGGPUScalarCompare {
  let OutOperandList = (outs SGPROp:$unused);
}
def SCALAR_BITCMP1_B32 : LGGPUScalarCompare {
  let OutOperandList = (outs SGPROp:$unused);
}

// Reverse bit tests encode the word as an immediate, retain ordinary RD8.
class LGGPUScalarBitCompareImmediate : LGGPUScalarCompare {
  let OutOperandList = (outs SGPROp:$unused);
  let InOperandList = (ins SGPROp:$index, simm32:$word);
}
def SCALAR_BITCMPREV0_IMM_B32 : LGGPUScalarBitCompareImmediate;
def SCALAR_BITCMPREV1_IMM_B32 : LGGPUScalarBitCompareImmediate;

// The old four-register model did not preserve the probe's pointer.
// Keep every input quad out of the four accumulator windows V64..V191 that the
// window forms read and write implicitly; a fixed destination alone would not
// prevent the allocator from placing a source on top of it.
//
// Both halves that are clear of those windows have to be offered: the quads
// below V64 (V4..V63) and the ones at V192..V255.  With only the low half the
// class has fifteen usable quads once V0 and the V64 window are reserved, and
// that is too few for the 112-block int8 GEMM: on 24.0.0git the greedy
// allocator answers the pressure by splitting each input range (222 lr-split
// copies) and inline-spilling it (109 spills, 218 scratch stores), which took
// the champion kernel from 2480 to 4911 instructions and made it refusable at
// the default spill budget.  The high half was never reachable because
// (trunc VGPR128, 16) keeps the first sixteen 4-aligned quads, i.e. V0..V63.
def MMA323Input : RegisterClass<"LGGPU", [v4i32], 128,
                                (add (trunc VGPR128, 16),
                                     (trunc (shl VGPR128, 48), 16))>;
def MMA323InputOp : RegisterOperand<MMA323Input>;

// A four-word tuple does not fit one scratch access, and the spiller records only
// the last instruction it inserts for a reload.  Splitting the reload into two
// sub-register definitions therefore left the first half out of LiveIntervals:
// the machine verifier reports "No live segment at use/def", and the allocator,
// unable to see those registers as live, put the address chain's temporaries on
// top of them -- the corruption this pseudo shape exists to prevent.  One
// pseudo per direction keeps the whole tuple in one definition, and
// expandPostRAPseudo turns it into the address advance plus two scratch accesses
// after allocation, when the registers are physical.
//
// $src/$dst is a VGPR128 operand: the spiller hands over either a VGPR128 or an
// MMA323Input virtual register, the latter being a subset of the former, so the
// class widens rather than conflicts.  The pseudo never reaches the encoder.
def SPILL_SAVE_V128 : Instruction {
  let Namespace = "LGGPU";
  let OutOperandList = (outs);
  let InOperandList = (ins VGPR128Op:$src, VGPROp:$addr);
  let isPseudo = 1;
  let mayStore = 1;
  let hasSideEffects = 0;
  let Size = 8;
}
def SPILL_RESTORE_V128 : Instruction {
  let Namespace = "LGGPU";
  let OutOperandList = (outs VGPR128Op:$dst);
  let InOperandList = (ins VGPROp:$addr);
  let isPseudo = 1;
  let mayLoad = 1;
  let hasSideEffects = 0;
  let Size = 8;
}

// Until its exact footprint is known, kill every VGPR and read only V64.
// This intentionally sacrifices register reuse instead of preserving stale
// SSA values. V64 separates the output from the input windows V0..V63.
class MMA323216Acc : Instruction {
  let Namespace = "LGGPU";
  let Size = 8;
  let OutOperandList = (outs);
  let InOperandList = (ins PREDOp:$pred, MMA323InputOp:$a, MMA323InputOp:$b, MMA323InputOp:$c);
  // A register-mask operand kills the remaining VGPRs and all tuple aliases.
  let Defs = [V64];
  let hasSideEffects = 1;
  let isConvergent = 1;
  let isPseudo = 1;
}
// In-place accumulation into the fixed 32-word window at V64: destination and
// accumulator are the same window, so the register mask narrows to V64..V95
// instead of killing every VGPR and the accumulated value survives between
// instructions. A and B stay the same 4-word constant windows as the acc form.
class MMA323216AccWin : Instruction {
  let Namespace = "LGGPU";
  let Size = 8;
  let OutOperandList = (outs);
  let InOperandList = (ins PREDOp:$pred, MMA323InputOp:$a, MMA323InputOp:$b);
  let hasSideEffects = 1;
  let isConvergent = 1;
  let isPseudo = 1;
  // The pseudo reads the whole accumulator window at V64. Naming it as a use
  // keeps the window's initialisation alive and orders it before the tensor
  // unit. It deliberately declares no defs: the hardware writes the window in
  // place, and a dead implicit def would drop the window from the live set
  // between two accumulations.
  //
  // Measured 2026-11-13: adding Defs for the same window makes it worse, not better -- the 8-k-block int8 kernel that builds with
  // Uses alone then fails with 232 machine code errors, and the small kernels with 100.  So the asymmetry is load-bearing and this
  // comment is the record of why.
  let Uses = [V64, V65, V66, V67, V68, V69, V70, V71, V72, V73, V74, V75, V76, V77, V78, V79, V80, V81, V82, V83, V84, V85, V86, V87, V88, V89, V90, V91, V92, V93, V94, V95];
}
def MMA323216_I8_I8_ACC_WIN : MMA323216AccWin;
def MMA323216_I8_U8_ACC_WIN : MMA323216AccWin;
def MMA323216_U8_I8_ACC_WIN : MMA323216AccWin;
def MMA323216_U8_U8_ACC_WIN : MMA323216AccWin;

// A second in-place window at V96..V127. The ISA does not fix the accumulator
// base: unofficial-loongarch-intrinsics-guide/code/lg200-instructions.tsv records
// "GA11 is the start of the accumulator tuple", and our own assembler encodes it
// freely (the same instruction with v64/v96/v128/v160 in the GA11 slot encodes
// 0x0040/0x0060/0x0080/0x00a0 at bits 8..18). Only this file and the MC lowering
// pinned it at V64.
//
// Why a clone and not one parameterised class: the window's extent is written as
// Uses = [V64..V95], and that list is what keeps the window live between two
// accumulations. A second static window is the same design with different
// register numbers, so the allocator models it with no new machinery. Two
// windows are what let one kernel keep two independent accumulation chains in
// flight; with one window every MMA serialises behind the previous one
// (measured 0.52 us per MMA, work-groups do not overlap).
class MMA323216AccWin2 : Instruction {
  let Namespace = "LGGPU";
  let Size = 8;
  let OutOperandList = (outs);
  let InOperandList = (ins PREDOp:$pred, MMA323InputOp:$a, MMA323InputOp:$b);
  let hasSideEffects = 1;
  let isConvergent = 1;
  let isPseudo = 1;
  let Uses = [V96, V97, V98, V99, V100, V101, V102, V103, V104, V105, V106, V107, V108, V109, V110, V111, V112, V113, V114, V115, V116, V117, V118, V119, V120, V121, V122, V123, V124, V125, V126, V127];
}
def MMA323216_I8_I8_ACC_WIN2 : MMA323216AccWin2;
def MMA323216_I8_U8_ACC_WIN2 : MMA323216AccWin2;
def MMA323216_U8_I8_ACC_WIN2 : MMA323216AccWin2;
def MMA323216_U8_U8_ACC_WIN2 : MMA323216AccWin2;

// Windows three and four, at V128 and V160. All of V64/V96/V128/V160 were
// measured to accumulate
// correctly (32-aligned bases, mismatch=0, chk=512), so the only reason these
// need new pseudos is that `Uses` is a static register list. They are cheap in a
// different way from windows one and two: VGPR128 is the allocatable class, so
// V128..V191 sit outside it and cost the allocator nothing at all.
//
// Only the int8 x int8 form is exposed for these two. That is the variant the
// shim actually calls, and adding all four would multiply the selection cases
// without a single caller.
class MMA323216AccWin3 : Instruction {
  let Namespace = "LGGPU";
  let Size = 8;
  let OutOperandList = (outs);
  let InOperandList = (ins PREDOp:$pred, MMA323InputOp:$a, MMA323InputOp:$b);
  let hasSideEffects = 1;
  let isConvergent = 1;
  let isPseudo = 1;
  let Uses = [V128, V129, V130, V131, V132, V133, V134, V135, V136, V137, V138, V139, V140, V141, V142, V143, V144, V145, V146, V147, V148, V149, V150, V151, V152, V153, V154, V155, V156, V157, V158, V159];
}
def MMA323216_I8_I8_ACC_WIN3 : MMA323216AccWin3;
def MMA323216_U8_U8_ACC_WIN3 : MMA323216AccWin3;

class MMA323216AccWin4 : Instruction {
  let Namespace = "LGGPU";
  let Size = 8;
  let OutOperandList = (outs);
  let InOperandList = (ins PREDOp:$pred, MMA323InputOp:$a, MMA323InputOp:$b);
  let hasSideEffects = 1;
  let isConvergent = 1;
  let isPseudo = 1;
  let Uses = [V160, V161, V162, V163, V164, V165, V166, V167, V168, V169, V170, V171, V172, V173, V174, V175, V176, V177, V178, V179, V180, V181, V182, V183, V184, V185, V186, V187, V188, V189, V190, V191];
}
def MMA323216_I8_I8_ACC_WIN4 : MMA323216AccWin4;
def MMA323216_U8_U8_ACC_WIN4 : MMA323216AccWin4;

def MMA323216_I8_I8_ACC : MMA323216Acc;
def MMA323216_I8_U8_ACC : MMA323216Acc;
def MMA323216_U8_I8_ACC : MMA323216Acc;
def MMA323216_U8_U8_ACC : MMA323216Acc;

// A block address is local to this function. The printer emits GETPC followed
// by a 64-bit add of (block_label - GETPC_label), resolved by the assembler.
// SCC is internal carry state and must not remain live across this pseudo.
def BLOCK_ADDRESS : Instruction {
  let Namespace = "LGGPU";
  let OutOperandList = (outs SGPR64Op:$dst);
  let InOperandList = (ins i64imm:$block);
  let isPseudo = 1;
  let Size = 24;
  let Defs = [SCC];
  let mayLoad = 0; let mayStore = 0; let hasSideEffects = 0;
}

// Scalar, uniform target; discard the native link pair. This terminator keeps
// LLVM's indirect-branch CFG edges instead of hiding a jump in an ALU node.
def JIRL_NOLINK : Instruction {
  let Namespace = "LGGPU";
  let OutOperandList = (outs);
  let InOperandList = (ins SGPR64Op:$target);
  let isPseudo = 1;
  let Size = 8;
  let isBranch = 1; let isIndirectBranch = 1;
  let isTerminator = 1; let isBarrier = 1;
  let mayLoad = 0; let mayStore = 0; let hasSideEffects = 1;
}

// The hardware word must be followed by the exact CZB-S0/zero partner.
// A single pseudo keeps the pair indivisible through scheduling and emission.
// Tying index/result to S0 preserves the old index until the native read;
// the SGPR64 operand keeps BOTH adjacent data words live through allocation.
def MovindexS0 : RegisterClass<"LGGPU", [i32], 32, (add S0)>;
def MovindexS0Op : RegisterOperand<MovindexS0>;
def EXTRACT_SGPR_WORD : Instruction {
  let Namespace = "LGGPU";
  let OutOperandList = (outs MovindexS0Op:$result);
  let InOperandList = (ins SGPR64Op:$words, MovindexS0Op:$index, SGPROp:$zero);
  let Constraints = "$result = $index";
  let isPseudo = 1;
  let Size = 24; // native read, rigid partner, completion CHECK
  let Uses = [SCC];
  let Defs = [SCC];
  let isConvergent = 1;
  let mayLoad = 0; let mayStore = 0; let hasSideEffects = 0;
}

// Execution-environment read. The native row writes a scalar destination; one
// pseudo pins that destination to S0 and copies it to the IR value's VGPR, so
// the pair cannot be split by scheduling. hasSideEffects keeps a read of the
// (launch-dependent) environment from being folded, duplicated or hoisted.
def READ_ENV_REG : Instruction {
  let Namespace = "LGGPU";
  let OutOperandList = (outs VGPROp:$vdst);
  let InOperandList = (ins i32imm:$sel);
  let isPseudo = 1;
  let Size = 16; // getreg S0, sel ; v_mov_b32 vdst, S0
  let Defs = [S0];
  let mayLoad = 0; let mayStore = 0; let hasSideEffects = 1;
  let isConvergent = 1;
}

// User SGPR read: one instruction, `v_mov_b32 vdst, sN`. The dispatch packet
// writes those scalars before the shader starts, so this is the only way to
// see a value the launch itself supplied (kernarg pointer, dispatch ids).
def READ_SGPR : Instruction {
  let Namespace = "LGGPU";
  let OutOperandList = (outs VGPROp:$vdst);
  let InOperandList = (ins i32imm:$idx);
  let isPseudo = 1;
  let Size = 8; // v_mov_b32 vdst, sN
  let mayLoad = 0; let mayStore = 0; let hasSideEffects = 1;
  let isConvergent = 1;
}

// The legacy row encodes RD8, but its tested SCC form has no ordinary
// scalar-register output. Keep this flag def explicit instead of inventing
// an unused SGPR result or treating its flag as an untracked side effect.
def LEGACY_NE_SCC : Instruction {
  let Namespace = "LGGPU";
  let OutOperandList = (outs);
  let InOperandList = (ins SGPROp:$lhs, SGPROp:$rhs);
  let isPseudo = 1;
  let Size = 8;
  let Defs = [SCC];
  let mayLoad = 0; let mayStore = 0; let hasSideEffects = 0;
}
