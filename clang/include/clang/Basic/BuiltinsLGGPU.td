//===--- BuiltinsLGGPU.td - LGGPU Builtin function defs ------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the LG200 tensor-unit builtins.  Like every other target's
// builtin table it is reached only through its own TargetInfo, so a builtin
// spelled here is unknown to a compile for any other target.
//
//===----------------------------------------------------------------------===//

include "BuiltinsBase.td"

// LG200 clean-room tensor unit. These are internal spellings used by the
// private OpenCL runtime; each maps directly to an llvm.lggpu.mma_* intrinsic.
def LGGPUMma8816I8I8Zero : Builtin {
  let Spellings = ["__builtin_lggpu_mma_8816_i8_i8_zero"];
  let Attributes = [NoThrow, Const, CustomTypeChecking];
  let Prototype = "void(...)";
}

// A and B are ONE word per lane (v4i8, four bytes) and the destination is TWO words (v2i32), per the
// measured lane fragments in the ISA table's v_mma_8816_i8_i8_i32 row.  The LLVM intrinsic still takes
// and returns four-word quads -- a conservative ABI, not the hardware width -- and Builtins.td has no
// vector types, so this form hands the caller a two-word buffer and one word per operand:
//
//   int c[2];  __builtin_lggpu_mma_8816_i8_i8_zero_to(c, a_word, b_word);
def LGGPUMma8816I8I8ZeroTo : Builtin {
  let Spellings = ["__builtin_lggpu_mma_8816_i8_i8_zero_to"];
  let Attributes = [NoThrow, Const, CustomTypeChecking];
  let Prototype = "void(int*, int, int)";
}

def LGGPUMma8816I8U8Zero : Builtin {
  let Spellings = ["__builtin_lggpu_mma_8816_i8_u8_zero"];
  let Attributes = [NoThrow, Const, CustomTypeChecking];
  let Prototype = "void(...)";
}

def LGGPUMma8816U8I8Zero : Builtin {
  let Spellings = ["__builtin_lggpu_mma_8816_u8_i8_zero"];
  let Attributes = [NoThrow, Const, CustomTypeChecking];
  let Prototype = "void(...)";
}

def LGGPUMma8816U8U8Zero : Builtin {
  let Spellings = ["__builtin_lggpu_mma_8816_u8_u8_zero"];
  let Attributes = [NoThrow, Const, CustomTypeChecking];
  let Prototype = "void(...)";
}

def LGGPUMma323216I8I8Acc : Builtin {
  let Spellings = ["__builtin_lggpu_mma_323216_i8_i8_acc"];
  let Attributes = [NoThrow, Const, CustomTypeChecking];
  let Prototype = "void(...)";
}

def LGGPUMma323216I8U8Acc : Builtin {
  let Spellings = ["__builtin_lggpu_mma_323216_i8_u8_acc"];
  let Attributes = [NoThrow, Const, CustomTypeChecking];
  let Prototype = "void(...)";
}

def LGGPUMma323216U8I8Acc : Builtin {
  let Spellings = ["__builtin_lggpu_mma_323216_u8_i8_acc"];
  let Attributes = [NoThrow, Const, CustomTypeChecking];
  let Prototype = "void(...)";
}

def LGGPUMma323216U8U8Acc : Builtin {
  let Spellings = ["__builtin_lggpu_mma_323216_u8_u8_acc"];
  let Attributes = [NoThrow, Const, CustomTypeChecking];
  let Prototype = "int(...)";
}

// The window form takes only A and B: it accumulates into the fixed 32-word window at V64..V95, which is what a GEMM needs
// because the accumulator is not a value the caller can materialise.  Its mixed-word A/B mapping was measured on 2026-11-13
// (A word j, B word k lands in window words 8j+2k and 8j+2k+1), which is why the admission check accepts arbitrary constants
// for this form while the C-carrying form still requires C = A.
def LGGPUMma323216U8U8AccWin : Builtin {
  let Spellings = ["__builtin_lggpu_mma_323216_u8_u8_acc_win"];
  let Attributes = [NoThrow, Const, CustomTypeChecking];
  let Prototype = "int(...)";
}

// The window has to be given a defined value before a window-form MMA runs: the form declares uses of V64..V95, and
// -verify-machineinstrs rejects the call when nothing defines them (D25).  This fills the whole window with one word using
// ordinary register writes -- it is not a tensor operation.
def LGGPUMma323216AccFill : Builtin {
  let Spellings = ["__builtin_lggpu_mma_323216_acc_fill"];
  let Attributes = [NoThrow, CustomTypeChecking];
  let Prototype = "void(...)";
}

// The MMA is a wave-wide operation; the exec mask says which lanes participate.
def LGGPUSetExecMask : Builtin {
  let Spellings = ["__builtin_lggpu_set_exec_mask"];
  let Attributes = [NoThrow, CustomTypeChecking];
  let Prototype = "void(...)";
}

// Read one word of the accumulator window at a constant index; the window form returns only word zero, so the other 31 need
// this.  The index must be a constant so the register is fixed at selection time.
def LGGPUMma323216AccWinWord : Builtin {
  let Spellings = ["__builtin_lggpu_mma_323216_acc_win_word"];
  let Attributes = [NoThrow, Const, CustomTypeChecking];
  let Prototype = "int(...)";
}

// The second, third and fourth accumulator windows.  The ISA takes the accumulator base from GA11, so these are the same
// instruction with the base at V96, V128 and V160 (mmaWindowBase in LGGPUISelDAGToDAG.cpp); the intrinsics have existed all
// along, only the source-level spelling was missing.  The generated int8 GEMM kernels use four windows to keep four tiles in
// flight, which is what hides the operand supply that limits them.
def LGGPUMma323216U8U8AccWin2 : Builtin {
  let Spellings = ["__builtin_lggpu_mma_323216_u8_u8_acc_win2"];
  let Attributes = [NoThrow, Const, CustomTypeChecking];
  let Prototype = "int(...)";
}
def LGGPUMma323216U8U8AccWin3 : Builtin {
  let Spellings = ["__builtin_lggpu_mma_323216_u8_u8_acc_win3"];
  let Attributes = [NoThrow, Const, CustomTypeChecking];
  let Prototype = "int(...)";
}
def LGGPUMma323216U8U8AccWin4 : Builtin {
  let Spellings = ["__builtin_lggpu_mma_323216_u8_u8_acc_win4"];
  let Attributes = [NoThrow, Const, CustomTypeChecking];
  let Prototype = "int(...)";
}
// The signed forms of the four windows.  They are a separate instruction, not a reinterpretation:
// the int8 GEMM's operands are two's-complement bytes, and building it with the unsigned form gives
// the right answer only while no product is negative.  Measured 2026-11-13: with the unsigned
// opcode the 64x64 model (a non-negative pattern) is exact and the 1024x1792x1024 model is wrong on
// every one of 1048576 outputs; with these builtins both are exact (journal/lg200/d28-signed-mma-20261113.md).
def LGGPUMma323216I8I8AccWin : Builtin {
  let Spellings = ["__builtin_lggpu_mma_323216_i8_i8_acc_win"];
  let Attributes = [NoThrow, Const, CustomTypeChecking];
  let Prototype = "int(...)";
}
def LGGPUMma323216I8I8AccWin2 : Builtin {
  let Spellings = ["__builtin_lggpu_mma_323216_i8_i8_acc_win2"];
  let Attributes = [NoThrow, Const, CustomTypeChecking];
  let Prototype = "int(...)";
}
def LGGPUMma323216I8I8AccWin3 : Builtin {
  let Spellings = ["__builtin_lggpu_mma_323216_i8_i8_acc_win3"];
  let Attributes = [NoThrow, Const, CustomTypeChecking];
  let Prototype = "int(...)";
}
def LGGPUMma323216I8I8AccWin4 : Builtin {
  let Spellings = ["__builtin_lggpu_mma_323216_i8_i8_acc_win4"];
  let Attributes = [NoThrow, Const, CustomTypeChecking];
  let Prototype = "int(...)";
}
def LGGPUMma323216AccWin2Fill : Builtin {
  let Spellings = ["__builtin_lggpu_mma_323216_acc_win2_fill"];
  let Attributes = [NoThrow, CustomTypeChecking];
  let Prototype = "void(...)";
}
def LGGPUMma323216AccWin3Fill : Builtin {
  let Spellings = ["__builtin_lggpu_mma_323216_acc_win3_fill"];
  let Attributes = [NoThrow, CustomTypeChecking];
  let Prototype = "void(...)";
}
def LGGPUMma323216AccWin4Fill : Builtin {
  let Spellings = ["__builtin_lggpu_mma_323216_acc_win4_fill"];
  let Attributes = [NoThrow, CustomTypeChecking];
  let Prototype = "void(...)";
}
def LGGPUMma323216AccWin2Word : Builtin {
  let Spellings = ["__builtin_lggpu_mma_323216_acc_win2_word"];
  let Attributes = [NoThrow, Const, CustomTypeChecking];
  let Prototype = "int(...)";
}
def LGGPUMma323216AccWin3Word : Builtin {
  let Spellings = ["__builtin_lggpu_mma_323216_acc_win3_word"];
  let Attributes = [NoThrow, Const, CustomTypeChecking];
  let Prototype = "int(...)";
}
def LGGPUMma323216AccWin4Word : Builtin {
  let Spellings = ["__builtin_lggpu_mma_323216_acc_win4_word"];
  let Attributes = [NoThrow, Const, CustomTypeChecking];
  let Prototype = "int(...)";
}
// Shared-memory 4-plane matrix read (load_sm_matrix_x4).  Verified on LG200
// KCD direct: 1.96x faster than load_sm_b64x2 (99.1 vs 50.6 GB/s).  `imm8` must
// be a compile-time constant (0x00/0x80 unswizzled; 0x01/0x02/0x04 cyclic 16 B
// chunk shift with period P = 2 * imm8).  Writes four 32-bit words into `out`.
def LGGPULoadSmMatrixX4 : Builtin {
  let Spellings = ["__builtin_lggpu_load_sm_matrix_x4"];
  let Attributes = [NoThrow, CustomTypeChecking];
  let Prototype = "void(int*, unsigned int, unsigned int)";
}