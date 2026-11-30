//===-- LGGPUCallingConv.td - Calling Conventions for LGGPU ----*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Phase 2: minimal calling convention for GPU kernels.
// Arguments passed in VGPR registers; returns in VGPR.
//
//===----------------------------------------------------------------------===//

def CC_LGGPU : CallingConv<[
  // 64-bit arguments take a whole register pair.  The CC can only name the
  // even base here (RegisterTuples names are not referenceable from a calling
  // convention), so LowerFormalArguments maps it to the pair.
  // Reserve the odd half too, so a following scalar cannot overlap the pair.
  // f64 shares the i64 pair assignment: both are 64-bit values in an even-based
  // VGPR pair, and the selection-side pair class is the same.
  CCIfType<[i64, f64], CCAssignToRegWithShadow<[V0, V2, V4, V6], [V1, V3, V5, V7]>>,
  // i32/f32/f16 arguments go into VGPR registers; a half value occupies the
  // low 16 bits of its 32-bit register, which is where every half row reads it.
  CCIfType<[i32, f32, f16, i16], CCAssignToReg<[V0, V1, V2, V3, V4, V5, V6, V7]>>,
  // Fallback: spill to stack (shouldn't happen in phase 2 scope).
  CCAssignToStack<8, 8>
]>;

def RetCC_LGGPU : CallingConv<[
  // Reserve both halves just as for arguments. This also prevents a later
  // i32 return component from overwriting an i64/f64 component's high word.
  // Two complete pairs (or four words) support explicit old/new readback.
  CCIfType<[i64, f64], CCAssignToRegWithShadow<[V0, V2], [V1, V3]>>,
  CCIfType<[i32, f32, f16, i16], CCAssignToReg<[V0, V1, V2, V3]>>
]>;
