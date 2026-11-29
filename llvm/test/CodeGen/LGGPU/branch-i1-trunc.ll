; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs < %s | FileCheck %s
; `if (i & 1)` is canonicalised to `br i1 (trunc i32 %i to i1)`.  BR_CC is legal
; for i1, so DAGCombine keeps that branch as a compare against 0 (or against
; -1, i1 true), and the i1 compare has no instruction row of its own.  Before
; this shape was selected the compiler aborted with
; `Cannot select: br_cc ..., Constant:i1<0>` (D32).
define i32 @branch_on_low_bit_i32(i32 %i) {
; CHECK-LABEL: branch_on_low_bit_i32:
; CHECK: v_and_imm_b32
; CHECK: v_cmp_imm_lg_u32
; CHECK: s_and_b32
; CHECK: czb
  %t = trunc i32 %i to i1
  br i1 %t, label %odd, label %even
odd:
  ret i32 7
even:
  %m = mul i32 %i, 2
  ret i32 %m
}

define i32 @branch_on_low_bit_i64(i64 %i) {
; CHECK-LABEL: branch_on_low_bit_i64:
; CHECK: v_and_imm_b32
; CHECK: v_cmp_imm_lg_u32
; CHECK: s_and_b32
; CHECK: czb
  %t = trunc i64 %i to i1
  br i1 %t, label %odd, label %even
odd:
  ret i32 7
even:
  %m = trunc i64 %i to i32
  ret i32 %m
}
