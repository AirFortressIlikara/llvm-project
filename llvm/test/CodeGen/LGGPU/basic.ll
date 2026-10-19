; RUN: llc -mtriple=lggpu -verify-machineinstrs < %s | FileCheck %s
; REQUIRES: lggpu-registered-target
;
; Native LLVM smoke test. These functions intentionally avoid memory and
; floating modes so argument, instruction and return lowering are easy to read.

; CHECK-LABEL: native_add:
; CHECK: v_add_i32 p0, v0, v0, v1, zero
; CHECK: check k vm vs sm
; CHECK-NEXT: exit
define i32 @native_add(i32 %a, i32 %b) {
  %sum = add i32 %a, %b
  ret i32 %sum
}

; CHECK-LABEL: return_second:
; CHECK: v_mov_b32 p0, v0, v1
; CHECK: exit
define i32 @return_second(i32 %a, i32 %b) {
  ret i32 %b
}

; CHECK-LABEL: return_second_pair:
; CHECK: v_mov_b32 p0, v0, v2
; CHECK-NEXT: v_mov_b32 p0, v1, v3
; CHECK: exit
define i64 @return_second_pair(i64 %a, i64 %b) {
  ret i64 %b
}
