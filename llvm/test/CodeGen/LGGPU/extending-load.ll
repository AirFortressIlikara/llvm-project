; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs < %s | FileCheck %s
; The b32 load defines one word even when the DAG load result is i64. Each
; extension must build a complete pair without a scalar-to-pair COPY.
define i64 @zero_extended(ptr addrspace(1) %p) {
; CHECK-LABEL: zero_extended:
; CHECK: load_v_flat_b32
; CHECK: check k vm vs sm
; CHECK: exit
  %x = load i32, ptr addrspace(1) %p, align 4
  %v = zext i32 %x to i64
  ret i64 %v
}
define i64 @sign_extended(ptr addrspace(1) %p) {
; CHECK-LABEL: sign_extended:
; CHECK: load_v_flat_b32
; CHECK: check k vm vs sm
; CHECK: v_sra_b32
; CHECK: exit
  %x = load i32, ptr addrspace(1) %p, align 4
  %v = sext i32 %x to i64
  ret i64 %v
}
