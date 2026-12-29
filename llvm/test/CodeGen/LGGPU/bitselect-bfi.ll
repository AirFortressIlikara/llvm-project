; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs < %s -o - | FileCheck %s
;
; Fold variable-mask bitselect into a single v_bfi_b32:
;   (a & m) | (b & ~m) -> v_bfi_b32 p0, vd, m, a, b
;   b ^ ((a ^ b) & m)  -> v_bfi_b32 p0, vd, m, a, b

; CHECK-LABEL: bitselect_or_and_not:
; CHECK: v_bfi_b32
; CHECK-NOT: v_xor_imm_b32
; CHECK-NOT: v_and_b32
; CHECK-NOT: v_or_b32
define spir_kernel void @bitselect_or_and_not(i32 %m, i32 %a, i32 %b, ptr addrspace(1) %out) {
  %nm = xor i32 %m, -1
  %ta = and i32 %a, %m
  %tb = and i32 %b, %nm
  %r = or i32 %ta, %tb
  store i32 %r, ptr addrspace(1) %out, align 4
  ret void
}

; CHECK-LABEL: bitselect_xor_and_xor:
; CHECK: v_bfi_b32
; CHECK-NOT: v_xor_b32
; CHECK-NOT: v_and_b32
define spir_kernel void @bitselect_xor_and_xor(i32 %m, i32 %a, i32 %b, ptr addrspace(1) %out) {
  %x = xor i32 %a, %b
  %t = and i32 %x, %m
  %r = xor i32 %b, %t
  store i32 %r, ptr addrspace(1) %out, align 4
  ret void
}
