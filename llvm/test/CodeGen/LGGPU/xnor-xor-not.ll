; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs < %s -o - | FileCheck %s
;
; (~a) ^ b and a ^ (~b) are identical to ~(a ^ b) -> v_xnor_b32 / s_xnor_b32.

; CHECK-LABEL: xor_not_lhs:
; CHECK: v_xnor_b32
; CHECK-NOT: v_not_b32
; CHECK-NOT: v_xor_b32
define spir_kernel void @xor_not_lhs(i32 %a, i32 %b, ptr addrspace(1) %out) {
  %na = xor i32 %a, -1
  %r = xor i32 %na, %b
  store i32 %r, ptr addrspace(1) %out, align 4
  ret void
}

; CHECK-LABEL: xor_not_rhs:
; CHECK: v_xnor_b32
; CHECK-NOT: v_not_b32
; CHECK-NOT: v_xor_b32
define spir_kernel void @xor_not_rhs(i32 %a, i32 %b, ptr addrspace(1) %out) {
  %nb = xor i32 %b, -1
  %r = xor i32 %a, %nb
  store i32 %r, ptr addrspace(1) %out, align 4
  ret void
}
