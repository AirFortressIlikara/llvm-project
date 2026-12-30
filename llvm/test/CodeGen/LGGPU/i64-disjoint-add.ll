; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs < %s -o - | FileCheck %s
;
; Disjoint/constant 64-bit bitwise/add ops drop identity halves and fold
; directly to v_{and,or,xor}_imm_b32 instead of v_mov_imm_b32 + v_{and,or}_b32.

; CHECK-LABEL: add_i64_shl4_imm12:
; CHECK-NOT: v_addc_u32
; CHECK-NOT: v_mov_imm_b32
; CHECK: v_or_imm_b32 p0, v{{[0-9]+}}, v{{[0-9]+}}, 0x0000000c
; CHECK-NOT: v_or_b32
define spir_kernel void @add_i64_shl4_imm12(i64 %x, ptr addrspace(1) %out) {
  %a = shl i64 %x, 4
  %b = add i64 %a, 12
  store i64 %b, ptr addrspace(1) %out, align 8
  ret void
}

; CHECK-LABEL: add_i64_masked_imm4:
; CHECK-NOT: v_mov_imm_b32
; CHECK: v_and_imm_b32 p0, v{{[0-9]+}}, v{{[0-9]+}}, 0xfffffff0
; CHECK: v_or_imm_b32 p0, v{{[0-9]+}}, v{{[0-9]+}}, 0x00000004
; CHECK-NOT: v_and_b32
; CHECK-NOT: v_or_b32
define spir_kernel void @add_i64_masked_imm4(i64 %x, ptr addrspace(1) %out) {
  %a = and i64 %x, -16
  %b = add i64 %a, 4
  store i64 %b, ptr addrspace(1) %out, align 8
  ret void
}

; Non-disjoint add must keep the full carry chain.
; CHECK-LABEL: add_i64_general_imm4:
; CHECK: v_add_u32
; CHECK: v_addc_u32
define spir_kernel void @add_i64_general_imm4(i64 %x, ptr addrspace(1) %out) {
  %b = add i64 %x, 4
  store i64 %b, ptr addrspace(1) %out, align 8
  ret void
}
