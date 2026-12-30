; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs < %s -o - | FileCheck %s
;
; Exact 32-bit i64 shifts lower to a word move + zero/sign fill instead of
; s_mov_imm_b32 + v_{sll,srl,sra}_b64.

; CHECK-LABEL: shl32_i64:
; CHECK-NOT: v_sll_b64
; CHECK: v_mov_imm_b32 p0, v{{[0-9]+}}, 0x00000000
; CHECK: store_v_flat_b64
define spir_kernel void @shl32_i64(i64 %x, ptr addrspace(1) %out) {
  %a = shl i64 %x, 32
  store i64 %a, ptr addrspace(1) %out, align 8
  ret void
}

; CHECK-LABEL: lshr32_i64:
; CHECK-NOT: v_srl_b64
; CHECK: v_mov_imm_b32 p0, v{{[0-9]+}}, 0x00000000
; CHECK: store_v_flat_b64
define spir_kernel void @lshr32_i64(i64 %x, ptr addrspace(1) %out) {
  %a = lshr i64 %x, 32
  store i64 %a, ptr addrspace(1) %out, align 8
  ret void
}

; CHECK-LABEL: lshr32_trunc_i32:
; CHECK-NOT: v_srl_b64
; CHECK-NOT: s_mov_imm_b32
; CHECK-NOT: v_mov_imm_b32
; CHECK: store_v_flat_b32
define spir_kernel void @lshr32_trunc_i32(i64 %x, ptr addrspace(1) %out) {
  %a = lshr i64 %x, 32
  %t = trunc i64 %a to i32
  store i32 %t, ptr addrspace(1) %out, align 4
  ret void
}

; CHECK-LABEL: ashr32_i64:
; CHECK-NOT: v_sra_b64
; CHECK: v_sra_b32
; CHECK: store_v_flat_b64
define spir_kernel void @ashr32_i64(i64 %x, ptr addrspace(1) %out) {
  %a = ashr i64 %x, 32
  store i64 %a, ptr addrspace(1) %out, align 8
  ret void
}
