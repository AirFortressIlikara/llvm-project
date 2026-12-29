; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs < %s -o - | FileCheck %s
;
; Logical right shift followed by SIGN_EXTEND_INREG is bit-for-bit identical to
; signed BFE whenever offset + width <= 32, and must NOT fold when offset + width
; exceeds 32 (SRL fills high bits with 0 while SRA replicates the sign bit).

; CHECK-LABEL: srl8_sext_i8:
; CHECK: v_bfe_i32
; CHECK-NOT: v_sext_i32_i8
define spir_kernel void @srl8_sext_i8(i32 %x, ptr addrspace(1) %out) {
  %s = lshr i32 %x, 8
  %t = trunc i32 %s to i8
  %e = sext i8 %t to i32
  store i32 %e, ptr addrspace(1) %out, align 4
  ret void
}

; CHECK-LABEL: srl24_sext_i8:
; CHECK: v_sra_b32
; CHECK-NOT: v_sext_i32_i8
define spir_kernel void @srl24_sext_i8(i32 %x, ptr addrspace(1) %out) {
  %s = lshr i32 %x, 24
  %t = trunc i32 %s to i8
  %e = sext i8 %t to i32
  store i32 %e, ptr addrspace(1) %out, align 4
  ret void
}

; CHECK-LABEL: srl25_sext_i8_no_fold:
; CHECK-NOT: v_bfe_i32
; CHECK: v_srl_b32
define spir_kernel void @srl25_sext_i8_no_fold(i32 %x, ptr addrspace(1) %out) {
  %s = lshr i32 %x, 25
  %t = trunc i32 %s to i8
  %e = sext i8 %t to i32
  store i32 %e, ptr addrspace(1) %out, align 4
  ret void
}

; CHECK-LABEL: shl20_lshr26_bfe_u32:
; CHECK: {{v|s}}_bfe_u32
; CHECK-NOT: {{v|s}}_sll_b32
; CHECK-NOT: {{v|s}}_srl_b32
define spir_kernel void @shl20_lshr26_bfe_u32(i32 %x, ptr addrspace(1) %out) {
  %a = shl i32 %x, 20
  %b = lshr i32 %a, 26
  store i32 %b, ptr addrspace(1) %out, align 4
  ret void
}

; CHECK-LABEL: shl20_ashr26_bfe_i32:
; CHECK: {{v|s}}_bfe_i32
; CHECK-NOT: {{v|s}}_sll_b32
; CHECK-NOT: {{v|s}}_sra_b32
define spir_kernel void @shl20_ashr26_bfe_i32(i32 %x, ptr addrspace(1) %out) {
  %a = shl i32 %x, 20
  %b = ashr i32 %a, 26
  store i32 %b, ptr addrspace(1) %out, align 4
  ret void
}

; CHECK-LABEL: and_shifted_mask_lshr_bfe_u32:
; CHECK: {{v|s}}_bfe_u32
; CHECK-NOT: {{v|s}}_and_imm_b32
; CHECK-NOT: {{v|s}}_srl_b32
define spir_kernel void @and_shifted_mask_lshr_bfe_u32(i32 %x, ptr addrspace(1) %out) {
  %a = and i32 %x, 4032 ; 0x0fc0 = 0x3f << 6
  %b = lshr i32 %a, 6
  store i32 %b, ptr addrspace(1) %out, align 4
  ret void
}

; CHECK-LABEL: sext_i6_bfe_i32:
; CHECK: {{v|s}}_bfe_i32
; CHECK-NOT: {{v|s}}_sll_b32
; CHECK-NOT: {{v|s}}_sra_b32
define spir_kernel void @sext_i6_bfe_i32(i32 %x, ptr addrspace(1) %out) {
  %t = trunc i32 %x to i6
  %e = sext i6 %t to i32
  store i32 %e, ptr addrspace(1) %out, align 4
  ret void
}
