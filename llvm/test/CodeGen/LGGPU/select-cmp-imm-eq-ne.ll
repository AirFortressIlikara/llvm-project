; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs < %s -o - | FileCheck %s
;
; select with icmp eq/ne against an i32 literal uses v_cmp_imm_{eq,lg}_i32
; directly instead of materialising the constant with v_mov_imm_b32.

; CHECK-LABEL: sel_eq_zero:
; CHECK-NOT: v_mov_imm_b32
; CHECK: v_cmp_imm_eq_i32 p0, s{{[0-9]+}}, v{{[0-9]+}}, 0x00000000
; CHECK: v_select_b32
define spir_kernel void @sel_eq_zero(i32 %a, i32 %b, i32 %c, ptr addrspace(1) %out) {
  %cmp = icmp eq i32 %c, 0
  %r = select i1 %cmp, i32 %a, i32 %b
  store i32 %r, ptr addrspace(1) %out, align 4
  ret void
}

; CHECK-LABEL: sel_ne_const:
; CHECK-NOT: v_mov_imm_b32
; CHECK: v_cmp_imm_lg_i32 p0, s{{[0-9]+}}, v{{[0-9]+}}, 0x00000007
; CHECK: v_select_b32
define spir_kernel void @sel_ne_const(i32 %a, i32 %b, i32 %c, ptr addrspace(1) %out) {
  %cmp = icmp ne i32 %c, 7
  %r = select i1 %cmp, i32 %a, i32 %b
  store i32 %r, ptr addrspace(1) %out, align 4
  ret void
}

; CHECK-LABEL: sel_f32_lt_zero:
; CHECK-NOT: v_mov_imm_b32
; CHECK: v_cmp_imm_lt_f32 p0, s{{[0-9]+}}, v{{[0-9]+}}, 0x00000000
; CHECK: v_select_b32
define spir_kernel void @sel_f32_lt_zero(float %x, float %a, float %b, ptr addrspace(1) %out) {
  %cmp = fcmp olt float %x, 0.0
  %r = select i1 %cmp, float %a, float %b
  store float %r, ptr addrspace(1) %out, align 4
  ret void
}

; CHECK-LABEL: sel_f32_gt_one:
; CHECK-NOT: v_mov_imm_b32
; CHECK: v_cmp_imm_gt_f32 p0, s{{[0-9]+}}, v{{[0-9]+}}, 0x3f800000
; CHECK: v_select_b32
define spir_kernel void @sel_f32_gt_one(float %x, float %a, float %b, ptr addrspace(1) %out) {
  %cmp = fcmp ogt float %x, 1.0
  %r = select i1 %cmp, float %a, float %b
  store float %r, ptr addrspace(1) %out, align 4
  ret void
}

; CHECK-LABEL: sel_f32_eq_zero:
; CHECK-NOT: v_mov_imm_b32
; CHECK: v_cmp_imm_eq_f32 p0, s{{[0-9]+}}, v{{[0-9]+}}, 0x00000000
; CHECK: v_select_b32
define spir_kernel void @sel_f32_eq_zero(float %x, float %a, float %b, ptr addrspace(1) %out) {
  %cmp = fcmp oeq float %x, 0.0
  %r = select i1 %cmp, float %a, float %b
  store float %r, ptr addrspace(1) %out, align 4
  ret void
}
