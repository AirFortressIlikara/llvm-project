; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs < %s -o - | FileCheck %s
;
; Legal v2i32 / v2f32 types lower directly to load_v_flat_b64 /
; store_v_flat_b64 instead of splitting into two 32-bit word accesses.

; CHECK-LABEL: copy_v2f32:
; CHECK: load_v_flat_b64
; CHECK: store_v_flat_b64
define spir_kernel void @copy_v2f32(ptr addrspace(1) %in, ptr addrspace(1) %out) {
  %v = load <2 x float>, ptr addrspace(1) %in, align 8
  store <2 x float> %v, ptr addrspace(1) %out, align 8
  ret void
}

; CHECK-LABEL: add_v2f32:
; CHECK: load_v_flat_b64
; CHECK: v_add_f32
; CHECK: v_add_f32
; CHECK: store_v_flat_b64
define spir_kernel void @add_v2f32(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %out) {
  %va = load <2 x float>, ptr addrspace(1) %a, align 8
  %vb = load <2 x float>, ptr addrspace(1) %b, align 8
  %s = fadd <2 x float> %va, %vb
  store <2 x float> %s, ptr addrspace(1) %out, align 8
  ret void
}

; CHECK-LABEL: copy_v2i32:
; CHECK: load_v_flat_b64
; CHECK: store_v_flat_b64
define spir_kernel void @copy_v2i32(ptr addrspace(1) %in, ptr addrspace(1) %out) {
  %v = load <2 x i32>, ptr addrspace(1) %in, align 8
  store <2 x i32> %v, ptr addrspace(1) %out, align 8
  ret void
}

; CHECK-LABEL: pair_scalar_f32_loads:
; CHECK: load_v_flat_b64
; CHECK-NOT: load_v_flat_b32
define spir_kernel void @pair_scalar_f32_loads(ptr addrspace(1) %in, ptr addrspace(1) %out) {
  %a = load float, ptr addrspace(1) %in, align 8
  %p1 = getelementptr inbounds float, ptr addrspace(1) %in, i64 1
  %b = load float, ptr addrspace(1) %p1, align 4
  %s = fadd float %a, %b
  store float %s, ptr addrspace(1) %out, align 4
  ret void
}

; CHECK-LABEL: pair_scalar_f32_stores:
; CHECK: store_v_flat_b64
; CHECK-NOT: store_v_flat_b32
define spir_kernel void @pair_scalar_f32_stores(ptr addrspace(1) %out, float %a, float %b) {
  store float %a, ptr addrspace(1) %out, align 8
  %p1 = getelementptr inbounds float, ptr addrspace(1) %out, i64 1
  store float %b, ptr addrspace(1) %p1, align 4
  ret void
}

; CHECK-LABEL: pair_scalar_i32_stores:
; CHECK: store_v_flat_b64
; CHECK-NOT: store_v_flat_b32
define spir_kernel void @pair_scalar_i32_stores(ptr addrspace(1) %out, i32 %a, i32 %b) {
  store i32 %a, ptr addrspace(1) %out, align 8
  %p1 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 1
  store i32 %b, ptr addrspace(1) %p1, align 4
  ret void
}
