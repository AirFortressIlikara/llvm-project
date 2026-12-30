; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs < %s -o - | FileCheck %s
;
; Unaligned (align 4 or align 8) v3/v4 i32/float loads and stores are split
; into b32/b64 flat rows instead of failing compilation or emitting a
; misaligned b128 row.

declare <4 x i32> @llvm.lggpu.load.sm.matrix.x4(i32, i32 immarg)

; CHECK-LABEL: store_v4i32_align4:
; CHECK-NOT: store_v_flat_b128
; CHECK: store_v_flat_b32
; CHECK: store_v_flat_b32
; CHECK: store_v_flat_b32
; CHECK: store_v_flat_b32
define spir_kernel void @store_v4i32_align4(ptr addrspace(1) %out, i32 %addr) {
  %m = call <4 x i32> @llvm.lggpu.load.sm.matrix.x4(i32 %addr, i32 4)
  store <4 x i32> %m, ptr addrspace(1) %out, align 4
  ret void
}

; CHECK-LABEL: store_v4i32_align8:
; CHECK-NOT: store_v_flat_b128
; CHECK: store_v_flat_b64
; CHECK: store_v_flat_b64
define spir_kernel void @store_v4i32_align8(ptr addrspace(1) %out, i32 %addr) {
  %m = call <4 x i32> @llvm.lggpu.load.sm.matrix.x4(i32 %addr, i32 0)
  store <4 x i32> %m, ptr addrspace(1) %out, align 8
  ret void
}

; CHECK-LABEL: load_v4f32_align4:
; CHECK-NOT: load_v_flat_b128
; CHECK: load_v_flat_b32
; CHECK: load_v_flat_b32
; CHECK: load_v_flat_b32
; CHECK: load_v_flat_b32
define spir_kernel void @load_v4f32_align4(ptr addrspace(1) %in, ptr addrspace(1) %out) {
  %v = load <4 x float>, ptr addrspace(1) %in, align 4
  %s0 = extractelement <4 x float> %v, i32 0
  %s1 = extractelement <4 x float> %v, i32 1
  %s2 = extractelement <4 x float> %v, i32 2
  %s3 = extractelement <4 x float> %v, i32 3
  %a = fadd float %s0, %s1
  %b = fadd float %s2, %s3
  %c = fadd float %a, %b
  store float %c, ptr addrspace(1) %out, align 4
  ret void
}

; CHECK-LABEL: load_v4f32_align8:
; CHECK-NOT: load_v_flat_b128
; CHECK: load_v_flat_b64
; CHECK: load_v_flat_b64
define spir_kernel void @load_v4f32_align8(ptr addrspace(1) %in, ptr addrspace(1) %out) {
  %v = load <4 x float>, ptr addrspace(1) %in, align 8
  %s0 = extractelement <4 x float> %v, i32 0
  %s1 = extractelement <4 x float> %v, i32 1
  %s2 = extractelement <4 x float> %v, i32 2
  %s3 = extractelement <4 x float> %v, i32 3
  %a = fadd float %s0, %s1
  %b = fadd float %s2, %s3
  %c = fadd float %a, %b
  store float %c, ptr addrspace(1) %out, align 4
  ret void
}
