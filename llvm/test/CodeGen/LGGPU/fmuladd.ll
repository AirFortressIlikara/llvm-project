; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs < %s | FileCheck %s
; llvm.fmuladd permits contraction. Plain operations without contract flags
; keep two rounding steps; changing the cost preference cannot waive them.

declare float @llvm.fmuladd.f32(float, float, float)

; CHECK-LABEL: contracted:
; CHECK: v_mac_f32
; CHECK-NOT: v_mul_f32
define void @contracted(float %a, float %b, float %c, ptr addrspace(1) %out) {
  %result = call float @llvm.fmuladd.f32(float %a, float %b, float %c)
  store float %result, ptr addrspace(1) %out
  ret void
}

; CHECK-LABEL: separate:
; CHECK: v_mul_f32
; CHECK: v_add_f32
; CHECK-NOT: v_mac_f32
define void @separate(float %a, float %b, float %c, ptr addrspace(1) %out) {
  %product = fmul float %a, %b
  %result = fadd float %product, %c
  store float %result, ptr addrspace(1) %out
  ret void
}
