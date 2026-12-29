; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs < %s -o - | FileCheck %s
;
; When a 64-bit left shift has a constant count < 32 and only its low 32-bit
; half (sub0) is read, narrow v_sll_b64 to v_sll_b32 to free the pair register.

; CHECK-LABEL: narrow_sll_b64_low:
; CHECK: v_sll_b32
; CHECK-NOT: v_sll_b64
define spir_kernel void @narrow_sll_b64_low(i32 %x, ptr addrspace(1) %out) {
  %zx = zext i32 %x to i64
  %sh = shl i64 %zx, 4
  %lo = trunc i64 %sh to i32
  store i32 %lo, ptr addrspace(1) %out, align 4
  ret void
}

; CHECK-LABEL: narrow_sll_b64_chain:
; CHECK: s_mov_imm_b32 (scc) {{s[0-9]+}}, 0x00000009
; CHECK: v_sll_b32
; CHECK-NOT: v_sll_b64
define spir_kernel void @narrow_sll_b64_chain(i32 %x, ptr addrspace(1) %out) {
  %s1 = shl i32 %x, 5
  %zx = zext i32 %s1 to i64
  %sh = shl i64 %zx, 4
  %lo = trunc i64 %sh to i32
  store i32 %lo, ptr addrspace(1) %out, align 4
  ret void
}
