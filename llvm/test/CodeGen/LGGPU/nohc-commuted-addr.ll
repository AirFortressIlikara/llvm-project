; RUN: llc -mtriple=lggpu -mcpu=lg200 -lggpu-assume-no-high-carry -verify-machineinstrs < %s -o - | FileCheck %s
;
; Under -lggpu-assume-no-high-carry, a commuted `const_offset + base_ptr` i64
; add must emit v_add_imm_u32 on the pointer low word and keep the pointer high
; word (not the constant's zero high word).

; CHECK-LABEL: nohc_commuted_const_add:
; CHECK: v_add_imm_u32 p0, v{{[0-9]+}}, v0, 0x00000040
; CHECK-NOT: v_addc_u32
; CHECK: store_v_flat_b32 p0, {{.*}}, v{{[0-9]+}}-v{{[0-9]+}}
define spir_kernel void @nohc_commuted_const_add(ptr addrspace(1) %p, i32 %val) {
  %pi = ptrtoint ptr addrspace(1) %p to i64
  %sum = add i64 64, %pi
  %q = inttoptr i64 %sum to ptr addrspace(1)
  store i32 %val, ptr addrspace(1) %q, align 4
  ret void
}
