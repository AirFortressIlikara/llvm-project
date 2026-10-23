; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs < %s | FileCheck %s
; Logical-PC lowering produces pointer selects and compound lane booleans.
; These are instruction-selection checks, not hardware correctness evidence.

; CHECK-LABEL: pointer_choice:
; CHECK: v_select_b32
; CHECK: v_select_b32
define void @pointer_choice(i32 %condition, ptr addrspace(1) %a, ptr addrspace(1) %b) {
  %test = icmp ne i32 %condition, 0
  %address = select i1 %test, ptr addrspace(1) %a, ptr addrspace(1) %b
  store i32 17, ptr addrspace(1) %address
  ret void
}

; CHECK-LABEL: boolean_choice:
; CHECK: s_and_b32
; CHECK: v_select_b32
define void @boolean_choice(i32 %a, i32 %b, ptr addrspace(1) %out) {
  %stable = freeze i32 %a
  %x = icmp slt i32 %stable, 7
  %y = icmp ne i32 %b, 0
  %both = and i1 %x, %y
  %numeric = zext i1 %both to i32
  store i32 %numeric, ptr addrspace(1) %out
  ret void
}

; CHECK-LABEL: sign_extend:
; CHECK: v_sra_b32
define void @sign_extend(i32 %value, ptr addrspace(1) %out) {
  %wide = sext i32 %value to i64
  store i64 %wide, ptr addrspace(1) %out
  ret void
}

; CHECK-LABEL: wide_compare:
; CHECK: v_cmp_lt_u64
; CHECK: v_select_b32
define void @wide_compare(i64 %a, i64 %b, i32 %enabled, ptr addrspace(1) %out) {
  %stable = freeze i64 %b
  %less = icmp ult i64 %a, %stable
  %active = icmp ne i32 %enabled, 0
  %condition = and i1 %less, %active
  %result = select i1 %condition, i64 %a, i64 %stable
  store i64 %result, ptr addrspace(1) %out
  ret void
}
