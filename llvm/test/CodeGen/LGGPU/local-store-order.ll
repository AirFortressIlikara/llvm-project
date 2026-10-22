; RUN: llc -mtriple=lggpu < %s | FileCheck %s
; Software local memory is flat-backed. A local store must complete before a
; later possibly-aliasing local load. CHECK is not a work-group barrier.
define i32 @local_order(ptr addrspace(3) %a, ptr addrspace(3) %b, i32 %x) {
; CHECK-LABEL: local_order:
; CHECK: store_v_flat_b32
; CHECK-NEXT: check k vm vs sm
; CHECK: store_v_flat_b32
; CHECK-NEXT: check k vm vs sm
; CHECK: load_v_flat_b32
  store i32 %x, ptr addrspace(3) %a, align 4
  store i32 9, ptr addrspace(3) %b, align 4
  %v = load i32, ptr addrspace(3) %a, align 4
  ret i32 %v
}
