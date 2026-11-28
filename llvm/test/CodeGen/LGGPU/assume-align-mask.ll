; RUN: llc -mtriple=lggpu -verify-machineinstrs < %s -o - | FileCheck %s
;
; The llvm.assume alignment gate read its mask comparison backwards.
;
; collectAssumedAligned accepts an assumption of the shape
;   and (ptrtoint p), Mask  == 0
; and the pass then treats the pointer as 16-byte aligned.  A mask M promises
; 16-byte alignment only when M covers every one of the low four bits, i.e. when
; (M & 15) == 15.  The code tested `Mask > 15` and skipped, which is the opposite
; of the contract in both directions:
;   mask  7 -> (7 & 15) == 7, covers only the low three bits: an 8-byte promise.
;             The pass accepted it and emitted load_v_flat_b128 anyway.
;   mask 31 -> covers the low four bits and more: a 32-byte promise, strictly
;             stronger than what the wide row needs.  The pass rejected it and
;             kept four scalar loads.
; Everything downstream needs is visible in the selection: b128 for the valid
; promise, four b32 for the invalid one.
declare void @llvm.assume(i1)

define i32 @mask8_then_four_loads(ptr %p) {
  %pi = ptrtoint ptr %p to i64
  %a = and i64 %pi, 7
  %c = icmp eq i64 %a, 0
  call void @llvm.assume(i1 %c)
  %p1 = getelementptr i8, ptr %p, i32 4
  %p2 = getelementptr i8, ptr %p, i32 8
  %p3 = getelementptr i8, ptr %p, i32 12
  %v0 = load i32, ptr %p, align 4
  %v1 = load i32, ptr %p1, align 4
  %v2 = load i32, ptr %p2, align 4
  %v3 = load i32, ptr %p3, align 4
  %s0 = add i32 %v0, %v1
  %s1 = add i32 %s0, %v2
  %s2 = add i32 %s1, %v3
  ret i32 %s2
}
; CHECK-LABEL: mask8_then_four_loads:
; An 8-byte promise must not license a 16-byte row.
; CHECK-NOT: load_v_flat_b128
; CHECK-COUNT-4: load_v_flat_b32
; CHECK: exit

define i32 @mask32_then_four_loads(ptr %p) {
  %pi = ptrtoint ptr %p to i64
  %a = and i64 %pi, 31
  %c = icmp eq i64 %a, 0
  call void @llvm.assume(i1 %c)
  %p1 = getelementptr i8, ptr %p, i32 4
  %p2 = getelementptr i8, ptr %p, i32 8
  %p3 = getelementptr i8, ptr %p, i32 12
  %v0 = load i32, ptr %p, align 4
  %v1 = load i32, ptr %p1, align 4
  %v2 = load i32, ptr %p2, align 4
  %v3 = load i32, ptr %p3, align 4
  %s0 = add i32 %v0, %v1
  %s1 = add i32 %s0, %v2
  %s2 = add i32 %s1, %v3
  ret i32 %s2
}
; CHECK-LABEL: mask32_then_four_loads:
; A 32-byte promise implies the 16 the wide row needs.
; CHECK: load_v_flat_b128
; CHECK: exit

define i32 @mask15_then_four_loads(ptr %p) {
  %pi = ptrtoint ptr %p to i64
  %a = and i64 %pi, 15
  %c = icmp eq i64 %a, 0
  call void @llvm.assume(i1 %c)
  %p1 = getelementptr i8, ptr %p, i32 4
  %p2 = getelementptr i8, ptr %p, i32 8
  %p3 = getelementptr i8, ptr %p, i32 12
  %v0 = load i32, ptr %p, align 4
  %v1 = load i32, ptr %p1, align 4
  %v2 = load i32, ptr %p2, align 4
  %v3 = load i32, ptr %p3, align 4
  %s0 = add i32 %v0, %v1
  %s1 = add i32 %s0, %v2
  %s2 = add i32 %s1, %v3
  ret i32 %s2
}
; CHECK-LABEL: mask15_then_four_loads:
; Exactly 16 bytes is the OpenCL-lowering shape; it must keep working.
; CHECK: load_v_flat_b128
; CHECK: exit
