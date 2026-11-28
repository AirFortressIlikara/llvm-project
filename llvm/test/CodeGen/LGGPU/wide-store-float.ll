; RUN: llc -mtriple=lggpu -verify-machineinstrs < %s -o - | FileCheck %s
;
; Wide-load store merging must not build an i32 vector out of float operands.
;
; The pass merges four adjacent scalar stores into one 16-byte store.  The load
; side of that pass builds <4 x i32> and is only reached from i32 loads, but the
; store side was written for i32 as well and had no type test: a run of four
; `store float` at a 16-byte-aligned base built
;   insertelement <4 x i32> poison, float %a, i32 0
; which trips the IR verifier's operand assertion inside the pass itself
; (InsertElementInst::isValidOperands).  -lggpu-disable-wide-load avoided it,
; which is why this survived: the default pipeline was the crashing one.
;
; The fix widens the value type with the stores: the merge uses the stored
; element type, and a run of mixed element types is left alone.

; The base pointer must carry a real 16-byte promise: either `align 16` on the
; argument's uses or an llvm.assume mask that covers the low four bits.  The
; crash is on the default pipeline, so no option is passed to reach it.
define void @store_four_f32(ptr addrspace(1) align 16 %p, float %a, float %b, float %c, float %d) {
  %p1 = getelementptr float, ptr addrspace(1) %p, i64 1
  %p2 = getelementptr float, ptr addrspace(1) %p, i64 2
  %p3 = getelementptr float, ptr addrspace(1) %p, i64 3
  store float %a, ptr addrspace(1) %p, align 16
  store float %b, ptr addrspace(1) %p1, align 4
  store float %c, ptr addrspace(1) %p2, align 4
  store float %d, ptr addrspace(1) %p3, align 4
  ret void
}
; CHECK-LABEL: store_four_f32:
; The float run merges, and the merged value keeps its element type: the vector
; is <4 x float> and the b128 row takes the float view of the same quad.  The
; point of the test is that the element type is carried through instead of being
; forced to i32; four scalar stores here would mean the f32 run stayed unmerged.
; CHECK: store_v_flat_b128
; CHECK-NOT: store_v_flat_b32
; CHECK: exit
;
; The i32 run, which the pass was written for, must still merge to one row.
define void @store_four_i32(ptr addrspace(1) align 16 %p, i32 %a, i32 %b, i32 %c, i32 %d) {
  %p1 = getelementptr i32, ptr addrspace(1) %p, i64 1
  %p2 = getelementptr i32, ptr addrspace(1) %p, i64 2
  %p3 = getelementptr i32, ptr addrspace(1) %p, i64 3
  store i32 %a, ptr addrspace(1) %p, align 16
  store i32 %b, ptr addrspace(1) %p1, align 4
  store i32 %c, ptr addrspace(1) %p2, align 4
  store i32 %d, ptr addrspace(1) %p3, align 4
  ret void
}
; CHECK-LABEL: store_four_i32:
; CHECK: store_v_flat_b128
; CHECK-NOT: store_v_flat_b32
; CHECK: exit
;
; A mixed run must not be merged into one vector: the four lanes would have two
; different element types.  Each store keeps its own row.
define void @store_mixed_f32_i32(ptr addrspace(1) align 16 %p, float %a, i32 %b, float %c, i32 %d) {
  %p1 = getelementptr i8, ptr addrspace(1) %p, i64 4
  %p2 = getelementptr i8, ptr addrspace(1) %p, i64 8
  %p3 = getelementptr i8, ptr addrspace(1) %p, i64 12
  store float %a, ptr addrspace(1) %p, align 16
  store i32 %b, ptr addrspace(1) %p1, align 4
  store float %c, ptr addrspace(1) %p2, align 4
  store i32 %d, ptr addrspace(1) %p3, align 4
  ret void
}
; CHECK-LABEL: store_mixed_f32_i32:
; CHECK-NOT: store_v_flat_b128
; CHECK-COUNT-4: store_v_flat_b32
; CHECK: exit
