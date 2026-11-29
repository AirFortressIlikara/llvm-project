; RUN: llc -mtriple=lggpu -verify-machineinstrs < %s -o - | FileCheck %s
;
; The 16-byte alignment gate read any multiple-of-4 byte offset as alignment-preserving.
;
; alignmentOf() walks a pointer expression to decide whether the block a group of
; four loads sits on really is 16-byte aligned.  For a byte GEP it used
;
;   if (offset % 4 == 0) keep the base's alignment;
;
; which is wrong about which pointer is being asked about.  The caller asks about
; the *block base*, the address of the first load, not about the +4 intermediate
; step: a base of `p - 8` or `p + 20` has offset -8 / 20, both multiples of four,
; so the base was declared 16-byte aligned and the wide row was emitted on an
; address that is only 8- or 4-byte aligned.  A block base keeps the base's
; alignment only when its own offset is a multiple of 16.
;
; Note the two shapes are not symmetric in the implementation, and that is why
; both are pinned: decomposeConstantOffset refuses a negative index, so a
; negative-offset GEP becomes the group's raw base and reaches the alignment
; question; a positive offset is decomposed away and the group is only formed
; when its base is the underlying pointer.
;
; Everything here is visible in the selection: b128 for the aligned base, four
; b32 for the misaligned one.
declare void @llvm.assume(i1)

; A base of p-8 is 8-byte aligned even though p is 16-byte aligned.
define i32 @neg8_block_base(ptr %p) {
  %pi = ptrtoint ptr %p to i64
  %a = and i64 %pi, 15
  %c = icmp eq i64 %a, 0
  call void @llvm.assume(i1 %c)
  %b = getelementptr i8, ptr %p, i32 -8
  %p1 = getelementptr i8, ptr %b, i32 4
  %p2 = getelementptr i8, ptr %b, i32 8
  %p3 = getelementptr i8, ptr %b, i32 12
  %v0 = load i32, ptr %b, align 4
  %v1 = load i32, ptr %p1, align 4
  %v2 = load i32, ptr %p2, align 4
  %v3 = load i32, ptr %p3, align 4
  %s0 = add i32 %v0, %v1
  %s1 = add i32 %s0, %v2
  %s2 = add i32 %s1, %v3
  ret i32 %s2
}
; CHECK-LABEL: neg8_block_base:
; A p-8 base must not license the 16-byte row.
; CHECK-NOT: load_v_flat_b128
; CHECK-COUNT-4: load_v_flat_b32

; A base of p-16 is still 16-byte aligned, and the gate must keep saying so: the
; fix is about the offset's value, not about rejecting negative offsets.
define i32 @neg16_block_base(ptr %p) {
  %pi = ptrtoint ptr %p to i64
  %a = and i64 %pi, 15
  %c = icmp eq i64 %a, 0
  call void @llvm.assume(i1 %c)
  %b = getelementptr i8, ptr %p, i32 -16
  %p1 = getelementptr i8, ptr %b, i32 4
  %p2 = getelementptr i8, ptr %b, i32 8
  %p3 = getelementptr i8, ptr %b, i32 12
  %v0 = load i32, ptr %b, align 4
  %v1 = load i32, ptr %p1, align 4
  %v2 = load i32, ptr %p2, align 4
  %v3 = load i32, ptr %p3, align 4
  %s0 = add i32 %v0, %v1
  %s1 = add i32 %s0, %v2
  %s2 = add i32 %s1, %v3
  ret i32 %s2
}
; CHECK-LABEL: neg16_block_base:
; CHECK-COUNT-1: load_v_flat_b128
; CHECK-NOT: load_v_flat_b32

; The unchanged positive case: a block based on the 16-byte-aligned pointer.
define i32 @aligned_base(ptr %p) {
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
; CHECK-LABEL: aligned_base:
; CHECK-COUNT-1: load_v_flat_b128
; CHECK-NOT: load_v_flat_b32
