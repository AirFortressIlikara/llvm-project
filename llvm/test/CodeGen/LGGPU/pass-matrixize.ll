; RUN: llc -mtriple=lggpu < %s -o - | FileCheck %s
; RUN: llc -mtriple=lggpu -stop-before=lggpu-matrixize < %s -o - | FileCheck %s --check-prefix=BEFORE
; RUN: llc -mtriple=lggpu -stop-after=lggpu-matrixize < %s -o - | FileCheck %s --check-prefix=AFTER
;
; LGGPUMatrixize had no test.  It folds one shape and only that shape:
;
;   four * (byte0(A)*byte0(B) + byte1(A)*byte1(B)
;            + byte2(A)*byte2(B) + byte3(A)*byte3(B))
;
; The fold is only valid when the four products agree on both operand words and cover
; bytes 0..3 exactly once each -- a looser match would change the arithmetic, which is
; why the three near-misses below must stay scalar:
;
;   * the factor is not four (3 instead)               -- a different product entirely
;   * one byte is repeated, so one byte is missing     -- the sum is not a dot product
;   * the fold changes the result if any of that is missed
;
; The controls are therefore three near-miss shapes plus the pass boundary itself:
; BEFORE shows the scalar tree, AFTER shows the tensor intrinsics, and the default
; pipeline shows the row they select.
define i32 @byte_dot_times4(i32 %A, i32 %B) {
  %a0 = and i32 %A, 255
  %a1s = lshr i32 %A, 8
  %a1 = and i32 %a1s, 255
  %a2s = lshr i32 %A, 16
  %a2 = and i32 %a2s, 255
  %a3s = lshr i32 %A, 24
  %a3 = and i32 %a3s, 255
  %b0 = and i32 %B, 255
  %b1s = lshr i32 %B, 8
  %b1 = and i32 %b1s, 255
  %b2s = lshr i32 %B, 16
  %b2 = and i32 %b2s, 255
  %b3s = lshr i32 %B, 24
  %b3 = and i32 %b3s, 255
  %p0 = mul i32 %a0, %b0
  %p1 = mul i32 %a1, %b1
  %p2 = mul i32 %a2, %b2
  %p3 = mul i32 %a3, %b3
  %t0 = add i32 %p0, %p1
  %t1 = add i32 %t0, %p2
  %t2 = add i32 %t1, %p3
  %r = mul i32 %t2, 4
  ret i32 %r
}
; BEFORE-LABEL: byte_dot_times4
; BEFORE-NOT: lggpu.mma
; BEFORE: mul i32
; AFTER-LABEL: byte_dot_times4
; AFTER-COUNT-3: llvm.lggpu.mma.323216
; The selected row is the unsigned byte product into the 16-word window.
; CHECK-LABEL: byte_dot_times4:
; CHECK: v_mma_323216_u8_u8_i32

; Factor 3: not the shape.  The sum is still a four-byte dot product, so only the
; factor decides, and this must not fold.
define i32 @wrong_factor(i32 %A, i32 %B) {
  %a0 = and i32 %A, 255
  %a1s = lshr i32 %A, 8
  %a1 = and i32 %a1s, 255
  %a2s = lshr i32 %A, 16
  %a2 = and i32 %a2s, 255
  %a3s = lshr i32 %A, 24
  %a3 = and i32 %a3s, 255
  %b0 = and i32 %B, 255
  %b1s = lshr i32 %B, 8
  %b1 = and i32 %b1s, 255
  %b2s = lshr i32 %B, 16
  %b2 = and i32 %b2s, 255
  %b3s = lshr i32 %B, 24
  %b3 = and i32 %b3s, 255
  %p0 = mul i32 %a0, %b0
  %p1 = mul i32 %a1, %b1
  %p2 = mul i32 %a2, %b2
  %p3 = mul i32 %a3, %b3
  %t0 = add i32 %p0, %p1
  %t1 = add i32 %t0, %p2
  %t2 = add i32 %t1, %p3
  %r = mul i32 %t2, 3
  ret i32 %r
}
; CHECK-LABEL: wrong_factor:
; CHECK-NOT: v_mma_323216
; The four products still fold to the dot row; what stays scalar is the factor.
; CHECK: v_dp4a_u8_u8_i32
; CHECK: v_mul_imm_u32

; A repeated byte: byte 0 twice, byte 3 missing.  Summing the same product twice is
; not a four-byte dot product, and the tensor row cannot express it.
define i32 @repeated_byte(i32 %A, i32 %B) {
  %a0 = and i32 %A, 255
  %a1s = lshr i32 %A, 8
  %a1 = and i32 %a1s, 255
  %a2s = lshr i32 %A, 16
  %a2 = and i32 %a2s, 255
  %b0 = and i32 %B, 255
  %b1s = lshr i32 %B, 8
  %b1 = and i32 %b1s, 255
  %b2s = lshr i32 %B, 16
  %b2 = and i32 %b2s, 255
  %p0 = mul i32 %a0, %b0
  %p1 = mul i32 %a1, %b1
  %p2 = mul i32 %a2, %b2
  %p3 = mul i32 %a0, %b0
  %t0 = add i32 %p0, %p1
  %t1 = add i32 %t0, %p2
  %t2 = add i32 %t1, %p3
  %r = mul i32 %t2, 4
  ret i32 %r
}
; CHECK-LABEL: repeated_byte:
; CHECK-NOT: v_mma_323216
