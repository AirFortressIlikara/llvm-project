; RUN: llc -mtriple=lggpu < %s -o - | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=lggpu -lggpu-allow-dp4a < %s -o - | FileCheck %s --check-prefix=ON
;
; LGGPUDot4 had no test.  It has two matchers and they are controlled differently,
; which is what this file pins:
;
;   * the four-byte matcher runs unconditionally: one accumulator plus four byte
;     products that share the same two words and cover bytes 0..3;
;   * the four-bit (nibble) matcher is behind -lggpu-allow-dp4a, default off, because
;     the fold depends on an implicit scalar input that is still unresolved (the
;     flag's own description says the result cannot be shipped).
;
; The nibble matcher's pairing rule is not "nibble k with byte k": a half of the
; weight word is one group, so nibble 2b pairs with byte b and nibble 2b+1 is the
; other half.  `nibble_wrong_pairing` breaks exactly that rule and must not fold
; even with the flag on -- that is the control for the rule, not just for the flag.
;
; Note this pass is not in the pass registry (its initialize* function is a no-op),
; so unlike the other selector passes it cannot be inspected with -stop-before.

; Four-byte products, with an accumulator: folds without any flag.
define i32 @byte_dot_with_acc(i32 %acc, i32 %A, i32 %B) {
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
  %r = add i32 %acc, %t2
  ret i32 %r
}
; OFF-LABEL: byte_dot_with_acc:
; OFF: v_dp4a_u8_u8_i32
; ON-LABEL: byte_dot_with_acc:
; ON: v_dp4a_u8_u8_i32

; Clang -O2/-O3 form: sext(trunc(lshr)) x zext(trunc(lshr)) + bare lshr 24.
define i32 @byte_dot_sext_zext_bare_srl(i32 %acc, i32 %A, i32 %B) {
  %a0t = trunc i32 %A to i8
  %a0 = sext i8 %a0t to i32
  %a1s = lshr i32 %A, 8
  %a1t = trunc i32 %a1s to i8
  %a1 = sext i8 %a1t to i32
  %a2s = lshr i32 %A, 16
  %a2t = trunc i32 %a2s to i8
  %a2 = sext i8 %a2t to i32
  %a3s = ashr i32 %A, 24
  %a3t = trunc i32 %a3s to i8
  %a3 = sext i8 %a3t to i32
  %b0t = trunc i32 %B to i8
  %b0 = zext i8 %b0t to i32
  %b1s = lshr i32 %B, 8
  %b1t = trunc i32 %b1s to i8
  %b1 = zext i8 %b1t to i32
  %b2s = lshr i32 %B, 16
  %b2t = trunc i32 %b2s to i8
  %b2 = zext i8 %b2t to i32
  %b3 = lshr i32 %B, 24
  %p0 = mul nsw i32 %a0, %b0
  %p1 = mul nsw i32 %a1, %b1
  %p2 = mul nsw i32 %a2, %b2
  %p3 = mul nsw i32 %a3, %b3
  %t0 = add i32 %p0, %p1
  %t1 = add i32 %t0, %p2
  %t2 = add i32 %t1, %p3
  %r = add i32 %acc, %t2
  ret i32 %r
}
; OFF-LABEL: byte_dot_sext_zext_bare_srl:
; OFF: v_dp4a_i8_u8_i32
; ON-LABEL: byte_dot_sext_zext_bare_srl:
; ON: v_dp4a_i8_u8_i32

; Nibbles 0,2,4,6 of the weight word against bytes 0..3 of the activation word:
; one complete low half, so it folds -- but only with the flag.
define i32 @nibble_dot_low_half(i32 %w, i32 %a) {
  %n0 = and i32 %w, 15
  %w8 = lshr i32 %w, 8
  %n2 = and i32 %w8, 15
  %w16 = lshr i32 %w, 16
  %n4 = and i32 %w16, 15
  %w24 = lshr i32 %w, 24
  %n6 = and i32 %w24, 15
  %al0 = shl i32 %a, 24
  %sa0 = ashr i32 %al0, 24
  %al1 = shl i32 %a, 16
  %sa1 = ashr i32 %al1, 24
  %al2 = shl i32 %a, 8
  %sa2 = ashr i32 %al2, 24
  %sa3 = ashr i32 %a, 24
  %p0 = mul i32 %n0, %sa0
  %p1 = mul i32 %n2, %sa1
  %p2 = mul i32 %n4, %sa2
  %p3 = mul i32 %n6, %sa3
  %t0 = add i32 %p0, %p1
  %t1 = add i32 %t0, %p2
  %t2 = add i32 %t1, %p3
  ret i32 %t2
}
; OFF-LABEL: nibble_dot_low_half:
; OFF-NOT: v_dp4a
; ON-LABEL: nibble_dot_low_half:
; ON: v_dp4a_i8_u8_i32

; Nibbles 0,1,2,3 against bytes 0..3: nibble 1 belongs to the high half, so the
; pairing rule is broken and the tree must stay scalar even with the flag on.
define i32 @nibble_wrong_pairing(i32 %w, i32 %a) {
  %n0 = and i32 %w, 15
  %w4 = lshr i32 %w, 4
  %n1 = and i32 %w4, 15
  %w8 = lshr i32 %w, 8
  %n2 = and i32 %w8, 15
  %w12 = lshr i32 %w, 12
  %n3 = and i32 %w12, 15
  %al0 = shl i32 %a, 24
  %sa0 = ashr i32 %al0, 24
  %al1 = shl i32 %a, 16
  %sa1 = ashr i32 %al1, 24
  %al2 = shl i32 %a, 8
  %sa2 = ashr i32 %al2, 24
  %sa3 = ashr i32 %a, 24
  %p0 = mul i32 %n0, %sa0
  %p1 = mul i32 %n1, %sa1
  %p2 = mul i32 %n2, %sa2
  %p3 = mul i32 %n3, %sa3
  %t0 = add i32 %p0, %p1
  %t1 = add i32 %t0, %p2
  %t2 = add i32 %t1, %p3
  ret i32 %t2
}
; ON-LABEL: nibble_wrong_pairing:
; ON-NOT: v_dp4a
