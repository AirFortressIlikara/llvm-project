; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs < %s | FileCheck %s
; The flat read-modify-write returns the old cell through the tied data operand,
; so the destination is the whole compare/replacement tuple: VGPR64 for the b32
; row (compare in the low word, replacement in the high) and VGPR128 for the b64
; row (two pairs).  The IR value is the low word/pair of that tuple.
;
; Tying a 64-bit destination to the 128-bit operand used to make the two-address
; pass copy across register classes -- the machine verifier aborted with
;   Expected a VGPR64 register, but got a VGPR
; and the replacement's high half was truncated (2026-11-28 review).
define i32 @cmpxchg_i32(i32 %compare, i32 %replacement, ptr %cell) {
  %r = cmpxchg ptr %cell, i32 %compare, i32 %replacement syncscope("singlethread") monotonic monotonic, align 4
  %old = extractvalue {i32, i1} %r, 0
  ret i32 %old
}
define i64 @cmpxchg_i64(i64 %compare, i64 %replacement, ptr %cell) {
  %r = cmpxchg ptr %cell, i64 %compare, i64 %replacement syncscope("singlethread") monotonic monotonic, align 8
  %old = extractvalue {i64, i1} %r, 0
  ret i64 %old
}
; CHECK-LABEL: cmpxchg_i32:
; CHECK: atomic_v_flat_cmpswap_b32
; CHECK-LABEL: cmpxchg_i64:
; CHECK: atomic_v_flat_cmpswap_b64
