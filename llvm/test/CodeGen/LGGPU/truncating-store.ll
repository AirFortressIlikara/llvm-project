; RUN: llc -mtriple=lggpu -verify-machineinstrs < %s | FileCheck %s
; REQUIRES: lggpu-registered-target
; DAG combining can remove each explicit trunc but the store still consumes
; one VGPR word. The machine verifier must not see a scalar COPY from a pair.

; CHECK-LABEL: narrow32:
; CHECK: store_v_flat_b32 p0, {{v[0-9]+}}, v0-v1
define void @narrow32(ptr %out, i64 %a, i64 %b) {
  %sum = add i64 %a, %b
  %low = trunc i64 %sum to i32
  store i32 %low, ptr %out
  ret void
}
; CHECK-LABEL: narrow16:
; CHECK: store_v_flat_b16 p0, {{v[0-9]+}}, v0-v1
define void @narrow16(ptr %out, i64 %a, i64 %b) {
  %sum = add i64 %a, %b
  %low = trunc i64 %sum to i16
  store i16 %low, ptr %out
  ret void
}
; CHECK-LABEL: narrow8:
; CHECK: store_v_flat_b8 p0, {{v[0-9]+}}, v0-v1
define void @narrow8(ptr %out, i64 %a, i64 %b) {
  %sum = add i64 %a, %b
  %low = trunc i64 %sum to i8
  store i8 %low, ptr %out
  ret void
}
