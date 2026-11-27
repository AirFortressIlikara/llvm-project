; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs < %s | FileCheck %s
; D35: `trunc i64 to i16` had no selection row, so the q6 unpacker aborted with
;   Cannot select: t3: i16 = truncate t2 (i64)
; The fix composes the two rows that already existed: extract the low word of
; the 64-bit pair (the same sub0 the i64 -> i32 truncation uses), then the
; i32 -> i16 COPY.  Consumers widen from the low half explicitly, which is why
; the zext row masks with 0xffff and the sext row uses v_sext_i32_i16.
define i16 @trunc_ret(i64 %x) {
  %t = trunc i64 %x to i16
  ret i16 %t
}
define void @trunc_store(i64 %x, ptr %p) {
  %t = trunc i64 %x to i16
  store i16 %t, ptr %p, align 2
  ret void
}
define i32 @trunc_zext(i64 %x) {
  %t = trunc i64 %x to i16
  %z = zext i16 %t to i32
  ret i32 %z
}
define i32 @trunc_sext(i64 %x) {
  %t = trunc i64 %x to i16
  %s = sext i16 %t to i32
  ret i32 %s
}
; CHECK-LABEL: trunc_ret:
; CHECK: exit
; CHECK-LABEL: trunc_store:
; CHECK: store_v_flat_b16
; CHECK-LABEL: trunc_zext:
; CHECK: v_and_imm_b32 {{.*}}0x0000ffff
; CHECK-LABEL: trunc_sext:
; CHECK: v_sext_i32_i16
