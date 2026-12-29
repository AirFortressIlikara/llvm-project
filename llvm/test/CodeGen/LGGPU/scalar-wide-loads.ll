; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs < %s | FileCheck %s
; The scalar wide-read rows take their address from a whole descriptor group,
; not one register: the flat rows read a 64-bit (s0-s1) pair and the buffer rows
; a 128-bit (s0-s3) quad.  Describing the restored catalog's RJ8x2/RJ8x4 field as
; a single register is what made the machine verifier abort with
;   $s0_s1_s2_s3 is not a AnyReg register
; in every scalar_buffer_w* / scalar_flat_w* Phase2 case (2026-11-28 review).
declare <4 x i32> @llvm.lggpu.buffer.descriptor64(i64)
declare <8 x i32> @llvm.lggpu.load.scalar.buffer.w8(<4 x i32>)
declare <16 x i32> @llvm.lggpu.load.scalar.buffer.w16(<4 x i32>)
declare <8 x i32> @llvm.lggpu.load.scalar.flat.w8(i64)
declare <16 x i32> @llvm.lggpu.load.scalar.flat.w16(i64)
define i32 @buff_w8(i64 %address) {
  %descriptor = call <4 x i32> @llvm.lggpu.buffer.descriptor64(i64 %address)
  %words = call <8 x i32> @llvm.lggpu.load.scalar.buffer.w8(<4 x i32> %descriptor)
  %w0 = extractelement <8 x i32> %words, i32 0
  ret i32 %w0
}
define i32 @buff_w16(i64 %address) {
  %descriptor = call <4 x i32> @llvm.lggpu.buffer.descriptor64(i64 %address)
  %words = call <16 x i32> @llvm.lggpu.load.scalar.buffer.w16(<4 x i32> %descriptor)
  %w0 = extractelement <16 x i32> %words, i32 0
  ret i32 %w0
}
define i32 @flat_w8(i64 %address) {
  %words = call <8 x i32> @llvm.lggpu.load.scalar.flat.w8(i64 %address)
  %w0 = extractelement <8 x i32> %words, i32 0
  ret i32 %w0
}
define i32 @flat_w16(i64 %address) {
  %words = call <16 x i32> @llvm.lggpu.load.scalar.flat.w16(i64 %address)
  %w0 = extractelement <16 x i32> %words, i32 0
  ret i32 %w0
}
define i32 @flat_w8_off(i64 %address) {
  %addr = add i64 %address, 64
  %words = call <8 x i32> @llvm.lggpu.load.scalar.flat.w8(i64 %addr)
  %w0 = extractelement <8 x i32> %words, i32 0
  ret i32 %w0
}
; CHECK-LABEL: buff_w8:
; CHECK: load_s_buff_w8
; CHECK-LABEL: buff_w16:
; CHECK: load_s_buff_w16
; CHECK-LABEL: flat_w8:
; CHECK: load_s_flat_w8
; CHECK-LABEL: flat_w16:
; CHECK: load_s_flat_w16
; CHECK-LABEL: flat_w8_off:
; CHECK: load_s_flat_w8 {{s[0-9]+-s[0-9]+}}, {{s[0-9]+-s[0-9]+}}, zero, 0x00040
