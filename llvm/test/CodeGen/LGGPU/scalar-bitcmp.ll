; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs < %s -o - | FileCheck %s
;
; Verify all four scalar bit-test instructions emit directly without falling
; back to the 10-instruction vector path: s_bitcmp0_b32 (DAGCombine turns
; `(w & (1 << i)) == 0` into `zext(xor(trunc(srl w, i) to i1, 1))`),
; s_bitcmp1_b32, s_bitcmprev0_imm_b32, and s_bitcmprev1_imm_b32.

declare i32 @llvm.lggpu.read.first.lane(i32)

; CHECK-LABEL: test_bitcmp0:
; CHECK: s_bitcmp0_b32
; CHECK: s_select_b32 (scc) {{s[0-9]+}}, {{s[0-9]+}}, zero, SCC
; CHECK-NOT: v_cmp_imm_lg_u32
define i32 @test_bitcmp0(i32 %a, i32 %b) {
  %word = call i32 @llvm.lggpu.read.first.lane(i32 %a)
  %index = call i32 @llvm.lggpu.read.first.lane(i32 %b)
  %mask = shl i32 1, %index
  %selected = and i32 %word, %mask
  %cond = icmp eq i32 %selected, 0
  %res = zext i1 %cond to i32
  ret i32 %res
}

; CHECK-LABEL: test_bitcmp1:
; CHECK: s_bitcmp1_b32
; CHECK: s_select_b32 (scc) {{s[0-9]+}}, {{s[0-9]+}}, zero, SCC
define i32 @test_bitcmp1(i32 %a, i32 %b) {
  %word = call i32 @llvm.lggpu.read.first.lane(i32 %a)
  %index = call i32 @llvm.lggpu.read.first.lane(i32 %b)
  %mask = shl i32 1, %index
  %selected = and i32 %word, %mask
  %cond = icmp ne i32 %selected, 0
  %res = zext i1 %cond to i32
  ret i32 %res
}

; CHECK-LABEL: test_bitcmprev0_imm:
; CHECK: s_bitcmprev0_imm_b32 {{s[0-9]+}}, {{s[0-9]+}}, 0x80000001
define i32 @test_bitcmprev0_imm(i32 %b) {
  %index = call i32 @llvm.lggpu.read.first.lane(i32 %b)
  %mask = shl i32 1, %index
  %selected = and i32 2147483649, %mask
  %cond = icmp eq i32 %selected, 0
  %res = zext i1 %cond to i32
  ret i32 %res
}

; CHECK-LABEL: test_bitcmprev1_imm:
; CHECK: s_bitcmprev1_imm_b32 {{s[0-9]+}}, {{s[0-9]+}}, 0x80000001
define i32 @test_bitcmprev1_imm(i32 %b) {
  %index = call i32 @llvm.lggpu.read.first.lane(i32 %b)
  %mask = shl i32 1, %index
  %selected = and i32 2147483649, %mask
  %cond = icmp ne i32 %selected, 0
  %res = zext i1 %cond to i32
  ret i32 %res
}
