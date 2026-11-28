; Which half of a 64-bit pair a `trunc i64 to i1` reads.
;
; This file exists because a review claimed the low-bit truncation read the high
; half, and the claim was wrong for a subtle reason worth pinning down: TableGen
; numbers subregisters from one, so the DAG's `TargetConstant:i32<1>` in
; `EXTRACT_SUBREG t2, TargetConstant:i32<1>` is sub0 (offset 0, the low word),
; while sub1 (offset 32) prints as `<2>`.  Reading the DAG dump without that
; offset makes `trunc i64 %x to i1` look like a high-word extract.
;
; The three shapes below are the whole lowering:
;   trunc (i64)            -> AND with 1 of the low word
;   trunc (srl x, 32)      -> no shift at all, AND with 1 of the high word
;   trunc (srl x, 33)      -> a real 64-bit shift, then AND with 1 of the low word
; The first two are the ones that must never swap: swapping them turns `x & 1`
; into `x >> 32 & 1` and vice versa, silently, with no diagnostic.
;
; The checks are at finalize-isel so the subregister is still spelled out.  A
; selector change that broke the pairing would have to change `.sub0` to
; `.sub1` here, which is exactly the regression this pins.
;
; RUN: llc -mtriple=lggpu -stop-after=finalize-isel < %s -o - | FileCheck %s

define i32 @low_bit(i64 %x) {
; CHECK-LABEL: name:            low_bit
; CHECK: [[PAIR32:%[0-9]+]]:vgpr = COPY %{{[0-9]+}}.sub0
; CHECK: V_AND_IMM_B32 $p0, killed [[PAIR32]], 1
  %t = trunc i64 %x to i1
  %z = zext i1 %t to i32
  ret i32 %z
}

define i32 @bit32(i64 %x) {
; CHECK-LABEL: name:            bit32
; The shift is folded into the choice of half: no V_SRL_B64 here.
; CHECK-NOT: V_SRL_B64
; CHECK: [[PAIR32:%[0-9]+]]:vgpr = COPY %{{[0-9]+}}.sub1
; CHECK: V_AND_IMM_B32 $p0, killed [[PAIR32]], 1
  %s = lshr i64 %x, 32
  %t = trunc i64 %s to i1
  %z = zext i1 %t to i32
  ret i32 %z
}

define i32 @bit33(i64 %x) {
; CHECK-LABEL: name:            bit33
; 33 is not a half, so the value really is shifted, and the low word holds the
; answer afterwards.
; CHECK: [[SHIFTED:%[0-9]+]]:vgpr64 = V_SRL_B64 $p0, %{{[0-9]+}}, killed %{{[0-9]+}}
; CHECK: [[PAIR32:%[0-9]+]]:vgpr = COPY [[SHIFTED]].sub0
; CHECK: V_AND_IMM_B32 $p0, killed [[PAIR32]], 1
  %s = lshr i64 %x, 33
  %t = trunc i64 %s to i1
  %z = zext i1 %t to i32
  ret i32 %z
}
