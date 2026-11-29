; RUN: llc -mtriple=lggpu < %s -o - | FileCheck %s

; LGGPUUnmodelledCheck's f64 allowlist decides which f64 users reach the
; selector.  Two rows exist for arithmetic (v_add_f64, v_mul_f64) and the
; catalogue has no v_sub_f64 at all, so the allowlist is not "f64 is supported"
; but "these users of an f64 value are modelled".
;
; Nothing in llvm/test covered this: the f64 corpus lives in test/Phase2 and is
; checked by tools/check_phase2_shapes.py, which does not run through lit.  The
; mutation that drops the structural part of the allowlist (bitcast, load,
; store, phi, ret, freeze) left lit at 57/57 while making `llc
; test/Phase2/f64_alu.ll` fail with "phase 2 does not model this f64 operation:
; ret" -- the returned value was the only thing keeping that kernel alive, and
; nothing here said so.
;
; Each shape gets its own function so a regression names the one that broke.
; The refusal half is in f64-unmodelled-use-reject.ll, because a fatal error
; ends the llc run.

; CHECK-LABEL: f64_ret:
; CHECK: v_add_f64
define double @f64_ret(double %a, double %b) {
  %r = fadd double %a, %b
  ret double %r
}

; CHECK-LABEL: f64_phi:
; CHECK: v_add_f64
define double @f64_phi(double %a, double %b, i32 %n) {
entry:
  %c = icmp eq i32 %n, 0
  br i1 %c, label %t, label %f
t:
  %x = fadd double %a, %b
  br label %j
f:
  %y = fmul double %a, %b
  br label %j
j:
  %p = phi double [ %x, %t ], [ %y, %f ]
  ret double %p
}

; CHECK-LABEL: f64_bitcast:
; CHECK: v_add_f64
define i64 @f64_bitcast(double %a, double %b) {
  %r = fadd double %a, %b
  %i = bitcast double %r to i64
  ret i64 %i
}

; CHECK-LABEL: f64_store:
; CHECK: v_add_f64
define void @f64_store(ptr %p, double %a, double %b) {
  %r = fadd double %a, %b
  store double %r, ptr %p, align 8
  ret void
}
