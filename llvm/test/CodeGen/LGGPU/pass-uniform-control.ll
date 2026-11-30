; RUN: llc -mtriple=lggpu < %s -o - | FileCheck %s
;
; The accepting half of LGGPUUniformControl, which pass-uniform-control-reject.ll
; pins from the refusing side.  Two things must hold at once:
;
;   * in the native OpenCL mode a condition derived from an argument is uniform --
;     the launcher hands the whole work-group one argument record -- so the branch
;     compiles;
;   * the same divergent branch compiles when the native attribute is absent, which
;     is what keeps the mode explicit: ordinary llc input is not subjected to an
;     admission rule that belongs to the launcher's ABI.
;
; Together with the reject file this is a control in both directions: dropping the
; check makes the reject file fail, and making the check unconditional makes this
; one fail.
define void @uniform_branch(i32 %n) #0 {
entry:
  ; An Argument is AlwaysUniform in the native mode.
  %c = icmp eq i32 %n, 0
  br i1 %c, label %A, label %B
A:
  ret void
B:
  ret void
}

; A divergent condition with no native attribute: admitted, because the mode is off.
define void @plain_divergent(ptr %p) {
entry:
  %v = load i32, ptr %p, align 4
  %c = icmp eq i32 %v, 0
  br i1 %c, label %A, label %B
A:
  ret void
B:
  ret void
}

attributes #0 = { "lggpu-opencl-kernarg-base"="140737488355328" }

; CHECK-LABEL: uniform_branch:
; CHECK: v_cmp_imm_eq_i32
; CHECK: czb

; CHECK-LABEL: plain_divergent:
; CHECK: load_v_flat_b32
; CHECK: czb
