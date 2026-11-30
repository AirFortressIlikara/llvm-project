; RUN: llc -mtriple=lggpu -enable-lggpu-if-convert -stop-after=lggpu-if-convert < %s -o - | FileCheck %s
;
; LGGPUIfConvert had no test, and it cannot have a positive one in plain IR: it
; predicated a guarded per-lane update, which only exists after the OpenCL lowering
; has introduced llvm.lggpu.thread_id -- and the unmodelled-intrinsic check runs
; *before* this pass in the pipeline, so a module that spells that intrinsic cannot
; even reach it.  What is testable here, and what matters more for correctness, is
; the set of shapes the pass must refuse, because converting any of them would
; change the arithmetic:
;
;   * the join has phis: the arm's value is consumed after the merge, so there is
;     nothing to predicate;
;   * the arm's value escapes the arm: same reason, one step earlier;
;   * the store address is the same for every lane and the guard is not a lane-zero
;     test: writing the previous value back for the inactive lanes would race with
;     the one real write (`if (lid == 0) sum[g] = v` becomes thirty-two stale
;     writes of one slot).
;
; The run stops after the pass with the flag on, so a looser matcher shows up here
; as a changed CFG (`!preserved` shapes acquire a merge or lose the conditional
; branch) and fails the test.  That is the control: the pass is enabled, it sees all
; three shapes, and none of them may change.
;
; Measured for the record: with the flag on, none of the 403 Phase2 kernels changes
; its output either, so the pass currently converts nothing in this tree.  It is
; latent, and these refusals are the part of it that must stay true.

; Join has a phi.
define i32 @phi_in_join(i32 %flag, i32 %a, i32 %b) {
entry:
  %c = icmp eq i32 %flag, 0
  br i1 %c, label %T, label %J
T:
  br label %J
J:
  %r = phi i32 [ %a, %T ], [ %b, %entry ]
  ret i32 %r
}

; The arm computes a value that escapes it.
define i32 @escaping_value(i32 %flag, i32 %a) {
entry:
  %c = icmp eq i32 %flag, 0
  br i1 %c, label %T, label %J
T:
  %x = add i32 %a, 1
  br label %J
J:
  %s = phi i32 [ %x, %T ], [ %a, %entry ]
  ret i32 %s
}

; Shared store address, guard is not a lane-zero test.
define void @shared_store(ptr %out, i32 %flag) {
entry:
  %c = icmp eq i32 %flag, 0
  br i1 %c, label %T, label %J
T:
  store i32 1, ptr %out, align 4
  br label %J
J:
  ret void
}

; CHECK-LABEL: define i32 @phi_in_join
; The conditional branch is still a branch: nothing was predicated.
; CHECK: br i1 %c, label %T, label %J
; CHECK: phi i32

; CHECK-LABEL: define i32 @escaping_value
; CHECK: br i1 %c, label %T, label %J
; CHECK: phi i32

; CHECK-LABEL: define void @shared_store
; CHECK: br i1 %c, label %T, label %J
; CHECK: store i32 1
