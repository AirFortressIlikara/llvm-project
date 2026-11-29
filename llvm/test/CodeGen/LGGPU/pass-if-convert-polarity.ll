; RUN: llc -mtriple=lggpu -enable-lggpu-if-convert -lggpu-if-convert-standalone \
; RUN:     -stop-after=lggpu-if-convert < %s -o - | FileCheck %s --check-prefix=CHECK-TRUE --check-prefix=CHECK-FALSE
;
; The two functions are the same diamond with the branch's successors swapped, so
; the arm sits on the true edge in one and on the false edge in the other.  The
; mask must follow the edge: the false-edge arm is guarded by the *negation* of
; the condition.  Before that was fixed, both compiled to the same mask -- the
; condition unchanged -- which made `if (c) skip; else work;` do `work` when c
; held.  The assertion below is therefore "the two outputs differ", not "each
; looks like this": a regression makes them identical.
;
; Reachability, which is why the pass needs a standalone switch to be seen at
; all: the pass only converts an arm whose store address is lane varying, the
; only lane-varying source in the IR is llvm.lggpu.thread.id, and the unmodelled
; check rejects that intrinsic before this pass would run in a full compile.
; -lggpu-if-convert-standalone runs this pass and nothing else, so the output is
; observable; a full compile still rejects the same intrinsics.
;
; The condition is `thread.id == 0` because that is the shape the pass is written
; for (a reduction's guarded update), and laneVarying() only recognises the
; intrinsic itself, so the id has to be the operand of the address, not of a
; value computed from it.

declare i32 @llvm.lggpu.thread.id()

; The arm is the true successor.
define spir_kernel void @arm_on_true(ptr addrspace(1) %p) #0 {
entry:
  %lid = call i32 @llvm.lggpu.thread.id()
  %g = getelementptr i32, ptr addrspace(1) %p, i32 %lid
  %c = icmp eq i32 %lid, 0
  br i1 %c, label %work, label %join
work:
  store i32 2, ptr addrspace(1) %g
  br label %join
join:
  ret void
}

; The same, with the successors swapped: the arm is the false successor, so the
; guard is the negation.
define spir_kernel void @arm_on_false(ptr addrspace(1) %p) #0 {
entry:
  %lid = call i32 @llvm.lggpu.thread.id()
  %g = getelementptr i32, ptr addrspace(1) %p, i32 %lid
  %c = icmp eq i32 %lid, 0
  br i1 %c, label %join, label %work
work:
  store i32 2, ptr addrspace(1) %g
  br label %join
join:
  ret void
}

attributes #0 = { "lggpu-opencl-workspace-base"="1048576" "lggpu-opencl-kernarg-base"="140737488355328" }

; CHECK-TRUE-LABEL: define spir_kernel void @arm_on_true(
; CHECK-TRUE: select i1 %c, i32 2, i32 %ifconv.old
; CHECK-TRUE-NOT: select i1 %ifconv.pred

; CHECK-FALSE-LABEL: define spir_kernel void @arm_on_false(
; CHECK-FALSE: %ifconv.pred = xor i1 %c, true
; CHECK-FALSE: select i1 %ifconv.pred, i32 2, i32 %ifconv.old
