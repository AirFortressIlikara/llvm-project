; RUN: not llc -mtriple=lggpu < %s -o /dev/null 2>&1 | FileCheck %s
;
; LGGPUUniformControl had no test.  It is not an optimization: it is the admission
; check for the native OpenCL mode, and it exists because this backend's branch
; instructions decide for the whole wave and never change the execution mask.
; A divergent conditional branch therefore cannot be compiled correctly, and the
; pass refuses the function instead of emitting code that would silently take one
; lane's decision for the wave's.
;
; This file pins the refusal.  The positive half -- a uniform branch on an argument
; compiles, and the same divergent branch compiles when the native attribute is
; absent -- is in pass-uniform-control.ll, because a fatal error ends the whole
; llc run and the two halves cannot share a module.
;
; The control is easy to state: if the check stopped running, or started accepting
; divergent conditions, llc would succeed and `not` would fail the test.
define void @divergent_branch(ptr %p) #0 {
entry:
  ; A load is NeverUniform: it may observe another lane's write.
  %v = load i32, ptr %p, align 4
  %c = icmp eq i32 %v, 0
  br i1 %c, label %A, label %B
A:
  ret void
B:
  ret void
}

attributes #0 = { "lggpu-opencl-kernarg-base"="140737488355328" }

; CHECK: LLVM ERROR: LGGPU OpenCL divergent control flow is not implemented
