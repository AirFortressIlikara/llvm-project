; RUN: not llc -mtriple=lggpu -stop-after=lggpu-simt-control < %s -o /dev/null 2>&1 | FileCheck %s
;
; The rejecting half of LGGPUSIMTControl, which pass-simt-control.ll pins from the
; converting side.  The workspace address is the per-lane frame the rewrite hands to
; every lane (32 lanes * 32 bytes), so it must be present, decimal, 32-byte aligned,
; and small enough that the last lane's frame cannot wrap.  A bad one would have the
; generated code write outside the allocation, so the pass refuses rather than
; emitting something that looks like it works.
;
; The same pass also refuses a non-void kernel ("LGGPU SIMT requires a void OpenCL
; kernel") and an unmodelled call contract; those are separate fatal errors and each
; ends the llc run, so they cannot share a module with this one.
define void @bad_workspace(ptr %p, ptr %out) #0 {
entry:
  %v = load i32, ptr %p, align 4
  %c = icmp eq i32 %v, 0
  br i1 %c, label %A, label %B
A:
  store i32 1, ptr %out, align 4
  ret void
B:
  ret void
}

; 1048580 is not a multiple of 32.
attributes #0 = { "lggpu-opencl-workspace-base"="1048580" "lggpu-opencl-kernarg-base"="140737488355328" }

; CHECK: LLVM ERROR: invalid LGGPU SIMT workspace address
