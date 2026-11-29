; RUN: llc -mtriple=lggpu -stop-after=lggpu-simt-control < %s -o - | FileCheck %s
;
; LGGPUSIMTControl had no test.  It rewrites a divergent kernel into one uniform
; dispatch loop over the source blocks, with `select`s keeping the values of lanes
; that are not executing the current block -- 76 lines of input become 222.
;
; It needs *two* attributes, and the second one is the trap this test pins:
;
;   * "lggpu-opencl-workspace-base" supplies the per-lane frame (32 lanes * 32
;     bytes, 32-byte aligned);
;   * "lggpu-opencl-kernarg-base" is what makes the uniformity analysis report any
;     divergence at all -- LGGPU's TargetTransformInfo answers hasBranchDivergence()
;     from that attribute alone, and with no divergence reported the pass finds
;     nothing to convert and returns quietly.
;
; So the same divergent function is converted with both attributes and untouched
; with only the workspace one.  One module holds both, and they do not interact, so
; a single pipeline run checks both halves -- and the pair is the control: it fails
; if either the required-attribute set or the conversion itself changes.  The real
; pipeline sets both together, so this is a property of the pass rather than of a
; shipping path, but it is the property that makes "the pass found nothing" look
; like "there was nothing to find".
;
; The fatal paths (an unaligned or zero workspace address, and a non-void kernel)
; are in pass-simt-control-reject.ll, because a fatal error ends the llc run.

; Both attributes: converted.  The source branch no longer decides control -- it
; became a value -- and the values are merged with selects inside the dispatch loop.
define void @div_kernel(ptr %p, ptr %out) #0 {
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

; CHECK-LABEL: define void @div_kernel
; CHECK-NOT: br i1 %c, label %A, label %B
; CHECK-COUNT-4: select i1
; The dispatch loop tests a logical program counter, so a branch remains.
; CHECK: br i1

; Only the workspace attribute: no divergence is reported, so nothing is converted
; and the source branch survives.
define void @no_kernarg_base(ptr %p, ptr %out) #1 {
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

; CHECK-LABEL: define void @no_kernarg_base
; CHECK: br i1 %c, label %A, label %B
; CHECK-NOT: select i1

; The raw ISA rendezvous is a legitimate synchronisation point, not only the
; OpenCL barrier form.  The hardware uses the raw one and the vendor's kernels
; are built on it, which is why both are accepted here; before that, a work-group
; wider than one wave could not be expressed at all.
;
; This matters for the conversion, not just for validity: the pass re-emits a
; block under a single wave-wide mask, so a call it does not recognise as a
; barrier makes the whole function ineligible and the branch survives.  Measured
; with the raw form dropped from the accepted set: this function goes from a
; converted dispatch loop back to the original `br i1 %c`, so the assertion below
; is the difference between the two behaviours.
define void @div_barrier_raw(ptr %p, ptr %out) #0 {
entry:
  %v = load i32, ptr %p, align 4
  %c = icmp eq i32 %v, 0
  br i1 %c, label %A, label %B
A:
  store i32 1, ptr %out, align 4
  ret void
B:
  call void @llvm.lggpu.barrier()
  ret void
}

; CHECK-LABEL: define void @div_barrier_raw
; CHECK-NOT: br i1 %c, label %A, label %B
; CHECK: select i1

declare void @llvm.lggpu.barrier()

attributes #0 = { "lggpu-opencl-workspace-base"="1048576" "lggpu-opencl-kernarg-base"="140737488355328" }
attributes #1 = { "lggpu-opencl-workspace-base"="1048576" }
