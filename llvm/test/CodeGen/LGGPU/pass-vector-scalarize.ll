; RUN: llc -mtriple=lggpu -stop-after=lggpu-vector-scalarize < %s -o - \
; RUN:   | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=lggpu -lggpu-opencl-native -stop-after=lggpu-vector-scalarize \
; RUN:   < %s -o - | FileCheck %s --check-prefix=ON

; LGGPUVectorScalarize had no test.  It exists because the OpenCL lowering can
; leave vector-typed values behind that the SIMT control pass did not have to
; see, and the selector has no row for most of them; it expands them into
; per-lane scalars.
;
; What is easy to get wrong, and what this file pins, is the gate: the pass does
; nothing at all unless the native-geometry or one-group mode is on.  Those two
; are the modes whose kernels were lowered by lggpuScalarizeVectorValues in the
; first place, so running the expansion on a plain module would change code the
; author never asked to change.  The OFF run is that half, and it is the one
; that would break if the gate were dropped.

target triple = "lggpu"

; OFF-LABEL: define void @vadd_off(ptr %p)
; OFF: add <2 x i32>
; OFF-NOT: extractelement
define void @vadd_off(ptr %p) {
entry:
  %a = load <2 x i32>, ptr %p
  %b = load <2 x i32>, ptr %p
  %s = add <2 x i32> %a, %b
  store <2 x i32> %s, ptr %p
  ret void
}

; ON-LABEL: define void @vadd_on(ptr %p)
; ON-NOT: add <2 x i32>
; ON: add i32
; ON: add i32
define void @vadd_on(ptr %p) {
entry:
  %a = load <2 x i32>, ptr %p
  %b = load <2 x i32>, ptr %p
  %s = add <2 x i32> %a, %b
  store <2 x i32> %s, ptr %p
  ret void
}
