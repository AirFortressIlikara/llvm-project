; RUN: not llc -mtriple=lggpu -lggpu-opencl-native < %s -o /dev/null 2>&1 \
; RUN:   | FileCheck %s

; A vector that has to be scalarised but has a user the scalariser does not
; rewrite must be refused by name, not deleted out from under that user.
;
; LGGPUVectorScalarize (lggpuScalarizeVectorValues) replaces a vector operation
; with per-lane scalars and records the original for deletion.  It used to
; decide "is this dead yet?" by asking whether every user was also queued for
; deletion -- but the llvm.lggpu.* calls are kept, so a vector whose only user
; is one of those looked dead and was erased while still used:
;
;   While deleting: <4 x i32> %b
;   Use still stuck around after Def is destroyed:
;       %r = call <4 x i32> @llvm.lggpu.load.scalar.buffer.w4(<4 x i32> %b)
;   UNREACHABLE executed at llvm/lib/IR/Value.cpp:102!
;
; The requirement is that the list of users is empty, not that the users are
; also doomed, and the value has to be reported rather than dropped.

; CHECK: LLVM ERROR: native OpenCL narrow vector add is not implemented
; CHECK-SAME: (in @vector_user_kept)

target triple = "lggpu"

declare <4 x i32> @llvm.lggpu.load.scalar.buffer.w4(<4 x i32>)

define spir_kernel void @vector_user_kept(ptr addrspace(1) %p) {
entry:
  %a = load <4 x i32>, ptr addrspace(1) %p, align 16
  ; %b is a vector this pass scalarises: the extractelement below sets
  ; HasLaneOps, which makes every lane vector in the function eligible.
  %b = add <4 x i32> %a, %a
  ; Its only user is an lggpu intrinsic, which the pass keeps.
  %r = call <4 x i32> @llvm.lggpu.load.scalar.buffer.w4(<4 x i32> %b)
  %e = extractelement <4 x i32> %r, i32 0
  store i32 %e, ptr addrspace(1) %p, align 4
  ret void
}
