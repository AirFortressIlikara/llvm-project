; RUN: llc -mtriple=lggpu < %s -o %t.off
; RUN: llc -mtriple=lggpu -enable-lggpu-loop-load-hoist < %s -o %t.on
; RUN: diff %t.off %t.on
; RUN: llc -mtriple=lggpu -stop-before=lggpu-loop-load-hoist < %s -o - | FileCheck %s
;
; LGGPULoopLoadHoist had no test, and this is deliberately a *negative* one: the
; pass must not change the code yet.
;
; Its header records the state honestly (STATUS 2026-12-03): the constant
; materialisations move, but the argument loads do not, because they reuse one
; address pair (`v4_v5`) for several addresses and one of those loads writes that
; same pair -- so the pair stays loop-defined and every load looks variant.  Machine
; sinking was ruled out as the cause; the durable fix is a different lowering of
; kernel arguments.  The pass is off by default for that reason.
;
; Measured for the record: with the flag on, none of the 403 Phase2 kernels changes
; its output, and neither does this file's loop.  So the diff above is a guard with a
; useful failure mode: the day the hoist starts moving instructions, this test fails
; and whoever fixes the blocker replaces it with a positive one that shows the load
; and its CHECK in the preheader.  Locking the limitation in is the point -- silently
; gaining the transformation later would go unrecorded otherwise.
;
; The FileCheck half pins where the materialisations are today, so the same file
; documents what the pass would be moving: inside the loop body.
define void @loop_kernel(ptr %out, i32 %n) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i1, %loop ]
  %p = getelementptr i32, ptr %out, i32 %i
  %v = load i32, ptr %p, align 4
  store i32 %v, ptr %p, align 4
  %i1 = add i32 %i, 1
  %c = icmp eq i32 %i1, %n
  br i1 %c, label %exit, label %loop
exit:
  ret void
}

; The loop block still carries its own constants today.
; CHECK: bb.1
; CHECK: V_MOV_IMM_B32
