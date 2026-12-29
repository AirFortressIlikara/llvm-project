; RUN: llc -mtriple=lggpu -lggpu-flat-fence-split-class=false < %s -o - | FileCheck %s --check-prefix=ALL
; RUN: llc -mtriple=lggpu -lggpu-flat-fence-split-class=false -lggpu-flat-fence-mask=1 < %s -o - | FileCheck %s --check-prefix=MASK1
; RUN: llc -mtriple=lggpu -lggpu-flat-fence-split-class=false -lggpu-flat-fence-site-mask < %s -o - | FileCheck %s --check-prefix=SITE
; RUN: llc -mtriple=lggpu < %s -o - | FileCheck %s --check-prefix=SPLIT
;
; LGGPUFlatLoadFence had no test.  It is the one untested pass the corpus does
; exercise (it fires on 47 of the first 60 Phase2 kernels), so what was missing is
; not a shape but a control: something that shows the pass's decisions are still
; being made.  Two of its knobs both narrow the completion mask of the fence that
; follows a flat load, and they narrow it differently, which pins both the default
; and the mechanism:
;
;   default            every control transfer drains all four classes
;                      (k, vm, vs, sm -- mask 15)
;   -lggpu-flat-fence-mask=1      a literal mask, here k only
;   -lggpu-flat-fence-site-mask   the class of the operation being fenced
;                                 (a flat load is vm)
;
; The load is the last memory operation before the exit, so its fence is the
; `check` between the load and `exit`; the entry `check` is not affected by either
; knob, which is why the three prefixes can share one shape.
define i32 @load_fence_mask(ptr %p, ptr %q) {
  store i32 7, ptr %p, align 4
  %v = load i32, ptr %q, align 4
  ret i32 %v
}

; ALL-LABEL: load_fence_mask:
; The default drains everything: the fence between the load and the exit is 15.
; ALL: load_v_flat_b32
; ALL-NEXT: check k vm vs sm

; MASK1-LABEL: load_fence_mask:
; A literal mask of 1 waits on k only.
; MASK1: load_v_flat_b32
; MASK1-NEXT: check k

; SITE-LABEL: load_fence_mask:
; The site mask names the fenced operation's own class: a flat load is vm, and the
; point of the mode is that waiting on the other three is unnecessary.
; SITE: load_v_flat_b32
; SITE-NEXT: check vm

declare void @llvm.lggpu.barrier()

; A raw barrier rendezvouses waves, not their writes: the default split-class
; scoreboard must drain pending stores before `barrier`.
; SPLIT-LABEL: store_before_raw_barrier:
; SPLIT: store_v_flat_b32
; SPLIT: check vs sm
; SPLIT-NEXT: barrier
define void @store_before_raw_barrier(ptr %p, i32 %v) {
  store i32 %v, ptr %p, align 4
  call void @llvm.lggpu.barrier()
  ret void
}
