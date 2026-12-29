; RUN: llc -mtriple=lggpu < %s | FileCheck %s --check-prefix=LATE
; RUN: llc -mtriple=lggpu -lggpu-late-store-fence=0 < %s | FileCheck %s --check-prefix=EARLY
; With a single wave and uniform control, the OpenCL barrier lowers to the
; memory-completion CHECK that separates the two phases; the raw ISA barrier is
; a different intrinsic (llvm.lggpu.barrier).  This test pins the drain.
;
; Default late-store-fence and global-store elision: global buffer stores
; (address space 1) rely on the explicit CHECK emitted by opencl.barrier() and
; the dispatch completion boundary rather than emitting a redundant CHECK after
; every store.
declare void @llvm.lggpu.opencl.barrier()
define void @exchange(ptr addrspace(1) %p, i32 %a, i32 %b) #0 {
; LATE-LABEL: exchange:
; LATE: check k vm vs sm
; LATE: store_v_flat_b32
; LATE: store_v_flat_b32
; LATE: exit
; EARLY-LABEL: exchange:
; EARLY: check k vm vs sm
; EARLY: store_v_flat_b32
; EARLY: store_v_flat_b32
; EARLY: exit
  store i32 %a, ptr addrspace(1) %p, align 4
  call void @llvm.lggpu.opencl.barrier()
  store i32 %b, ptr addrspace(1) %p, align 4
  ret void
}
attributes #0 = { "lggpu-opencl-kernarg-base"="30064838656" }
