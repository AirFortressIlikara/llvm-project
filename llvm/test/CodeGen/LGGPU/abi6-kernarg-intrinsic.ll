; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs -lggpu-opencl-native \
; RUN:     -lggpu-opencl-kernarg-dynamic -lggpu-opencl-kernarg-offset=0x800 \
; RUN:     -lggpu-opencl-geometry-offset=0x28 -lggpu-opencl-kernarg-intrinsic \
; RUN:     -lggpu-scalar-kernarg=true \
; RUN:     < %s -o - | FileCheck %s
;
; ABI 6 keeps -lggpu-opencl-kernarg-intrinsic on, and the branch that honours it
; used to require a non-zero -lggpu-opencl-kernarg-base -- which ABI 6 never has,
; so the flag was dead code there and every argument read fell back to the lazy
; per-use load.  That shape cost the MMA family 148 four-word tuple spills; this
; test fails if the flag goes dead again, because then no 0x800 offset reaches
; the assembly at all (the lazy path had the same missing-offset defect) and the
; reads sit inside the loop instead of the entry block.
;
; Two things must hold together:
;   1. the record's base is s6:s7 plus KernargOffset (0x800 for the first
;      argument, 0x808 for the second, i.e. the naturally aligned record);
;   2. the reads happen before the first block label, i.e. once per dispatch,
;      not once per loop iteration.
declare i32 @llvm.lggpu.opencl.geometry(i32 immarg)

define spir_kernel void @abi6_kernarg_intrinsic(ptr addrspace(1) %out, i32 %n, i32 %m) {
entry:
  %g = call i32 @llvm.lggpu.opencl.geometry(i32 12)
  %limit = and i32 %g, 7
  br label %body

body:
  %i = phi i32 [ 0, %entry ], [ %next, %body ]
  store i32 %g, ptr addrspace(1) %out, align 4
  %slot = getelementptr i32, ptr addrspace(1) %out, i32 %i
  store i32 %n, ptr addrspace(1) %slot, align 4
  store i32 %m, ptr addrspace(1) %slot, align 4
  %next = add i32 %i, 1
  %done = icmp eq i32 %next, %limit
  br i1 %done, label %exit, label %body

exit:
  ret void
}

; The page base is the preloaded scalar pair, never a baked address.
; CHECK-NOT: 0x00010800
; CHECK-NOT: 0x700010800
; CHECK: v_mov_b32 {{.*}}, s6
; CHECK: v_mov_b32 {{.*}}, s7
; The record offsets, before any block label (order may vary with scheduling):
; CHECK-DAG: s_mov_imm_b32 (scc) {{.*}}, 0x00000800
; CHECK-DAG: load_s_flat_w2
; CHECK-DAG: s_mov_imm_b32 (scc) {{.*}}, 0x00000808
; CHECK-DAG: s_mov_imm_b32 (scc) {{.*}}, 0x0000080c
; CHECK-DAG: load_s_flat_w1
; CHECK: LBB
; The loop must not re-read the record.
; CHECK-NOT: 0x00000800
; CHECK-NOT: 0x00000808
