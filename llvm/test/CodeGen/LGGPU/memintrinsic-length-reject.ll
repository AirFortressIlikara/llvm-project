; Memory intrinsics in the 9..64 byte range must be refused by name.
;
; SelectionDAG lowers a constant-length memory intrinsic by expanding it to
; load/store pairs while it fits the per-store limit (default eight stores), and
; by expanding it to a loop once it is clearly too big.  In between there is
; neither form, so it falls back to a libc call.  That fallback cannot work here:
; LGGPU memory lives in address space 1, and SelectionDAG aborts before
; consulting any target hook --
;   checkAddrSpaceIsValidForLibcall: cannot lower memory intrinsic in address
;   space 1
; -- so the copy length alone decided between a compiling kernel and an abort
; with a stack dump and no statement of what was wrong with the source.
;
; The three ranges are measured, not guessed:
;     <= 8 bytes  load/store pairs, compiles       (memintrinsic-length.ll)
;      9..64      no form, aborts
;    >= 65 bytes  loop, compiles                   (memintrinsic-long.ll)
;
; The refusal therefore covers exactly the aborts, in IR, where the length is
; still visible.
;
; RUN: split-file %s %t
; RUN: not llc -mtriple=lggpu < %t/copy9.ll -o - 2>&1 | FileCheck %s --check-prefix=BAD
; RUN: not llc -mtriple=lggpu < %t/copy64.ll -o - 2>&1 | FileCheck %s --check-prefix=BAD
; RUN: not llc -mtriple=lggpu < %t/set9.ll -o - 2>&1 | FileCheck %s --check-prefix=BAD
; RUN: llc -mtriple=lggpu -verify-machineinstrs < %t/copy65.ll -o - | FileCheck %s --check-prefix=LOOP
; RUN: llc -mtriple=lggpu -verify-machineinstrs < %t/copy256.ll -o - | FileCheck %s --check-prefix=LOOP

; BAD: phase 2 has no lowering for a memory intrinsic of this length
; BAD-NOT: cannot lower memory intrinsic in address space
; BAD-NOT: UNREACHABLE

; The long form must stay compiling: it is a real loop (one byte load/store per
; iteration with a 64-bit trip count), not an unrolled byte stream.
; LOOP-LABEL: copy:
; LOOP: LBB0_1:
; LOOP-DAG: load_v_flat_u8
; LOOP-DAG: store_v_flat_b8
; LOOP-DAG: v_cmp_ge_u64
; LOOP: czb
; LOOP: exit

;--- copy9.ll
declare void @llvm.memcpy.p1.p1.i64(ptr addrspace(1), ptr addrspace(1), i64, i1)
define void @copy9(ptr addrspace(1) %d, ptr addrspace(1) %s) {
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) %d, ptr addrspace(1) %s, i64 9, i1 false)
  ret void
}
;--- copy64.ll
declare void @llvm.memcpy.p1.p1.i64(ptr addrspace(1), ptr addrspace(1), i64, i1)
define void @copy64(ptr addrspace(1) %d, ptr addrspace(1) %s) {
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) %d, ptr addrspace(1) %s, i64 64, i1 false)
  ret void
}
;--- set9.ll
declare void @llvm.memset.p1.i64(ptr addrspace(1), i8, i64, i1)
define void @set9(ptr addrspace(1) %d) {
  call void @llvm.memset.p1.i64(ptr addrspace(1) %d, i8 0, i64 9, i1 false)
  ret void
}
;--- copy65.ll
declare void @llvm.memcpy.p1.p1.i64(ptr addrspace(1), ptr addrspace(1), i64, i1)
define void @copy(ptr addrspace(1) %d, ptr addrspace(1) %s) {
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) %d, ptr addrspace(1) %s, i64 65, i1 false)
  ret void
}
;--- copy256.ll
declare void @llvm.memcpy.p1.p1.i64(ptr addrspace(1), ptr addrspace(1), i64, i1)
define void @copy(ptr addrspace(1) %d, ptr addrspace(1) %s) {
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) %d, ptr addrspace(1) %s, i64 256, i1 false)
  ret void
}
