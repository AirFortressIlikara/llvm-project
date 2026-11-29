; Memory intrinsics whose length fits the inline limit expand to load/store
; pairs.  This is the compiling side of memintrinsic-length-reject.ll.
;
; The pairing test is not cosmetic: SelectionDAG only inlines while the copy fits
; the per-store limit, and the fallback for anything larger is a libc call that
; cannot exist in address space 1.  See the reject test for that failure and its
; measured 8-byte boundary.
;
; RUN: llc -mtriple=lggpu -verify-machineinstrs < %s -o - | FileCheck %s

declare void @llvm.memcpy.p1.p1.i64(ptr addrspace(1), ptr addrspace(1), i64, i1)
declare void @llvm.memset.p1.i64(ptr addrspace(1), i8, i64, i1)

define void @copy8(ptr addrspace(1) %d, ptr addrspace(1) %s) {
; CHECK-LABEL: copy8:
; CHECK: load_v_flat
; CHECK: store_v_flat
; CHECK: exit
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) %d, ptr addrspace(1) %s, i64 8, i1 false)
  ret void
}

define void @copy1(ptr addrspace(1) %d, ptr addrspace(1) %s) {
; CHECK-LABEL: copy1:
; CHECK: load_v_flat
; CHECK: store_v_flat
; CHECK: exit
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) %d, ptr addrspace(1) %s, i64 1, i1 false)
  ret void
}

define void @set8(ptr addrspace(1) %d) {
; CHECK-LABEL: set8:
; CHECK: store_v_flat
; CHECK: exit
  call void @llvm.memset.p1.i64(ptr addrspace(1) %d, i8 0, i64 8, i1 false)
  ret void
}
