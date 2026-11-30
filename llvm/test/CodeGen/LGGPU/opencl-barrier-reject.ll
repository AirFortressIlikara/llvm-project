; RUN: not llc -mtriple=lggpu < %s 2>&1 | FileCheck %s
; Without the single-wave execution contract CHECK alone is insufficient.
; CHECK: OpenCL barrier requires the native single-wave ABI
declare void @llvm.lggpu.opencl.barrier()
define void @ordinary() {
  call void @llvm.lggpu.opencl.barrier()
  ret void
}
