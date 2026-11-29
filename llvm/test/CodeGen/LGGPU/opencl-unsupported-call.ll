; RUN: not llc -mtriple=lggpu -lggpu-opencl-one-group -verify-machineinstrs < %s 2>&1 | FileCheck %s
; REQUIRES: lggpu-registered-target
; CHECK: LGGPU OpenCL call is not implemented: _Z15get_global_sizej
declare spir_func i64 @_Z15get_global_sizej(i32)
define spir_kernel void @unsupported(ptr addrspace(1) %out) {
  %size = call spir_func i64 @_Z15get_global_sizej(i32 0)
  store i64 %size, ptr addrspace(1) %out
  ret void
}
