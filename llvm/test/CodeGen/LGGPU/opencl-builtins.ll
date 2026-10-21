; RUN: llc -mtriple=lggpu -lggpu-opencl-one-group -verify-machineinstrs < %s | FileCheck %s
; REQUIRES: lggpu-registered-target
; The option is an execution ABI contract, enforced by the native runtime.
declare spir_func i64 @_Z13get_global_idj(i32)
declare spir_func i64 @_Z12get_local_idj(i32)
declare spir_func i64 @_Z12get_group_idj(i32)
declare spir_func i32 @_Z12get_work_dimv()

; CHECK-LABEL: indices:
; CHECK: v_threadid_u32 p0,
; CHECK: store_v_flat_b32
; CHECK: exit
define spir_kernel void @indices(ptr addrspace(1) %out) {
  %id = call spir_func i64 @_Z13get_global_idj(i32 0)
  %value = trunc i64 %id to i32
  %address = getelementptr i32, ptr addrspace(1) %out, i64 %id
  store i32 %value, ptr addrspace(1) %address
  ret void
}

; CHECK-LABEL: other_dimensions:
; CHECK-NOT: v_threadid
; CHECK: store_v_flat_b32
; CHECK: exit
define spir_kernel void @other_dimensions(ptr addrspace(1) %out) {
  %y = call spir_func i64 @_Z12get_local_idj(i32 1)
  %g = call spir_func i64 @_Z12get_group_idj(i32 0)
  %sum = add i64 %y, %g
  %value = trunc i64 %sum to i32
  store i32 %value, ptr addrspace(1) %out
  ret void
}

; CHECK-LABEL: dimensions:
; CHECK: v_mov_imm_b32 p0, {{v[0-9]+}}, 0x00000001
; CHECK: store_v_flat_b32
define spir_kernel void @dimensions(ptr addrspace(1) %out) {
  %dim = call spir_func i32 @_Z12get_work_dimv()
  store i32 %dim, ptr addrspace(1) %out
  ret void
}
