; RUN: llc -mtriple=lggpu -mcpu=lg200 -lggpu-opencl-native -verify-machineinstrs < %s | FileCheck %s
; The software bridge supplies v120-v126. The selected function must consume
; the actual live-in words rather than allocating over them or folding to zero.
;
; The geometry lowering only rewrites kernel entry points -- LGGPUOpenCLLowering
; returns early for every other calling convention -- so this function has to be
; a spir_kernel.  As a plain function the builtin calls survive the pass and
; SelectionDAG's generic call lowering aborts with an UNREACHABLE at
; TargetLowering::LowerCallTo.
declare i64 @_Z13get_global_idj(i32)
declare i64 @_Z14get_local_sizej(i32)
declare i64 @_Z15get_global_sizej(i32)
declare i64 @_Z14get_num_groupsj(i32)

define spir_kernel void @native_geometry(ptr addrspace(1) %out) {
; CHECK-LABEL: native_geometry:
; CHECK-DAG: v120
; CHECK-DAG: v121
; CHECK-DAG: v122
; CHECK-DAG: v123
; CHECK-DAG: v124
; CHECK-DAG: v125
; CHECK-DAG: v126
; CHECK: exit
  %id = call i64 @_Z13get_global_idj(i32 0)
  %local = call i64 @_Z14get_local_sizej(i32 0)
  %global = call i64 @_Z15get_global_sizej(i32 0)
  %groups = call i64 @_Z14get_num_groupsj(i32 0)
  %a = xor i64 %id, %local
  %b = xor i64 %global, %groups
  %result = xor i64 %a, %b
  store i64 %result, ptr addrspace(1) %out, align 8
  ret void
}
