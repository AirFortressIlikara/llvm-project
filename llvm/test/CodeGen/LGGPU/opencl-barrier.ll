; RUN: llc -mtriple=lggpu < %s | FileCheck %s
; With a single wave and uniform control, CHECK supplies the required memory
; completion between phases. Keep the raw ISA barrier a separate operation.
declare void @llvm.lggpu.opencl.barrier()
define void @exchange(ptr addrspace(1) %p, i32 %a, i32 %b) #0 {
; CHECK-LABEL: exchange:
; CHECK: store_v_flat_b32
; CHECK-NEXT: check k vm vs sm
; CHECK: store_v_flat_b32
  store i32 %a, ptr addrspace(1) %p, align 4
  call void @llvm.lggpu.opencl.barrier()
  store i32 %b, ptr addrspace(1) %p, align 4
  ret void
}
attributes #0 = { "lggpu-opencl-kernarg-base"="30064838656" }
