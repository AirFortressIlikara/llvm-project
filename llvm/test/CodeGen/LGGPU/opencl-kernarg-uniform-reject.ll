; RUN: not llc -mtriple=lggpu -mcpu=lg200 -lggpu-opencl-native -lggpu-opencl-kernarg-base=0x700010800 < %s 2>&1 | FileCheck %s
; Only the argument record is uniform.  A load *through* a pointer argument
; touches per-work-item memory, so a branch on it is genuinely divergent and
; must keep failing loudly.  The !lggpu.uniform tag marks the lowered argument
; read, not the pointer's target.
; CHECK: LGGPU OpenCL divergent control flow is not implemented
define spir_kernel void @per_lane_load(ptr addrspace(1) %p) {
  %v = load i32, ptr addrspace(1) %p, align 4
  %c = icmp ne i32 %v, 0
  br i1 %c, label %set, label %clear
set:
  store i32 1, ptr addrspace(1) %p, align 4
  br label %clear
clear:
  ret void
}
