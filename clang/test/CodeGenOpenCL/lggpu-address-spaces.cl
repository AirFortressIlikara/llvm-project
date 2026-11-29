// REQUIRES: lggpu-registered-target

// RUN: %clang_cc1 -triple lggpu-unknown-unknown -cl-std=CL3.0 \
// RUN:   -finclude-default-header -emit-llvm -o - %s | FileCheck %s

// A kernel compiled straight for this triple has to put its __global pointers
// in address space 1, because that is the space the backend selects for: the
// OpenCL lowering treats address space 1 as global memory and LGGPULowerSMAtomics
// only expands a compare-swap in address space 1 or 3.
//
// Without an AddrSpaceMap every OpenCL qualifier collapses onto address space 0,
// and the kernel then produces pointers the backend treats as private.  That
// compiles without a diagnostic and misbehaves at run time, so the two spaces
// this target does implement are pinned here rather than left to a comment.
//
// The kernel_arg_addr_space metadata is the compiler's own statement of which
// space each argument is in, so it is the direct witness for __global.

// CHECK: define {{.*}}@add(ptr addrspace(1) {{.*}}%out, ptr addrspace(1) {{.*}}%in)
// CHECK-SAME: !kernel_arg_addr_space [[GLOBAL:![0-9]+]]

// __local is address space 3, both on the argument and at the access.
// CHECK: define {{.*}}@localp(ptr addrspace(1) {{.*}}%out, ptr addrspace(3) {{.*}}%scratch)
// CHECK-SAME: !kernel_arg_addr_space [[GLOBALLOCAL:![0-9]+]]
// CHECK: store i32 {{.*}}, ptr addrspace(3)

// CHECK-DAG: [[GLOBAL]] = !{i32 1, i32 1}
// CHECK-DAG: [[GLOBALLOCAL]] = !{i32 1, i32 3}

__kernel void add(__global int *out, __global int *in) {
  out[0] = in[0] + 1;
}

__kernel void localp(__global int *out, __local int *scratch) {
  scratch[0] = out[1];
  out[0] = scratch[0];
}
