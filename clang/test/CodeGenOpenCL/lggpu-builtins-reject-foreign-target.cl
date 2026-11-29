// REQUIRES: lggpu-registered-target

// RUN: not %clang_cc1 -triple x86_64-unknown-linux-gnu -cl-std=CL3.0 \
// RUN:   -emit-llvm -o - %s 2>&1 | FileCheck %s

// The LG200 tensor-unit builtins are target builtins (BuiltinsLGGPU.td), so a
// compile for a target whose TargetInfo does not attach that table must report
// them as unknown.
//
// Before they were attached to a TargetInfo they were ordinary global builtins:
// any target accepted them and emitted llvm.lggpu.* intrinsics into a module
// that another backend then had to compile.  This file is the x86 half of that
// check; lggpu-builtins-gated.cl covers the two triples that do accept them.
//
// The body uses no OpenCL types on purpose, so that this diagnostic is the
// first one reported and cannot be masked by a missing int4 typedef.

// CHECK: error: use of undeclared identifier '__builtin_lggpu_mma_323216_u8_u8_acc_win'
// CHECK-NOT: warning

__kernel void k(__global int *out) {
  out[0] = __builtin_lggpu_mma_323216_u8_u8_acc_win(1, 2);
}
