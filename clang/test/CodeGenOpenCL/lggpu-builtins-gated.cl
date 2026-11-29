// REQUIRES: lggpu-registered-target

// RUN: %clang_cc1 -triple spir64-unknown-unknown -cl-std=CL3.0 \
// RUN:   -finclude-default-header -emit-llvm -o - %s | FileCheck %s --check-prefix=SPIR64
// RUN: %clang_cc1 -triple lggpu-unknown-unknown -cl-std=CL3.0 \
// RUN:   -finclude-default-header -emit-llvm -o - %s | FileCheck %s --check-prefix=LGGPU

// The LG200 tensor-unit builtins are target builtins: they live in their own
// table (BuiltinsLGGPU.td) and are visible only through a TargetInfo that
// attaches that table.  Two triples do: the backend's own, and spir64, because
// the backend consumes portable SPIR IR rather than a SPIR-V module.

// SPIR64: define {{.*}}@k
// SPIR64: call i32 @llvm.lggpu.mma.323216.u8.u8.acc.win
// LGGPU: define {{.*}}@k
// LGGPU: call i32 @llvm.lggpu.mma.323216.u8.u8.acc.win

__kernel void k(__global int *out) {
  int4 a = (int4)(1, 2, 3, 4);
  int4 b = (int4)(5, 6, 7, 8);
  out[0] = __builtin_lggpu_mma_323216_u8_u8_acc_win(a, b);
}
