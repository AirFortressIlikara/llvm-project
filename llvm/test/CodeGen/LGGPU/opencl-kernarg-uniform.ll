; RUN: llc -mtriple=lggpu -mcpu=lg200 -lggpu-opencl-native -lggpu-opencl-kernarg-base=0x700010800 -verify-machineinstrs < %s | FileCheck %s
; A branch on a kernel argument is wave-uniform by ABI: the launcher hands the
; whole group one argument record.  The lowered reads carry !lggpu.uniform, so
; the uniformity admission pass must not classify them as ordinary loads (a load
; may observe another lane's write) and reject the branch.  Before that tag
; existed, every one of these kernels aborted with
; "LGGPU OpenCL divergent control flow is not implemented".

; Scalar argument: `if (n < 5)`.
define spir_kernel void @scalar_argument(ptr addrspace(1) %out, i32 %n) {
; CHECK-LABEL: scalar_argument:
; CHECK: v_cmp
; CHECK: czb
  %c = icmp ult i32 %n, 5
  br i1 %c, label %do, label %skip
do:
  store i32 %n, ptr addrspace(1) %out
  br label %skip
skip:
  ret void
}

; By-value struct argument: a branch on one of its fields.  The field load goes
; through a GEP off the record address and is still an argument read.
%S = type { i32, i32 }
define spir_kernel void @byval_field(ptr addrspace(1) %out, ptr byval(%S) align 8 %s) {
; CHECK-LABEL: byval_field:
; CHECK: v_cmp
; CHECK: czb
  %f = getelementptr %S, ptr %s, i32 0, i32 0
  %v = load i32, ptr %f
  %c = icmp ult i32 %v, 5
  br i1 %c, label %do, label %skip
do:
  store i32 %v, ptr addrspace(1) %out
  br label %skip
skip:
  ret void
}
