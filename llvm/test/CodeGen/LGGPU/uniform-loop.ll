; RUN: llc -mtriple=lggpu -mcpu=lg200 -lggpu-opencl-native -lggpu-opencl-kernarg-base=0x700010800 -verify-machineinstrs < %s | FileCheck %s
; Loop PHIs need LLVM's cycle-aware analysis. The count and counter remain
; uniform even though a separate accumulator may vary between work-items.
define spir_kernel void @uniform_loop(ptr addrspace(1) %out, i32 %count) {
; CHECK-LABEL: uniform_loop:
; CHECK: LBB
; CHECK: czb
; CHECK: b LBB
; CHECK: exit
entry:
  br label %test
test:
  %i = phi i32 [0, %entry], [%next, %body]
  %value = phi i32 [1, %entry], [%mixed, %body]
  %more = icmp ult i32 %i, %count
  br i1 %more, label %body, label %done
body:
  %product = mul i32 %value, 1664525
  %mixed = add i32 %product, 1013904223
  %next = add i32 %i, 1
  br label %test
done:
  store i32 %value, ptr addrspace(1) %out
  ret void
}
