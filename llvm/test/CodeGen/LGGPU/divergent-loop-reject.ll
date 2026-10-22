; RUN: not llc -mtriple=lggpu -mcpu=lg200 -lggpu-opencl-native -lggpu-opencl-kernarg-base=0x700010800 < %s 2>&1 | FileCheck %s
; CHECK: LGGPU OpenCL divergent control flow is not implemented
declare i64 @_Z13get_global_idj(i32)
define spir_kernel void @uniform_loop(ptr addrspace(1) %out, i32 %count) {
entry:
  %id64 = call i64 @_Z13get_global_idj(i32 0)
  %bound = trunc i64 %id64 to i32
  br label %test
test:
  %i = phi i32 [0, %entry], [%next, %body]
  %value = phi i32 [1, %entry], [%mixed, %body]
  %more = icmp ult i32 %i, %bound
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
