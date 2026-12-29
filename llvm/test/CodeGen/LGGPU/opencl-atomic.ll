; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs -lggpu-flat-fence-split-class=false -lggpu-opencl-native -lggpu-opencl-kernarg-base=0x700010800 -lggpu-opencl-workspace-base=0x700011000 < %s | FileCheck %s
; Experimental native system-scope atomics retain old values, per-lane address
; guards and completion waits. Hardware contention is checked by atomic_global.
declare i32 @llvm.lggpu.thread.id()

; CHECK-LABEL: atomic_native:
; CHECK: atomic_v_flat_add_i32
; CHECK-NEXT: check k vm vs sm
; CHECK: atomic_v_flat_or_b32
; CHECK-NEXT: check k vm vs sm
define spir_kernel void @atomic_native(ptr addrspace(1) %cells,
                                      ptr addrspace(1) %output, i32 %mode) {
entry:
  %tid = call i32 @llvm.lggpu.thread.id()
  %odd = trunc i32 %tid to i1
  %enabled = icmp ne i32 %mode, 0
  %condition = and i1 %enabled, %odd
  br i1 %condition, label %update, label %end
update:
  %a = atomicrmw add ptr addrspace(1) %cells, i32 1 monotonic, align 4
  %b = atomicrmw or ptr addrspace(1) %cells, i32 16 monotonic, align 4
  %result = xor i32 %a, %b
  %address = getelementptr i32, ptr addrspace(1) %output, i32 %tid
  store i32 %result, ptr addrspace(1) %address, align 4
  br label %end
end:
  ret void
}
