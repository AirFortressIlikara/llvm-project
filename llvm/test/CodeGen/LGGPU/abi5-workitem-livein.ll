; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs -lggpu-opencl-native \
; RUN:     -lggpu-opencl-kernarg-base=0x700010800 \
; RUN:     -lggpu-opencl-private-base=0x770000000 \
; RUN:     -lggpu-opencl-workspace-base=0x700011000 < %s -o /dev/null
; A native kernel reads the dispatch-preloaded lane id and runs a loop.  ISel
; lowers the lane id to a copy from v0 and declares v0 live-in on every block
; (D38: the machine scheduler may sink that copy into another block), but the
; loop (and the group loop an ABI-5 kernel gets on top of it) gives the
; function more than one block, and a live-in of an allocatable register on a
; non-entry block is a machine-verifier error.  Unless v0 is reserved, every
; `--abi 5` kernel aborts with
;   *** Bad machine code: MBB has allocatable live-in ... ***
;   - basic block: %bb.1 groups.head / p. register: $v0
; which is what stopped all ABI-5 image builds.
declare i32 @llvm.lggpu.workitem.id() readnone nounwind

define spir_kernel void @lane_loop(ptr addrspace(1) %out, i32 %n) {
entry:
  %lane = call i32 @llvm.lggpu.workitem.id()
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  %acc = phi i32 [ %lane, %entry ], [ %sum, %loop ]
  %sum = add i32 %acc, %i
  %next = add i32 %i, 1
  %more = icmp ult i32 %next, %n
  br i1 %more, label %loop, label %exit
exit:
  store i32 %sum, ptr addrspace(1) %out, align 4
  ret void
}
