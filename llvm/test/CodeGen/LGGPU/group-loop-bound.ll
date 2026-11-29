; RUN: llc -mtriple=lggpu -stop-after=lggpu-native-group-loop -o - < %s 2>&1 | FileCheck %s
; The shader loop must be bounded by the number of work-groups in THIS
; submission (word 84, bits 8..23), not by the API grid (slot 15): rusticl
; splits a large grid into several submissions, and a loop that runs the whole
; grid on the first submission trips the KCD watchdog. Word 84 keeps work_dim
; in its low byte, so the mask has to leave get_work_dim() intact.
declare i32 @llvm.lggpu.opencl.geometry(i32 immarg)
define void @groups(ptr addrspace(1) %out) #0 {
entry:
  %gx = call i32 @llvm.lggpu.opencl.geometry(i32 6)
  %dim = call i32 @llvm.lggpu.opencl.geometry(i32 18)
  %packed = call i32 @llvm.lggpu.opencl.geometry(i32 22)
  %sum = add i32 %gx, %dim
  %sum2 = add i32 %sum, %packed
  store i32 %sum2, ptr addrspace(1) %out, align 4
  ret void
}
attributes #0 = { "lggpu-opencl-geometry-base"="0x700010818" }

; CHECK-LABEL: define void @groups(
; The bound comes from the packed word: (word84 >> 8) & 0xffff, and 0 means one
; group so a launcher that never writes the field keeps working.
; CHECK: groups.geometry = call i32 @llvm.lggpu.opencl.geometry(i32 22)
; CHECK: groups.chunk.shift = lshr i32 %groups.geometry, 8
; CHECK: groups.chunk = and i32 %groups.chunk.shift, 65535
; CHECK: groups.chunk.empty = icmp eq i32 %groups.chunk, 0
; CHECK: groups.count = select i1 %groups.chunk.empty, i32 1, i32 %groups.chunk
; Every other record read is loop invariant, and work_dim stays a byte.
; The get_global_id word is loop invariant too, so it is hoisted here and the
; body only adds it to the loop index.
; CHECK: %gx = call i32 @llvm.lggpu.opencl.geometry(i32 6)
; CHECK: %dim = call i32 @llvm.lggpu.opencl.geometry(i32 18)
; CHECK: groups.workdim = and i32 %dim, 255
; CHECK: br label %groups.head
; CHECK: groups.head:
; CHECK: groups.index = phi i32 [ 0, %groups.entry ], [ %groups.next, %groups.latch ]
; CHECK: br label %entry
; CHECK: groups.latch:
; The step is a PHI even when this kernel has a single body: a kernel whose
; fast path inlines K bodies and whose slow path keeps one reaches the same
; latch with step K or 1, and the latch names both.  Do not expect a literal 1
; here -- the value is folded into the loop only when there is one predecessor.
; CHECK: groups.step = phi i32 [ 1, %entry ]
; CHECK: groups.next = add i32 %groups.index, %groups.step
; CHECK: icmp ult i32 %groups.next, %groups.count
; CHECK: br i1 %0, label %groups.head, label %groups.exit
; CHECK: groups.exit:
; The work-group offset steps by one per iteration inside the body.
; CHECK: entry:
; CHECK: groups.offset = add i32 %gx, %groups.index
