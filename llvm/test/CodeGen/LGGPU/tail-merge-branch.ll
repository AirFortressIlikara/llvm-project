; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs < %s -o - | FileCheck %s
;
; Identical conditional-branch tails trigger BranchFolder::TryTailMergeBlocks,
; which calls TargetInstrInfo::insertBranch for unconditional `b <label>`
; replacements.  Previously LGGPU hit unreachable ("Target didn't implement
; TargetInstrInfo::insertBranch!").

; CHECK-LABEL: tail_merge_diamond:
; CHECK: b LBB0_
define spir_kernel void @tail_merge_diamond(ptr addrspace(1) %in, ptr addrspace(1) %out) {
entry:
  %a0 = load volatile i32, ptr addrspace(1) %in, align 4
  %p1 = getelementptr i32, ptr addrspace(1) %in, i64 1
  %a1 = load volatile i32, ptr addrspace(1) %p1, align 4
  %p2 = getelementptr i32, ptr addrspace(1) %in, i64 2
  %a2 = load volatile i32, ptr addrspace(1) %p2, align 4
  %p3 = getelementptr i32, ptr addrspace(1) %in, i64 3
  %a3 = load volatile i32, ptr addrspace(1) %p3, align 4
  %p4 = getelementptr i32, ptr addrspace(1) %in, i64 4
  %a4 = load volatile i32, ptr addrspace(1) %p4, align 4
  %c0 = icmp slt i32 %a0, %a1
  %c1 = icmp slt i32 %a1, %a2
  %c2 = icmp slt i32 %a2, %a3
  %c3 = icmp slt i32 %a3, %a4
  br i1 %c0, label %t0, label %f0

t0:
  store volatile i32 %a0, ptr addrspace(1) %out, align 4
  br i1 %c1, label %t1, label %f1

f0:
  store volatile i32 %a1, ptr addrspace(1) %out, align 4
  br i1 %c1, label %t1, label %f1

t1:
  store volatile i32 %a2, ptr addrspace(1) %out, align 4
  br i1 %c2, label %t2, label %f2

f1:
  store volatile i32 %a3, ptr addrspace(1) %out, align 4
  br i1 %c2, label %t2, label %f2

t2:
  store volatile i32 %a4, ptr addrspace(1) %out, align 4
  br i1 %c3, label %t3, label %f3

f2:
  %v0 = select i1 %c0, i32 %a0, i32 %a4
  store volatile i32 %v0, ptr addrspace(1) %out, align 4
  br i1 %c3, label %t3, label %f3

t3:
  %v1 = select i1 %c1, i32 %a1, i32 %a2
  store volatile i32 %v1, ptr addrspace(1) %out, align 4
  ret void

f3:
  %v3 = select i1 %c0, i32 %a2, i32 %a3
  store volatile i32 %v3, ptr addrspace(1) %out, align 4
  ret void
}
