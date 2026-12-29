; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs < %s -o - | FileCheck %s
;
; PRED only has three allocatable registers (p1..p3).  Spilling PRED into the
; reserved high SGPR bank (S94..S101) avoids bouncing through shared memory
; (no store_sm_b32/load_sm_b32).

define spir_kernel void @spill_pred_to_sgpr(ptr addrspace(1) %in, ptr addrspace(1) %out) {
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
  %t0_c0 = icmp eq i32 %a0, 1
  %t0_c1 = icmp eq i32 %a1, 2
  %t0_c2 = icmp eq i32 %a2, 3
  %t0_c3 = icmp eq i32 %a3, 4
  br label %m1

f0:
  %f0_c0 = icmp eq i32 %a0, 11
  %f0_c1 = icmp eq i32 %a1, 12
  %f0_c2 = icmp eq i32 %a2, 13
  %f0_c3 = icmp eq i32 %a3, 14
  br label %m1

m1:
  %p_c0 = phi i1 [ %t0_c0, %t0 ], [ %f0_c0, %f0 ]
  %p_c1 = phi i1 [ %t0_c1, %t0 ], [ %f0_c1, %f0 ]
  %p_c2 = phi i1 [ %t0_c2, %t0 ], [ %f0_c2, %f0 ]
  %p_c3 = phi i1 [ %t0_c3, %t0 ], [ %f0_c3, %f0 ]
  %b0 = load volatile i32, ptr addrspace(1) %in, align 4
  %v0 = select i1 %p_c0, i32 %b0, i32 1
  %v1 = select i1 %p_c1, i32 %v0, i32 2
  %v2 = select i1 %p_c2, i32 %v1, i32 3
  %v3 = select i1 %p_c3, i32 %v2, i32 4
  store volatile i32 %v3, ptr addrspace(1) %out, align 4
  ret void
}

; CHECK-LABEL: spill_pred_to_sgpr:
; CHECK-NOT: store_sm_b32
; CHECK-NOT: load_sm_b32
; CHECK: s_mov_b32 (scc) s94, p{{[1-3]}}
; CHECK: s_mov_b32 (scc) s95, p{{[1-3]}}
; CHECK: s_mov_b32 (scc) p{{[1-3]}}, s94
; CHECK: s_mov_b32 (scc) p{{[1-3]}}, s95
; CHECK-NOT: store_sm_b32
; CHECK-NOT: load_sm_b32
