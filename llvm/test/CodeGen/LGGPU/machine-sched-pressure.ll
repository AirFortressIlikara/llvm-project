; RUN: env LGGPU_SCHED_STAGE_TRACE=1 llc -mtriple=lggpu -mcpu=lg200 \
; RUN:     -verify-machineinstrs -lggpu-machine-sched=true \
; RUN:     -lggpu-wide-i32-pair-load=false \
; RUN:     -lggpu-opencl-native -lggpu-opencl-kernarg-base=0x700010800 \
; RUN:     -lggpu-opencl-private-base=0x770000000 \
; RUN:     < %s -o /dev/null 2>&1 | FileCheck %s
;
; Regression test for LGGPUScheduleDAGMILive::measurePeak(): previously it read
; ScheduleDAGMILive::getRegPressure() before the base schedule() built the DAG
; for the current region, so the first tracked region reported before=0 and
; later regions reported the *previous* region's peak.

define spir_kernel void @two_regions(ptr addrspace(1) %in, ptr addrspace(1) %out, i32 %n) {
entry:
  %c = icmp sgt i32 %n, 0
  br i1 %c, label %body, label %exit

body:
  %a0 = load i32, ptr addrspace(1) %in, align 4
  %p1 = getelementptr inbounds i32, ptr addrspace(1) %in, i64 1
  %a1 = load i32, ptr addrspace(1) %p1, align 4
  %p2 = getelementptr inbounds i32, ptr addrspace(1) %in, i64 2
  %a2 = load i32, ptr addrspace(1) %p2, align 4
  %p3 = getelementptr inbounds i32, ptr addrspace(1) %in, i64 3
  %a3 = load i32, ptr addrspace(1) %p3, align 4
  %p4 = getelementptr inbounds i32, ptr addrspace(1) %in, i64 4
  %a4 = load i32, ptr addrspace(1) %p4, align 4
  %p5 = getelementptr inbounds i32, ptr addrspace(1) %in, i64 5
  %a5 = load i32, ptr addrspace(1) %p5, align 4
  %p6 = getelementptr inbounds i32, ptr addrspace(1) %in, i64 6
  %a6 = load i32, ptr addrspace(1) %p6, align 4
  %p7 = getelementptr inbounds i32, ptr addrspace(1) %in, i64 7
  %a7 = load i32, ptr addrspace(1) %p7, align 4
  %p8 = getelementptr inbounds i32, ptr addrspace(1) %in, i64 8
  %a8 = load i32, ptr addrspace(1) %p8, align 4
  %p9 = getelementptr inbounds i32, ptr addrspace(1) %in, i64 9
  %a9 = load i32, ptr addrspace(1) %p9, align 4
  %p10 = getelementptr inbounds i32, ptr addrspace(1) %in, i64 10
  %a10 = load i32, ptr addrspace(1) %p10, align 4
  %p11 = getelementptr inbounds i32, ptr addrspace(1) %in, i64 11
  %a11 = load i32, ptr addrspace(1) %p11, align 4
  %p12 = getelementptr inbounds i32, ptr addrspace(1) %in, i64 12
  %a12 = load i32, ptr addrspace(1) %p12, align 4
  %p13 = getelementptr inbounds i32, ptr addrspace(1) %in, i64 13
  %a13 = load i32, ptr addrspace(1) %p13, align 4
  %p14 = getelementptr inbounds i32, ptr addrspace(1) %in, i64 14
  %a14 = load i32, ptr addrspace(1) %p14, align 4
  %p15 = getelementptr inbounds i32, ptr addrspace(1) %in, i64 15
  %a15 = load i32, ptr addrspace(1) %p15, align 4
  %s0 = add i32 %a0, %a1
  %s1 = add i32 %a2, %a3
  %s2 = add i32 %a4, %a5
  %s3 = add i32 %a6, %a7
  %s4 = add i32 %a8, %a9
  %s5 = add i32 %a10, %a11
  %s6 = add i32 %a12, %a13
  %s7 = add i32 %a14, %a15
  %t0 = add i32 %s0, %s1
  %t1 = add i32 %s2, %s3
  %t2 = add i32 %s4, %s5
  %t3 = add i32 %s6, %s7
  %u0 = add i32 %t0, %t1
  %u1 = add i32 %t2, %t3
  %v0 = add i32 %u0, %u1
  store i32 %v0, ptr addrspace(1) %out, align 4
  br label %exit

exit:
  ret void
}

; CHECK: LGGPU stage: saved={{[0-9]+}} before={{[1-9][0-9]*}} after={{[1-9][0-9]*}} chk={{[0-9]+}}->{{[0-9]+}} revert={{[01]}}
