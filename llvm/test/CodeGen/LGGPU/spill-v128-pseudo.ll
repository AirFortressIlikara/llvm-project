; RUN: llc -lggpu-max-vgprs=256 -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs \
; RUN:     -lggpu-allow-dynamic-mma-window -lggpu-opencl-native \
; RUN:     -lggpu-opencl-kernarg-base=0x700010800 \
; RUN:     -lggpu-opencl-private-base=0x770000000 < %s -o - | FileCheck %s
; RUN: llc -mtriple=lggpu -mcpu=lg200 -lggpu-occupancy=1 -verify-machineinstrs \
; RUN:     -lggpu-allow-dynamic-mma-window -lggpu-opencl-native \
; RUN:     -lggpu-opencl-kernarg-base=0x700010800 \
; RUN:     -lggpu-opencl-private-base=0x770000000 < %s -o /dev/null
; RUN: llc -mtriple=lggpu -mcpu=lg200 -lggpu-machine-sched -verify-machineinstrs \
; RUN:     -lggpu-allow-dynamic-mma-window -lggpu-opencl-native \
; RUN:     -lggpu-opencl-kernarg-base=0x700010800 \
; RUN:     -lggpu-occupancy=1 -lggpu-opencl-private-base=0x770000000 < %s -o /dev/null
; RUN: not llc -mtriple=lggpu -mcpu=lg200 -lggpu-occupancy=4 -verify-machineinstrs \
; RUN:     -lggpu-allow-dynamic-mma-window -lggpu-opencl-native \
; RUN:     -lggpu-opencl-kernarg-base=0x700010800 \
; RUN:     -lggpu-opencl-private-base=0x770000000 < %s -o /dev/null 2>&1 \
; RUN:     | FileCheck %s --check-prefix=OCC4
;
; The only 16-byte register class in this backend is the MMA operand tuple, and a
; tuple spill used to be two sub-register definitions of the same virtual
; register.  The spiller records only the last instruction it inserts per spill,
; so the first half was missing from LiveIntervals: the machine verifier reported
; "No live segment at use/def", and the allocator, unable to see those registers
; as live, put address temporaries on top of them (D45, journal section 20).  Each
; direction is one pseudo expanded after allocation now.
;
; Sixteen fragments are loaded from volatile addresses -- volatile keeps the loads
; from being folded, sunk or rematerialised, which is what makes the tuples stay
; live -- and then consumed sixteen accumulate calls against four reserved
; accumulator windows.  Sixty-four tuple registers have to survive that, so the
; allocator spills them, which is the path this file exists to exercise.
declare i32 @llvm.lggpu.mma.323216.i8.i8.acc.win(<4 x i32>, <4 x i32>)
declare i32 @llvm.lggpu.mma.323216.i8.i8.acc.win2(<4 x i32>, <4 x i32>)
declare i32 @llvm.lggpu.mma.323216.i8.i8.acc.win3(<4 x i32>, <4 x i32>)
declare i32 @llvm.lggpu.mma.323216.i8.i8.acc.win4(<4 x i32>, <4 x i32>)
declare i32 @llvm.lggpu.workitem.id()

; This kernel needs 192 VGPRs, above the 128 the image contract allows
; (LGGPUAsmPrinter refuses anything above it by default).  It is here for the
; spiller, not to produce a loadable image, so the bound is raised explicitly.
define spir_kernel void @spill_v128_mma(ptr addrspace(1) %in, ptr addrspace(1) %out) {
entry:
  %tid = call i32 @llvm.lggpu.workitem.id()
  %i = zext i32 %tid to i64
  %p0 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v0 = load volatile <4 x i32>, ptr addrspace(1) %p0, align 16
  %p1 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v1 = load volatile <4 x i32>, ptr addrspace(1) %p1, align 16
  %p2 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v2 = load volatile <4 x i32>, ptr addrspace(1) %p2, align 16
  %p3 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v3 = load volatile <4 x i32>, ptr addrspace(1) %p3, align 16
  %p4 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v4 = load volatile <4 x i32>, ptr addrspace(1) %p4, align 16
  %p5 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v5 = load volatile <4 x i32>, ptr addrspace(1) %p5, align 16
  %p6 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v6 = load volatile <4 x i32>, ptr addrspace(1) %p6, align 16
  %p7 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v7 = load volatile <4 x i32>, ptr addrspace(1) %p7, align 16
  %p8 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v8 = load volatile <4 x i32>, ptr addrspace(1) %p8, align 16
  %p9 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v9 = load volatile <4 x i32>, ptr addrspace(1) %p9, align 16
  %p10 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v10 = load volatile <4 x i32>, ptr addrspace(1) %p10, align 16
  %p11 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v11 = load volatile <4 x i32>, ptr addrspace(1) %p11, align 16
  %p12 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v12 = load volatile <4 x i32>, ptr addrspace(1) %p12, align 16
  %p13 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v13 = load volatile <4 x i32>, ptr addrspace(1) %p13, align 16
  %p14 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v14 = load volatile <4 x i32>, ptr addrspace(1) %p14, align 16
  %p15 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v15 = load volatile <4 x i32>, ptr addrspace(1) %p15, align 16
  %r0 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win(<4 x i32> %v0, <4 x i32> %v1)
  %r1 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win2(<4 x i32> %v2, <4 x i32> %v3)
  %r2 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win3(<4 x i32> %v4, <4 x i32> %v5)
  %r3 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win4(<4 x i32> %v6, <4 x i32> %v7)
  %r4 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win(<4 x i32> %v8, <4 x i32> %v9)
  %r5 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win2(<4 x i32> %v10, <4 x i32> %v11)
  %r6 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win3(<4 x i32> %v12, <4 x i32> %v13)
  %r7 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win4(<4 x i32> %v14, <4 x i32> %v15)
  %s0 = add i32 %r0, %r1
  %s1 = add i32 %r2, %r3
  %s2 = add i32 %r4, %r5
  %s3 = add i32 %r6, %r7
  %s4 = add i32 %s0, %s1
  %s5 = add i32 %s2, %s3
  %s6 = add i32 %s4, %s5
  store i32 %s6, ptr addrspace(1) %out, align 4
  ret void
}

; Two 64-bit scratch accesses eight bytes apart per direction, the completion
; drain between the write and the read, and the accumulate that consumes the
; reloaded tuple.
; CHECK: store_sm_b64
; CHECK: store_sm_b64
; CHECK: check k vm vs sm
; CHECK: load_sm_b64
; CHECK: load_sm_b64
; CHECK: v_mma_323216
; OCC4: LLVM ERROR: LGGPU: spill_v128_mma needs 192 VGPRs, the occupancy budget allows 64
