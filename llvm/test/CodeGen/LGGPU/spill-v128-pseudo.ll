; RUN: llc -lggpu-max-vgprs=256 -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs \
; RUN:     -lggpu-allow-dynamic-mma-window -lggpu-opencl-native \
; RUN:     -lggpu-opencl-kernarg-base=0x700010800 \
; RUN:     -lggpu-opencl-private-base=0x770000000 < %s -o - | FileCheck %s
;
; The only 16-byte register class in this backend is the MMA operand tuple, and a
; tuple spill used to be two sub-register definitions of the same virtual
; register.  The spiller records only the last instruction it inserts per spill,
; so the first half was missing from LiveIntervals: the machine verifier reported
; "No live segment at use/def", and the allocator, unable to see those registers
; as live, put address temporaries on top of them (D45, journal section 20).  Each
; direction is one pseudo expanded after allocation now.
;
; Forty fragments are loaded from volatile addresses -- volatile keeps the loads
; from being folded, sunk or rematerialised, which is what makes the tuples stay
; live -- and then consumed twenty accumulate calls against four reserved
; accumulator windows.  MMA323Input offers thirty-one 4-aligned quads once V0 and
; the V64..V191 windows are reserved, so forty simultaneously live fragments do
; not fit and the allocator has to spill, which is the path this file exists to
; exercise.  Keep the fragment count above that capacity: at sixteen it fit the
; class and the file silently stopped testing the spill path.
declare i32 @llvm.lggpu.mma.323216.i8.i8.acc.win(<4 x i32>, <4 x i32>)
declare i32 @llvm.lggpu.mma.323216.i8.i8.acc.win2(<4 x i32>, <4 x i32>)
declare i32 @llvm.lggpu.mma.323216.i8.i8.acc.win3(<4 x i32>, <4 x i32>)
declare i32 @llvm.lggpu.mma.323216.i8.i8.acc.win4(<4 x i32>, <4 x i32>)
declare i32 @llvm.lggpu.workitem.id()

; This kernel needs more than 128 VGPRs, above the bound the image contract
; allows (LGGPUAsmPrinter refuses anything above it by default).  It is here for
; the spiller, not to produce a loadable image, so the bound is raised explicitly.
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
  %p16 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v16 = load volatile <4 x i32>, ptr addrspace(1) %p16, align 16
  %p17 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v17 = load volatile <4 x i32>, ptr addrspace(1) %p17, align 16
  %p18 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v18 = load volatile <4 x i32>, ptr addrspace(1) %p18, align 16
  %p19 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v19 = load volatile <4 x i32>, ptr addrspace(1) %p19, align 16
  %p20 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v20 = load volatile <4 x i32>, ptr addrspace(1) %p20, align 16
  %p21 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v21 = load volatile <4 x i32>, ptr addrspace(1) %p21, align 16
  %p22 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v22 = load volatile <4 x i32>, ptr addrspace(1) %p22, align 16
  %p23 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v23 = load volatile <4 x i32>, ptr addrspace(1) %p23, align 16
  %p24 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v24 = load volatile <4 x i32>, ptr addrspace(1) %p24, align 16
  %p25 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v25 = load volatile <4 x i32>, ptr addrspace(1) %p25, align 16
  %p26 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v26 = load volatile <4 x i32>, ptr addrspace(1) %p26, align 16
  %p27 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v27 = load volatile <4 x i32>, ptr addrspace(1) %p27, align 16
  %p28 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v28 = load volatile <4 x i32>, ptr addrspace(1) %p28, align 16
  %p29 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v29 = load volatile <4 x i32>, ptr addrspace(1) %p29, align 16
  %p30 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v30 = load volatile <4 x i32>, ptr addrspace(1) %p30, align 16
  %p31 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v31 = load volatile <4 x i32>, ptr addrspace(1) %p31, align 16
  %p32 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v32 = load volatile <4 x i32>, ptr addrspace(1) %p32, align 16
  %p33 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v33 = load volatile <4 x i32>, ptr addrspace(1) %p33, align 16
  %p34 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v34 = load volatile <4 x i32>, ptr addrspace(1) %p34, align 16
  %p35 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v35 = load volatile <4 x i32>, ptr addrspace(1) %p35, align 16
  %p36 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v36 = load volatile <4 x i32>, ptr addrspace(1) %p36, align 16
  %p37 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v37 = load volatile <4 x i32>, ptr addrspace(1) %p37, align 16
  %p38 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v38 = load volatile <4 x i32>, ptr addrspace(1) %p38, align 16
  %p39 = getelementptr <4 x i32>, ptr addrspace(1) %in, i64 %i
  %v39 = load volatile <4 x i32>, ptr addrspace(1) %p39, align 16
  %r0 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win(<4 x i32> %v0, <4 x i32> %v1)
  %r1 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win2(<4 x i32> %v2, <4 x i32> %v3)
  %r2 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win3(<4 x i32> %v4, <4 x i32> %v5)
  %r3 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win4(<4 x i32> %v6, <4 x i32> %v7)
  %r4 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win(<4 x i32> %v8, <4 x i32> %v9)
  %r5 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win2(<4 x i32> %v10, <4 x i32> %v11)
  %r6 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win3(<4 x i32> %v12, <4 x i32> %v13)
  %r7 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win4(<4 x i32> %v14, <4 x i32> %v15)
  %r8 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win(<4 x i32> %v16, <4 x i32> %v17)
  %r9 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win2(<4 x i32> %v18, <4 x i32> %v19)
  %r10 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win3(<4 x i32> %v20, <4 x i32> %v21)
  %r11 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win4(<4 x i32> %v22, <4 x i32> %v23)
  %r12 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win(<4 x i32> %v24, <4 x i32> %v25)
  %r13 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win2(<4 x i32> %v26, <4 x i32> %v27)
  %r14 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win3(<4 x i32> %v28, <4 x i32> %v29)
  %r15 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win4(<4 x i32> %v30, <4 x i32> %v31)
  %r16 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win(<4 x i32> %v32, <4 x i32> %v33)
  %r17 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win2(<4 x i32> %v34, <4 x i32> %v35)
  %r18 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win3(<4 x i32> %v36, <4 x i32> %v37)
  %r19 = call i32 @llvm.lggpu.mma.323216.i8.i8.acc.win4(<4 x i32> %v38, <4 x i32> %v39)
  %s0 = add i32 %r0, %r1
  %s1 = add i32 %r2, %r3
  %s2 = add i32 %r4, %r5
  %s3 = add i32 %r6, %r7
  %s4 = add i32 %r8, %r9
  %s5 = add i32 %r10, %r11
  %s6 = add i32 %r12, %r13
  %s7 = add i32 %r14, %r15
  %s8 = add i32 %r16, %r17
  %s9 = add i32 %r18, %r19
  %s10 = add i32 %s0, %s1
  %s11 = add i32 %s2, %s3
  %s12 = add i32 %s4, %s5
  %s13 = add i32 %s6, %s7
  %s14 = add i32 %s8, %s9
  %s15 = add i32 %s10, %s11
  %s16 = add i32 %s12, %s13
  %s17 = add i32 %s14, %s15
  %s18 = add i32 %s16, %s17
  store i32 %s18, ptr addrspace(1) %out, align 4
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
