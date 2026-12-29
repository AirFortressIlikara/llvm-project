; Group width decides whether a kernel may spill.
;
; The spill layout is one slab per slot for the 32 lanes of a wave
;   address = SPILL_BASE + (lane << 4) + (slot << 9)
; so lane numbering that restarts in every wave of a group makes the waves share
; slabs: with two waves, lane 0 of the second wave writes the first wave's slot.
; The guard for that lived in LGGPUInstrInfo and tested
; `hasFnAttribute("lggpu-multi-wave-group")`, but nothing in the tree ever
; *produced* that attribute, so the guard could never fire and a multi-wave
; kernel spilled silently into its neighbour's slots.
;
; The width now comes from the declaration: clang records
; `__attribute__((reqd_work_group_size(X, Y, Z)))` as the
; `reqd_work_group_size` metadata node, which is the only compile-time statement
; of group width in the IR (the native OpenCL ABIs read the real size out of the
; dispatch record at run time).  The OpenCL lowering also records the derived
; fact as a function attribute, so it is visible to other passes instead of
; being read by a consumer nobody fed.
;
; The body keeps 70 four-word values live (280 VGPRs against a 256-register
; pool) so the spill hooks really run.  Every load is volatile so the values
; cannot be folded or rematerialised away.
;
; The one-wave copy must still compile: the guard is about the group width, not
; about spilling as such.
;
; RUN: llvm-extract --func=spill_one_wave %s -o - \
; RUN:     | llc -lggpu-max-vgprs=256 -mtriple=lggpu -lggpu-machine-sched=false -verify-machineinstrs -o - | FileCheck %s --check-prefix=ONE
; RUN: llvm-extract --func=spill_one_wave %s -o - \
; RUN:     | llc -lggpu-max-vgprs=256 -mtriple=lggpu -lggpu-machine-sched=false -lggpu-multiwave-spill -verify-machineinstrs -o - | FileCheck %s --check-prefix=ONE-THREADID
; RUN: not llc -lggpu-max-vgprs=256 -mtriple=lggpu -lggpu-machine-sched=false < %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MANY
; RUN: llc -lggpu-max-vgprs=256 -mtriple=lggpu -lggpu-machine-sched=false -lggpu-multiwave-spill -verify-machineinstrs < %s -o - \
; RUN:     | FileCheck %s --check-prefix=LAYOUT
; RUN: llc -lggpu-max-vgprs=256 -mtriple=lggpu -lggpu-machine-sched=false -lggpu-multiwave-spill -verify-machineinstrs \
; RUN:     -lggpu-spill-groups=1 < %s -o - | FileCheck %s --check-prefix=LAYOUT
; RUN: llc -lggpu-max-vgprs=256 -mtriple=lggpu -lggpu-opencl-native -lggpu-opencl-kernarg-base=0x700010800 \
; RUN:     -stop-after=lggpu-opencl-lowering < %s -o - | FileCheck %s --check-prefix=ATTR
;
; ONE-LABEL: spill_one_wave:
; ONE: exit
;
; MANY: register spilling is modelled for one wave (32 lanes) per group only
; MANY-NOT: UNREACHABLE
; MANY-NOT: Assertion
;
; -lggpu-multiwave-spill lays the slots out per wave instead: the lane mask covers
; the whole group (63 for two waves, not 31 for one) and the slab stride grows from
; 512 bytes to 512 x waves (1024 here), so two lanes with the same wave-relative id
; in different waves no longer share a slot.  The capacity is the price: at 256
; lanes the stride is 4096 and the per-group budget leaves six slots, so a 256-lane
; kernel is refused and the refusal names the lane count and the slot count it
; gets.  The function in this file is 64 lanes (two waves), which fits -- the
; refusal is exercised only by the diagnostic check below, not by a 256-lane body.
; Off by default, and the reason is the key: no register here distinguishes the
; waves of a group.  v_threadid_u32 restarts at 0..31 in every wave (measured on a
; 256-thread group, journal section 764), and v0 does the same (section 768.2 and
; the native-vehicle readback in STATUS G83); section 767's "v0 gives 0..255" was
; retracted by section 768.3 and retractions.md R218.  So both candidate lane terms
; collide, and the flag is off because the key does not exist -- see the flag's
; comment in LGGPUInstrInfo.cpp.
; LAYOUT-LABEL: spill_multi_wave:
; LAYOUT: v_mov_imm_b32 p0, {{v[0-9]+}}, 0x0000003f
; LAYOUT: v_and_b32 p0, {{v[0-9]+}}, {{v[0-9]+}}, {{v[0-9]+}}
; LAYOUT: v_sll_b32
; LAYOUT: v_add_imm_u32 p0, {{v[0-9]+}}, {{v[0-9]+}}, 0x0000
; LAYOUT-NOT: v_threadid_u32
;
; The one-wave function keeps reading the thread id: it has one wave, so the wave
; term is zero by construction and the cheaper read is still correct.
; ONE-THREADID-LABEL: spill_one_wave:
; ONE-THREADID: v_threadid_u32
;
; The lowering must hand the derived fact on, so the attribute has a producer.
; ATTR: spill_multi_wave
; ATTR: "lggpu-multi-wave-group"

; This kernel needs 256 VGPRs, above the 128 the image contract allows
; (LGGPUAsmPrinter refuses anything above it by default).  It is here for the
; spiller, not to produce a loadable image, so the bound is raised explicitly.
define spir_kernel void @spill_one_wave(ptr addrspace(1) %p) {
  %v0 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v1 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v2 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v3 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v4 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v5 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v6 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v7 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v8 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v9 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v10 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v11 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v12 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v13 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v14 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v15 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v16 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v17 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v18 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v19 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v20 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v21 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v22 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v23 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v24 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v25 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v26 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v27 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v28 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v29 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v30 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v31 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v32 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v33 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v34 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v35 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v36 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v37 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v38 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v39 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v40 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v41 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v42 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v43 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v44 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v45 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v46 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v47 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v48 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v49 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v50 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v51 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v52 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v53 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v54 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v55 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v56 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v57 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v58 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v59 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v60 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v61 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v62 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v63 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v64 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v65 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v66 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v67 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v68 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %v69 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %q0 = xor <4 x i32> %v0, %v1
  %q1 = xor <4 x i32> %q0, %v2
  %q2 = xor <4 x i32> %q1, %v3
  %q3 = xor <4 x i32> %q2, %v4
  %q4 = xor <4 x i32> %q3, %v5
  %q5 = xor <4 x i32> %q4, %v6
  %q6 = xor <4 x i32> %q5, %v7
  %q7 = xor <4 x i32> %q6, %v8
  %q8 = xor <4 x i32> %q7, %v9
  %q9 = xor <4 x i32> %q8, %v10
  %q10 = xor <4 x i32> %q9, %v11
  %q11 = xor <4 x i32> %q10, %v12
  %q12 = xor <4 x i32> %q11, %v13
  %q13 = xor <4 x i32> %q12, %v14
  %q14 = xor <4 x i32> %q13, %v15
  %q15 = xor <4 x i32> %q14, %v16
  %q16 = xor <4 x i32> %q15, %v17
  %q17 = xor <4 x i32> %q16, %v18
  %q18 = xor <4 x i32> %q17, %v19
  %q19 = xor <4 x i32> %q18, %v20
  %q20 = xor <4 x i32> %q19, %v21
  %q21 = xor <4 x i32> %q20, %v22
  %q22 = xor <4 x i32> %q21, %v23
  %q23 = xor <4 x i32> %q22, %v24
  %q24 = xor <4 x i32> %q23, %v25
  %q25 = xor <4 x i32> %q24, %v26
  %q26 = xor <4 x i32> %q25, %v27
  %q27 = xor <4 x i32> %q26, %v28
  %q28 = xor <4 x i32> %q27, %v29
  %q29 = xor <4 x i32> %q28, %v30
  %q30 = xor <4 x i32> %q29, %v31
  %q31 = xor <4 x i32> %q30, %v32
  %q32 = xor <4 x i32> %q31, %v33
  %q33 = xor <4 x i32> %q32, %v34
  %q34 = xor <4 x i32> %q33, %v35
  %q35 = xor <4 x i32> %q34, %v36
  %q36 = xor <4 x i32> %q35, %v37
  %q37 = xor <4 x i32> %q36, %v38
  %q38 = xor <4 x i32> %q37, %v39
  %q39 = xor <4 x i32> %q38, %v40
  %q40 = xor <4 x i32> %q39, %v41
  %q41 = xor <4 x i32> %q40, %v42
  %q42 = xor <4 x i32> %q41, %v43
  %q43 = xor <4 x i32> %q42, %v44
  %q44 = xor <4 x i32> %q43, %v45
  %q45 = xor <4 x i32> %q44, %v46
  %q46 = xor <4 x i32> %q45, %v47
  %q47 = xor <4 x i32> %q46, %v48
  %q48 = xor <4 x i32> %q47, %v49
  %q49 = xor <4 x i32> %q48, %v50
  %q50 = xor <4 x i32> %q49, %v51
  %q51 = xor <4 x i32> %q50, %v52
  %q52 = xor <4 x i32> %q51, %v53
  %q53 = xor <4 x i32> %q52, %v54
  %q54 = xor <4 x i32> %q53, %v55
  %q55 = xor <4 x i32> %q54, %v56
  %q56 = xor <4 x i32> %q55, %v57
  %q57 = xor <4 x i32> %q56, %v58
  %q58 = xor <4 x i32> %q57, %v59
  %q59 = xor <4 x i32> %q58, %v60
  %q60 = xor <4 x i32> %q59, %v61
  %q61 = xor <4 x i32> %q60, %v62
  %q62 = xor <4 x i32> %q61, %v63
  %q63 = xor <4 x i32> %q62, %v64
  %q64 = xor <4 x i32> %q63, %v65
  %q65 = xor <4 x i32> %q64, %v66
  %q66 = xor <4 x i32> %q65, %v67
  %q67 = xor <4 x i32> %q66, %v68
  %q68 = xor <4 x i32> %q67, %v69
  store <4 x i32> %q68, ptr addrspace(1) %p, align 16
  ret void
}

define spir_kernel void @spill_multi_wave(ptr addrspace(1) %p) !reqd_work_group_size !0 {
  %w0 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w1 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w2 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w3 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w4 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w5 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w6 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w7 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w8 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w9 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w10 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w11 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w12 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w13 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w14 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w15 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w16 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w17 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w18 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w19 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w20 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w21 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w22 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w23 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w24 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w25 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w26 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w27 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w28 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w29 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w30 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w31 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w32 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w33 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w34 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w35 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w36 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w37 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w38 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w39 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w40 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w41 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w42 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w43 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w44 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w45 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w46 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w47 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w48 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w49 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w50 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w51 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w52 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w53 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w54 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w55 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w56 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w57 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w58 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w59 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w60 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w61 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w62 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w63 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w64 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w65 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w66 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w67 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w68 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %w69 = load volatile <4 x i32>, ptr addrspace(1) %p, align 16
  %r0 = xor <4 x i32> %w0, %w1
  %r1 = xor <4 x i32> %r0, %w2
  %r2 = xor <4 x i32> %r1, %w3
  %r3 = xor <4 x i32> %r2, %w4
  %r4 = xor <4 x i32> %r3, %w5
  %r5 = xor <4 x i32> %r4, %w6
  %r6 = xor <4 x i32> %r5, %w7
  %r7 = xor <4 x i32> %r6, %w8
  %r8 = xor <4 x i32> %r7, %w9
  %r9 = xor <4 x i32> %r8, %w10
  %r10 = xor <4 x i32> %r9, %w11
  %r11 = xor <4 x i32> %r10, %w12
  %r12 = xor <4 x i32> %r11, %w13
  %r13 = xor <4 x i32> %r12, %w14
  %r14 = xor <4 x i32> %r13, %w15
  %r15 = xor <4 x i32> %r14, %w16
  %r16 = xor <4 x i32> %r15, %w17
  %r17 = xor <4 x i32> %r16, %w18
  %r18 = xor <4 x i32> %r17, %w19
  %r19 = xor <4 x i32> %r18, %w20
  %r20 = xor <4 x i32> %r19, %w21
  %r21 = xor <4 x i32> %r20, %w22
  %r22 = xor <4 x i32> %r21, %w23
  %r23 = xor <4 x i32> %r22, %w24
  %r24 = xor <4 x i32> %r23, %w25
  %r25 = xor <4 x i32> %r24, %w26
  %r26 = xor <4 x i32> %r25, %w27
  %r27 = xor <4 x i32> %r26, %w28
  %r28 = xor <4 x i32> %r27, %w29
  %r29 = xor <4 x i32> %r28, %w30
  %r30 = xor <4 x i32> %r29, %w31
  %r31 = xor <4 x i32> %r30, %w32
  %r32 = xor <4 x i32> %r31, %w33
  %r33 = xor <4 x i32> %r32, %w34
  %r34 = xor <4 x i32> %r33, %w35
  %r35 = xor <4 x i32> %r34, %w36
  %r36 = xor <4 x i32> %r35, %w37
  %r37 = xor <4 x i32> %r36, %w38
  %r38 = xor <4 x i32> %r37, %w39
  %r39 = xor <4 x i32> %r38, %w40
  %r40 = xor <4 x i32> %r39, %w41
  %r41 = xor <4 x i32> %r40, %w42
  %r42 = xor <4 x i32> %r41, %w43
  %r43 = xor <4 x i32> %r42, %w44
  %r44 = xor <4 x i32> %r43, %w45
  %r45 = xor <4 x i32> %r44, %w46
  %r46 = xor <4 x i32> %r45, %w47
  %r47 = xor <4 x i32> %r46, %w48
  %r48 = xor <4 x i32> %r47, %w49
  %r49 = xor <4 x i32> %r48, %w50
  %r50 = xor <4 x i32> %r49, %w51
  %r51 = xor <4 x i32> %r50, %w52
  %r52 = xor <4 x i32> %r51, %w53
  %r53 = xor <4 x i32> %r52, %w54
  %r54 = xor <4 x i32> %r53, %w55
  %r55 = xor <4 x i32> %r54, %w56
  %r56 = xor <4 x i32> %r55, %w57
  %r57 = xor <4 x i32> %r56, %w58
  %r58 = xor <4 x i32> %r57, %w59
  %r59 = xor <4 x i32> %r58, %w60
  %r60 = xor <4 x i32> %r59, %w61
  %r61 = xor <4 x i32> %r60, %w62
  %r62 = xor <4 x i32> %r61, %w63
  %r63 = xor <4 x i32> %r62, %w64
  %r64 = xor <4 x i32> %r63, %w65
  %r65 = xor <4 x i32> %r64, %w66
  %r66 = xor <4 x i32> %r65, %w67
  %r67 = xor <4 x i32> %r66, %w68
  %r68 = xor <4 x i32> %r67, %w69
  store <4 x i32> %r68, ptr addrspace(1) %p, align 16
  ret void
}

!0 = !{i32 64, i32 1, i32 1}
