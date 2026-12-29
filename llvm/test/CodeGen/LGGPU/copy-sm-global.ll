; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs < %s -o - | FileCheck %s
; RUN: printf "copy_sm_from_global p0, v80, 0x0\ncopy_sm_from_global p1, v114, 0x34\ncopy_sm_to_global p0, v80, 0x5\n" \
; RUN:   | llvm-mc --triple=lggpu --show-encoding | FileCheck %s --check-prefix=ENC
; RUN: printf "0x50 0x00 0x00 0x00 0x00 0x00 0xd0 0x20\n0x72 0x00 0x00 0x00 0x34 0x00 0xd1 0x20\n0x50 0x00 0x00 0x00 0x05 0x00 0xd4 0x20\n" \
; RUN:   | llvm-mc --triple=lggpu --disassemble | FileCheck %s --check-prefix=DEC
;
; Verify the real hardware encoding of copy_sm_from_global / copy_sm_to_global
; (vdata @ INST_LO[7:0], imm8 @ INST_HI[7:0], PJ2 @ INST_HI[17:16]) and their
; LLVM intrinsic lowering.

declare void @llvm.lggpu.copy.sm.from.global(i32, i32 immarg)
declare void @llvm.lggpu.copy.sm.to.global(i32, i32 immarg)

; CHECK-LABEL: test_copy_sm:
; CHECK: copy_sm_from_global p0, v0, 0x00
; CHECK: check vm sm
; CHECK: copy_sm_to_global p0, v0, 0x05
; CHECK: check k vm vs sm
define spir_kernel void @test_copy_sm(i32 %desc) {
  call void @llvm.lggpu.copy.sm.from.global(i32 %desc, i32 0)
  call void @llvm.lggpu.copy.sm.to.global(i32 %desc, i32 5)
  ret void
}

; ENC: copy_sm_from_global p0, v80, 0x00 ; encoding: [0x50,0x00,0x00,0x00,0x00,0x00,0xd0,0x20]
; ENC: copy_sm_from_global p1, v114, 0x34 ; encoding: [0x72,0x00,0x00,0x00,0x34,0x00,0xd1,0x20]
; ENC: copy_sm_to_global p0, v80, 0x05 ; encoding: [0x50,0x00,0x00,0x00,0x05,0x00,0xd4,0x20]

; DEC: copy_sm_from_global p0, v80, 0x00
; DEC: copy_sm_from_global p1, v114, 0x34
; DEC: copy_sm_to_global p0, v80, 0x05
