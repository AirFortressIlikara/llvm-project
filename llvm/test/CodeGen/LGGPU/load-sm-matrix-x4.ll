; Verify LG200 load_sm_matrix_x4 intrinsic lowering, encoding, and disassembly.
; Encoding matches vendor vmc:
;   load.sm.matrix.x4 p0, v[4:7], v2, 0x10 -> [0x00,0x00,0x02,0x04,0x10,0x00,0xcc,0x20]
;
; RUN: llc -mtriple=lggpu -verify-machineinstrs < %s | FileCheck %s --check-prefix=ASM
; RUN: printf 'load_sm_matrix_x4 p0, v4-v7, v2, 0x00\nload_sm_matrix_x4 p0, v4-v7, v2, 0x02\nload_sm_matrix_x4 p0, v4-v7, v2, 0x10\n' | llvm-mc -triple=lggpu --show-encoding | FileCheck %s --check-prefix=ENC
; RUN: printf '0x00 0x00 0x02 0x04 0x10 0x00 0xcc 0x20\n' | llvm-mc -triple=lggpu --disassemble | FileCheck %s --check-prefix=DIS

declare <4 x i32> @llvm.lggpu.load.sm.matrix.x4(i32, i32 immarg)

; ASM-LABEL: test_load_sm_matrix_x4_swizzle:
; ASM: load_sm_matrix_x4 p0, {{v[0-9]+-v[0-9]+}}, {{v[0-9]+}}, 0x02
define i32 @test_load_sm_matrix_x4_swizzle(i32 %addr) {
  %r = call <4 x i32> @llvm.lggpu.load.sm.matrix.x4(i32 %addr, i32 2)
  %e0 = extractelement <4 x i32> %r, i32 0
  %e1 = extractelement <4 x i32> %r, i32 1
  %e2 = extractelement <4 x i32> %r, i32 2
  %e3 = extractelement <4 x i32> %r, i32 3
  %s01 = add i32 %e0, %e1
  %s23 = add i32 %e2, %e3
  %s = add i32 %s01, %s23
  ret i32 %s
}

; ENC: load_sm_matrix_x4 p0, v4-v7, v2, 0x00 ; encoding: [0x00,0x00,0x02,0x04,0x00,0x00,0xcc,0x20]
; ENC: load_sm_matrix_x4 p0, v4-v7, v2, 0x02 ; encoding: [0x00,0x00,0x02,0x04,0x02,0x00,0xcc,0x20]
; ENC: load_sm_matrix_x4 p0, v4-v7, v2, 0x10 ; encoding: [0x00,0x00,0x02,0x04,0x10,0x00,0xcc,0x20]

; DIS: load_sm_matrix_x4 p0, v4-v7, v2, 0x10
