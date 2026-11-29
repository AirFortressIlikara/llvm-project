; RUN: llvm-mc -triple=lggpu -show-encoding %s | FileCheck --check-prefix=ENC %s
; RUN: llvm-mc -triple=lggpu -filetype=obj %s | llvm-objdump --triple=lggpu -d - | FileCheck --check-prefix=OBJ %s

; ENC: cb s0, Ltarget ; encoding: [A,A,A,A,0x00,0x00,0x27,0x40]
; ENC: fixup A - offset: 0, value: Ltarget, kind: FK_PCRel_Insn
; OBJ: 0: 03 00 00 00 00 00 27 40 cb s0, 0x00000003
cb s0, Ltarget

; ENC: czb p1, Ltarget ; encoding: [A,A,A,A,0x7d,0x00,0x34,0x40]
; ENC: fixup A - offset: 0, value: Ltarget, kind: FK_PCRel_Insn
; OBJ: 8: 02 00 00 00 7d 00 34 40 czb p1, 0x00000002
czb p1, Ltarget

; Verify 0x5a5a5a5a immediate is printed literally alongside symbolic branches.
; ENC: v_mov_imm_b32 p0, v0, 0x5a5a5a5a ; encoding: [0x5a,0x5a,0x5a,0x5a,0x00,0x00,0x68,0x50]
; OBJ: 10: 5a 5a 5a 5a 00 00 68 50 v_mov_imm_b32 p0, v0, 0x5a5a5a5a
v_mov_imm_b32 p0, v0, 0x5a5a5a5a

; ENC: b Ltarget ; encoding: [A,A,A,A,0x00,0x00,0x26,0x40]
; ENC: fixup A - offset: 0, value: Ltarget, kind: FK_PCRel_Insn
; OBJ: 18: 00 00 00 00 00 00 26 40 b 0x00000000
b Ltarget

Ltarget:
; ENC: exit ; encoding: [0x00,0x00,0x00,0x00,0x00,0x00,0x2e,0x40]
; OBJ: 20: 00 00 00 00 00 00 2e 40 exit
exit
