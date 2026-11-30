; The object's ELF machine number must name the machine.
;
; The writer used to pass EMachine=0 with a comment saying object emission was not
; on the acceptance path.  Every gate here emits objects (`llc -filetype=obj`,
; `llvm-mc -filetype=obj`), and e_machine 0 says "no machine": readelf prints
; "系统架构: 无" and a standard linker refuses the file as unrecognisable.
;
; 0x10b is the number the vendor code objects carry; observed in
; work/vendor-tensile/SS_UA_Ailk_Bljk.co (e_machine 0x10b, ET_DYN, EI_OSABI 0x2b).
; We keep EI_OSABI 0 (System V) instead of the vendor's private 0x2b: a private
; OSABI is exactly what makes an object unreadable to readelf/llvm-objdump.
;
; The check reads the two header bytes at offset 18, because no tool in this build
; prints the machine number for a target it does not know: llvm-objdump says
; "file format elf64-unknown" and its -h output stops after the section table.
;
; RUN: llvm-mc -triple=lggpu -filetype=obj %s -o %t.o
; RUN: od -An -tx1 -j 18 -N 2 %t.o | FileCheck %s
;
; Little-endian 0x010b: 0b 01.  The high three bytes of the ELF header at this
; offset are the magic's class/data bytes, which is why the test reads exactly two.
; CHECK: 0b 01

.text
v_mov_imm_b32 p0, v0, 0x1
