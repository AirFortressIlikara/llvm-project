; `.p2align` in an executable section must fill with NOPs, not with zero bytes.
;
; This target's NOP is a whole 8-byte instruction, 00 00 00 00 00 00 30 40, so
; eight zero bytes are not padding -- they decode as a real instruction.  Before
; the fix, `.p2align 5` between two instructions produced 00 00 00 00 00 00 00 00
; and `llvm-objdump -d` printed an instruction in the gap; anything that walks a
; section as a stream of instructions (the disassembler, a decoder, the vendor
; oracle) saw one where the source had alignment.
;
; llc-generated code was never affected: function alignment goes through
; MCStreamer::emitCodeAlignment, which calls writeNopData.  Only a `.p2align`
; written by hand took the fill-value branch, because the parser asks
; MCAsmInfo::useCodeAlign() and this target's MCAsmInfo derives from the plain
; base class rather than MCAsmInfoELF, so it inherited the default "false".
;
; RUN: llvm-mc -triple=lggpu -filetype=obj %s -o %t.o
; RUN: llvm-objdump -s -j .text %t.o | FileCheck %s

; The section is exactly three 8-byte NOPs between the two instructions: the
; first `.p2align 5` is already satisfied at offset 0, the instruction occupies
; 0..7, and the second `.p2align 5` pads 24 bytes to offset 0x20.
;
; CHECK: Contents of section .text:
; CHECK-NEXT: 0000 01000000 00006850 00000000 00003040
; CHECK-NEXT: 0010 00000000 00003040 00000000 00003040
; CHECK-NEXT: 0020 02000000 00006850

.text
.p2align 5
v_mov_imm_b32 p0, v0, 0x1
.p2align 5
v_mov_imm_b32 p0, v0, 0x2
