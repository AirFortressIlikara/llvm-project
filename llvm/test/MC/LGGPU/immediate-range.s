; An immediate that does not fit its field must be refused, not truncated.
;
; Every immediate operand is written into a field whose width the generated
; tables know and the assembler did not check: `insertField` masked the value
; with the field width, so the upper bits simply disappeared.  Measured on this
; backend before the check, `v_and_b32 p0, v0, v1, 0x800` and
; `v_and_b32 p0, v0, v1, 0x0` encoded to the same eight bytes
; (01 00 00 00 01 80 07 10) with no diagnostic -- the 11-bit GK11 source field
; dropped bit 11.
;
; That is the worst failure shape available to an assembler: the source says one
; thing, the object says another, and nothing between them objects.  No gate
; here could catch it either, because every gate compares encoded words against
; a canonical witness, and a witness never contains an out-of-range value.
;
; Both spellings of "fits" are accepted: an immediate arrives as a uint32, so
; `-1` is 0xffffffff and has to be legal for a 16-bit field (written 0xffff).
; `immediateFitsField` accepts the unsigned form and the sign-extended negative
; form, and nothing else.  The refusal itself is in
; immediate-range-overflow.s, because the first offending value ends assembly.
;
; RUN: llvm-mc -triple=lggpu -show-encoding %s | FileCheck %s

; The top value an 11-bit source field can hold, and zero: both stay accepted.
; The field sits in the second word, so it shows up at byte 4 of the encoding.
; CHECK: v_and_b32 p0, v0, v1, 0x00000400
; CHECK-SAME: encoding: [0x01,0x00,0x00,0x00,0x21
v_and_b32 p0, v0, v1, 0x400
; CHECK: v_and_b32 p0, v0, v1, 0x00000000
; CHECK-SAME: encoding: [0x01,0x00,0x00,0x00,0x01
v_and_b32 p0, v0, v1, 0x0
