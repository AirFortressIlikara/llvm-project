; The refusal half of the immediate-range check; see immediate-range.s for why
; the accepting half is a separate file.
;
; RUN: not llvm-mc -triple=lggpu %s -o /dev/null 2>&1 | FileCheck %s
;
; The message names the width, so the reader does not have to count bits from
; the instruction table.  This is a plain assembler diagnostic rather than a
; fatal error: the check runs on the text, before anything is encoded, so a
; source file with one bad literal reports a location and stops.
; CHECK: error: value 0x800 does not fit the 11-bit field of this operand
; CHECK-NOT: UNREACHABLE
; CHECK-NOT: Stack dump

v_and_b32 p0, v0, v1, 0x800
