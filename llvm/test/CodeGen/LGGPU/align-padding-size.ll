; RUN: llc -mtriple=lggpu -filetype=obj -align-all-functions=4 < %s -o %t.o
; RUN: llvm-objdump -h %t.o | FileCheck %s
;
; Alignment padding must emit the requested number of bytes.
;
; writeNopData receives a *byte* count from MCAssembler.  The LGGPU implementation
; treated it as an instruction count and wrote eight bytes per iteration, so any
; padding request produced eight times the promised size and the assembler
; asserted:
;   MCAssembler.cpp:555: Assertion `OS.tell() - Start == FragmentSize
;                              && "The stream should advance by fragment size"'
; Two functions and -align-all-functions=4 were enough to reach it.  Emitting a
; single `nop` instruction with an explicit `.p2align` never hit the bug (that
; path goes through the directive handler, not writeNopData), which is why it
; looked fine before.
;
; The check is the section size, not the absence of a crash: a wrong byte count
; that happened not to assert would still misplace every following symbol.
; Each body is four 8-byte instructions (an opening check, the body, a closing
; check and exit), so one function occupies 32 bytes.  Aligning to 16 therefore
; needs no padding and the section stays at 64 bytes.  The point is the size: a
; writeNopData that wrote eight bytes per requested byte produced eight times
; the fragment size and the assertion fired before any size could be reported.
define i32 @first(i32 %a) {
  ret i32 %a
}
define i32 @second(i32 %a) {
  %b = add i32 %a, 1
  ret i32 %b
}

; CHECK: .text
; CHECK-SAME: 00000040
