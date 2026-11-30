; Return and argument shapes that have no register convention must be named.
;
; Two aborts lived outside the call-shape gate because they are about the
; function signature rather than about a call site:
;
;   ret i1        -> CCState::AnalyzeReturn: "unable to allocate function
;                    return #0", a fatal error with a stack dump that names no
;                    construct from the source.  RetCC_LGGPU assigns whole
;                    registers to its modelled types and i1's home is a
;                    predicate, so there is nothing to assign.
;   9th+ argument -> CC_LGGPU's fallback, CCAssignToStack: the diagnostic was
;                    emitted with emitError() and then followed by
;                    llvm_unreachable, i.e. the named line plus a crash
;                    diagnostic.  report_fatal_error(GenCrashDiag=false) is the
;                    form the rest of the backend uses.
;
; RUN: split-file %s %t
; RUN: not llc -mtriple=lggpu < %t/i1ret.ll -o - 2>&1 | FileCheck %s --check-prefix=RET
; RUN: not llc -mtriple=lggpu < %t/stack.ll -o - 2>&1 | FileCheck %s --check-prefix=STACK

; RET: phase 2 has no i1 return value
; RET-SAME: ret_i1
; RET-NOT: unable to allocate function return
; RET-NOT: UNREACHABLE

; STACK: phase 2 has no stack argument: value type i32
; STACK-NOT: UNREACHABLE
; STACK-NOT: Stack dump

;--- i1ret.ll
define i1 @ret_i1(i64 %x) {
  %t = trunc i64 %x to i1
  ret i1 %t
}

;--- stack.ll
; Nine i32 arguments fit V0..V7 for the first eight; the ninth is the first
; that has to go to the stack, and the message names the position.
define i32 @nine(i32 %a0, i32 %a1, i32 %a2, i32 %a3, i32 %a4, i32 %a5,
                 i32 %a6, i32 %a7, i32 %a8) {
  %s0 = add i32 %a0, %a1
  %s1 = add i32 %s0, %a2
  %s2 = add i32 %s1, %a3
  %s3 = add i32 %s2, %a4
  %s4 = add i32 %s3, %a5
  %s5 = add i32 %s4, %a6
  %s6 = add i32 %s5, %a7
  %s7 = add i32 %s6, %a8
  ret i32 %s7
}
