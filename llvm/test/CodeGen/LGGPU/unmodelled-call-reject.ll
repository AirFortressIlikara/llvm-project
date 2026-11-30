; Unmodelled call shapes must be refused by name, not crash.
;
; LGGPU has no call instruction, no indirect branch, no variable-length argument
; area and no stack argument area.  LGGPUUnmodelledCheck exists to say so, and
; its header states the goal directly: turn an unsupported shape into a named
; diagnostic instead of an abort.  These five shapes escaped that check and all
; reached `llvm_unreachable("Not Implemented")` in
; TargetLowering::LowerCallTo, i.e. the compiler aborted with a stack dump and no
; statement of what the program did wrong.
;
; Each call is its own module because report_fatal_error stops the compiler: a
; shared module would only ever show the first refusal.  Each case checks the
; message, and every case rejects `Not Implemented` / `UNREACHABLE`, which is
; exactly the failure this test replaces.

; RUN: split-file %s %t
; RUN: not llc -mtriple=lggpu < %t/squaref.ll -o - 2>&1 | FileCheck %s --check-prefix=SQRTF
; RUN: not llc -mtriple=lggpu < %t/tan.ll -o - 2>&1 | FileCheck %s --check-prefix=TAN
; RUN: not llc -mtriple=lggpu < %t/recursion.ll -o - 2>&1 | FileCheck %s --check-prefix=REC
; RUN: not llc -mtriple=lggpu < %t/indirect.ll -o - 2>&1 | FileCheck %s --check-prefix=IND
; RUN: not llc -mtriple=lggpu < %t/varargs.ll -o - 2>&1 | FileCheck %s --check-prefix=VAR
; RUN: not llc -mtriple=lggpu < %t/localfn.ll -o - 2>&1 | FileCheck %s --check-prefix=LOCAL

; A libm name the front end emits for a C call.
; SQRTF: phase 2 has no libcall for this name
; SQRTF-SAME: sqrtf
; SQRTF-NOT: Not Implemented
; SQRTF-NOT: UNREACHABLE
;--- squaref.ll
declare float @sqrtf(float)
define i32 @external_call(float %x) {
  %r = call float @sqrtf(float %x)
  %b = bitcast float %r to i32
  ret i32 %b
}

; A registered libm intrinsic with no row: the legalizer invents the `ftan`
; libcall and aborts because the target has no entry.
; TAN: phase 2 has no libcall for this intrinsic
; TAN-SAME: llvm.tan.f32
; TAN-NOT: no libcall available for ftan
; TAN-NOT: Not Implemented
; TAN-NOT: UNREACHABLE
;--- tan.ll
declare float @llvm.tan.f32(float)
define float @unavailable_libcall(float %x) {
  %r = call float @llvm.tan.f32(float %x)
  ret float %r
}

; Direct recursion: the callee is a body in this module.
; REC: phase 2 has no call row
; REC-SAME: recursive
; REC-NOT: Not Implemented
; REC-NOT: UNREACHABLE
;--- recursion.ll
define i32 @recursive(i32 %n) {
  %c = icmp eq i32 %n, 0
  br i1 %c, label %base, label %step
base:
  ret i32 0
step:
  %m = sub i32 %n, 1
  %r = call i32 @recursive(i32 %m)
  ret i32 %r
}

; Indirect call through a pointer.  getCalledFunction() is null here, and the
; old fail() dereferenced it: SIGSEGV instead of a diagnostic.
; IND: phase 2 has no indirect call
; IND-NOT: Not Implemented
; IND-NOT: UNREACHABLE
; IND-NOT: Assertion
;--- indirect.ll
define i32 @indirect(ptr %f) {
  %r = call i32 %f(i32 3)
  ret i32 %r
}

; Variadic callee and call site.
; VAR: phase 2 has no variadic argument area
; VAR-NOT: Not Implemented
; VAR-NOT: UNREACHABLE
;--- varargs.ll
define void @variadic(i32 %n, ...) {
  ret void
}
define void @variadic_call() {
  call void (i32, ...) @variadic(i32 1, i32 2)
  ret void
}

; A call to a local non-recursive body: same missing call row, different shape.
; LOCAL: phase 2 has no call row
; LOCAL-SAME: helper
; LOCAL-NOT: Not Implemented
; LOCAL-NOT: UNREACHABLE
;--- localfn.ll
define internal i32 @helper(i32 %x) {
  %r = add i32 %x, 1
  ret i32 %r
}
define i32 @caller(i32 %a) {
  %r = call i32 @helper(i32 %a)
  ret i32 %r
}
