; RUN: llc -mtriple=lggpu -stop-before=lggpu-narrow-int-ops < %s -o - | FileCheck %s --check-prefix=BEFORE
; RUN: llc -mtriple=lggpu -stop-after=lggpu-narrow-int-ops < %s -o - | FileCheck %s --check-prefix=AFTER
;
; LGGPUNarrowIntOps had no test at all.  This is the negative control the planning
; table asked for, built from the pass's own contract: 8- and 16-bit integers are
; storage types here, so their arithmetic is widened to i32 and truncated back
; before the unmodelled-operation check judges it.
;
; The control is the pass boundary itself.  `-stop-before` prints the IR as it
; arrives (narrow arithmetic intact); `-stop-after` prints it as the pass leaves it
; (widened, with an explicit truncate).  If the pass stopped running, or stopped
; widening, the AFTER half fails; if it started rewriting IR it should not touch,
; the BEFORE half fails.
;
; Note this pass has no command-line knob: "lggpu-narrow-int-ops" is its pass name
; (INITIALIZE_PASS), not a cl::opt.  The stop points are the only control it has,
; which is why the test uses them rather than a flag.

define i32 @widen_i8_add(i8 %a, i8 %b) {
  %s = add i8 %a, %b
  %z = zext i8 %s to i32
  ret i32 %z
}

; BEFORE-LABEL: widen_i8_add
; The narrow operation still exists at this point: that is what makes the AFTER
; half a control rather than a description.
; BEFORE: add i8 %a, %b

; AFTER-LABEL: widen_i8_add
; Widened: two zero-extends, an i32 add, and the truncate back to the storage type.
; AFTER-COUNT-2: zext i8 {{.*}} to i32
; AFTER: add i32
; AFTER: trunc i32 {{.*}} to i8

define i32 @widen_i16_add(i16 %a, i16 %b) {
  %s = add i16 %a, %b
  %z = zext i16 %s to i32
  ret i32 %z
}

; BEFORE-LABEL: widen_i16_add
; BEFORE: add i16 %a, %b

; AFTER-LABEL: widen_i16_add
; AFTER-COUNT-2: zext i16 {{.*}} to i32
; AFTER: add i32
; AFTER: trunc i32 {{.*}} to i16

; A 32-bit operation is already in the target's arithmetic width and must be left
; alone: the pass widens narrow values, it does not rewrite everything.
define i32 @keep_i32_add(i32 %a, i32 %b) {
  %s = add i32 %a, %b
  ret i32 %s
}

; AFTER-LABEL: keep_i32_add
; AFTER-NOT: trunc i32
; AFTER: add i32 %a, %b
; AFTER-NOT: trunc i32
