; RUN: not llc -mtriple=lggpu < %s -o /dev/null 2>&1 | FileCheck %s

; The other half of the f64 allowlist: a user that is NOT modelled must fail
; loudly by name instead of reaching ISel.  f64 compare has no row in the
; catalogue, so it is the natural negative control for f64-modelled-uses.ll --
; without it, widening the allowlist to "every f64 user is fine" would still
; pass, and the first symptom would be an ISel abort.

; CHECK: LLVM ERROR: phase 2 models an f64 comparison only as a branch condition
; CHECK-SAME: fcmp olt

define i32 @f64_compare(double %a, double %b, i32 %n) {
entry:
  %c = fcmp olt double %a, %b
  %z = icmp eq i32 %n, 0
  %r = select i1 %c, i32 1, i32 0
  %s = select i1 %z, i32 %r, i32 %r
  ret i32 %s
}
