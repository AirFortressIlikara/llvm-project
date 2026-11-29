; RUN: llc -mtriple=lggpu -stop-after=lggpu-lower-sm-atomics < %s -o - \
; RUN:   | FileCheck %s --check-prefix=CAS
; RUN: llc -mtriple=lggpu -stop-after=lggpu-lower-sm-atomics < %s -o - \
; RUN:   | FileCheck %s --check-prefix=GATED

; LGGPULowerSMAtomics had no test.  It does two separate things, and this file
; pins both, including the condition under which the second one must *not* run.
;
; 1. The flat compare-swap row answers with the old word only.  IR's
;    atomic_cmpxchg returns a pair, and the second field -- "the old word
;    equalled the compare word" -- has to be computed from that answer.  A
;    consumer extracts it as an i1, so the pass replaces the extract with a
;    compare against zero of the zero-extended flag.
;
; 2. The retry loop for llvm.lggpu.atomic.sm.rsub.i32 is only correct when one
;    lane of the wave is active: the branch lowering exits the whole wave when
;    any lane succeeds, which cannot express independent retries.  That is an
;    execution contract, so it comes from a function attribute and never from
;    the operands looking scalar.  Without the attribute the intrinsic must be
;    left exactly as it was.

target triple = "lggpu"

; CAS-LABEL: define void @cmpxchg_flag(ptr addrspace(1) %p, i32 %want, i32 %new)
; CAS-NOT: extractvalue {{.*}}, 1
; CAS: cmpxchg.success
; CAS: zext i1 {{.*}} to i32
; CAS: icmp ne i32 {{.*}}, 0
; No `syncscope(...)` argument: the empty scope is SyncScope::System, which is
; the one this pass models.  Naming scope "system" would be a different SSID.
define void @cmpxchg_flag(ptr addrspace(1) %p, i32 %want, i32 %new) {
entry:
  %pair = cmpxchg ptr addrspace(1) %p, i32 %want, i32 %new monotonic monotonic
  %ok = extractvalue { i32, i1 } %pair, 1
  br i1 %ok, label %hit, label %miss
hit:
  ret void
miss:
  ret void
}

; The address space and the ordering are part of the contract: a compare-swap
; this pass does not model must keep its extract.  Address space 0 is the case
; it rejects, so the extract must survive.
; CAS-LABEL: define void @cmpxchg_other_space(ptr %p, i32 %want, i32 %new)
; CAS: = extractvalue { i32, i1 } %pair, 1
define void @cmpxchg_other_space(ptr %p, i32 %want, i32 %new) {
entry:
  %pair = cmpxchg ptr %p, i32 %want, i32 %new monotonic monotonic
  %ok = extractvalue { i32, i1 } %pair, 1
  br i1 %ok, label %hit, label %miss
hit:
  ret void
miss:
  ret void
}

; Without the attribute the rsub call survives untouched, and no retry block is
; created.  Both halves are checked: the call and the absence of the loop.
; GATED-LABEL: define void @rsub_without_contract(i32 %addr, i32 %data)
; GATED: call i32 @llvm.lggpu.atomic.sm.rsub.i32
; GATED-NOT: sm.rsub.retry
; GATED-NOT: sm.rsub.expected
define void @rsub_without_contract(i32 %addr, i32 %data) {
entry:
  %v = call i32 @llvm.lggpu.atomic.sm.rsub.i32(i32 %addr, i32 %data)
  store i32 %v, ptr null
  ret void
}

; With the attribute the call becomes a compare-swap retry loop: an expected
; value phi, a desired value computed from it, the cmpswap, and a branch that
; goes back while the guess was wrong.
; GATED-LABEL: define void @rsub_with_contract(i32 %addr, i32 %data)
; GATED-NOT: call i32 @llvm.lggpu.atomic.sm.rsub.i32
; GATED: sm.rsub.retry
; GATED: sm.rsub.expected = phi i32
; GATED: sm.rsub.desired = sub i32
; GATED: sm.rsub.observed = call i32 @llvm.lggpu.atomic.sm.cmpswap.i32
; GATED: sm.rsub.success = icmp eq i32
; GATED: br i1 %{{.*}}, label %sm.rsub.done, label %sm.rsub.retry
define void @rsub_with_contract(i32 %addr, i32 %data) #0 {
entry:
  %v = call i32 @llvm.lggpu.atomic.sm.rsub.i32(i32 %addr, i32 %data)
  store i32 %v, ptr null
  ret void
}

; GATED: attributes #[[ATTR:[0-9]+]] = { "lggpu-single-active-lane" }

attributes #0 = { "lggpu-single-active-lane" }

declare i32 @llvm.lggpu.atomic.sm.rsub.i32(i32, i32)
declare i32 @llvm.lggpu.atomic.sm.cmpswap.i32(i32, i32, i32)
