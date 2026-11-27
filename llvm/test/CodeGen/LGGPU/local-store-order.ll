; RUN: llc -mtriple=lggpu < %s | FileCheck %s --check-prefix=LATE
; RUN: llc -mtriple=lggpu -lggpu-late-store-fence=0 < %s | FileCheck %s --check-prefix=EARLY
; Software local memory is flat-backed. A local store must complete before a
; later possibly-aliasing local load. CHECK is not a work-group barrier.
;
; Two shipped shapes have to stay ordered:
;  * default (`-lggpu-late-store-fence`, on): a store's drain moves to the first
;    instruction that can observe memory -- here the load -- and merges with a
;    CHECK already there.  It must not move past that observer.
;  * `-lggpu-late-store-fence=0`: the drain stays directly after each store.
define i32 @local_order(ptr addrspace(3) %a, ptr addrspace(3) %b, i32 %x) {
; LATE-LABEL: local_order:
; LATE: store_v_flat_b32
; LATE: store_v_flat_b32
; LATE-NEXT: check k vm vs sm
; LATE: load_v_flat_b32
; LATE-NEXT: check k vm vs sm
; EARLY-LABEL: local_order:
; EARLY: store_v_flat_b32
; EARLY-NEXT: check k vm vs sm
; EARLY: store_v_flat_b32
; EARLY-NEXT: check k vm vs sm
; EARLY: load_v_flat_b32
  store i32 %x, ptr addrspace(3) %a, align 4
  store i32 9, ptr addrspace(3) %b, align 4
  %v = load i32, ptr addrspace(3) %a, align 4
  ret i32 %v
}
