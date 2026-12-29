; RUN: llc -mtriple=lggpu < %s -o - | FileCheck %s --check-prefix=OK
; RUN: not llc -mtriple=lggpu -lggpu-max-vgprs=1 < %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=REFUSED
; RUN: llc -mtriple=lggpu -lggpu-max-vgprs=2 < %s -o /dev/null
;
; The default 128-VGPR bound is the two-wave occupancy budget (256 VGPRs per
; SIMD / 2 waves), not an unconditional image limit: the loader's
; `lggpu_native_valid` accepts image[7] up to 256, and -lggpu-occupancy=1
; raises the budget to 256.  Before this gate a kernel that needed more
; compiled cleanly and was refused at submit time, with nothing in the build to
; say why.  The refusal now happens where the allocation is visible, and the
; message names the number.
;
; The bound is a flag so the gate can be exercised on a kernel small enough to
; read: `max-vgprs=1` refuses this one, `max-vgprs=2` accepts it, and both runs
; use the same input.  The count is the highest VGPR word any row reads or writes
; -- this function uses v0 and v1, so two.
;
; Measured over the corpus when this was added: of the 403 Phase2 kernels, 382 use
; VGPRs, and the highest requirement is 96, so nothing in the tree is refused by
; the default bound and there is 25% headroom.

define i32 @two_registers(i32 %a, i32 %b) {
  %s = add i32 %a, %b
  ret i32 %s
}

; OK-LABEL: two_registers:
; OK: v_add_i32 p0, v0, v0, v1

; REFUSED: LLVM ERROR: LGGPU: two_registers needs 2 VGPRs, the occupancy budget allows 1
