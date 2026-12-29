; REQUIRES: asserts
; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs -lggpu-opencl-native \
; RUN:     -lggpu-opencl-kernarg-base=0x700010800 \
; RUN:     -lggpu-opencl-private-base=0x770000000 \
; RUN:     -debug-only=lggpu-mfi < %s -o /dev/null 2>&1 | FileCheck %s
;
; A function attribute pins the residency target and the derived per-wave VGPR
; budget independently of -lggpu-occupancy.  Four waves means 256 / 4 = 64.

define spir_kernel void @occ4(ptr addrspace(1) %out) #0 {
entry:
  store i32 0, ptr addrspace(1) %out, align 4
  ret void
}

attributes #0 = { "lggpu-occupancy"="4" }

; CHECK: lggpu-mfi: occ4 occupancy=4 vgpr-budget=64
