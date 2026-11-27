; RUN: llc -mtriple=lggpu -mcpu=lg200 -verify-machineinstrs -lggpu-opencl-native \
; RUN:     -lggpu-opencl-kernarg-base=0x700010800 \
; RUN:     -lggpu-opencl-private-base=0x770000000 \
; RUN:     -lggpu-opencl-workspace-base=0x700011000 < %s | FileCheck %s
; A 16-byte store whose value is built by vector arithmetic.  The lane pass
; protects a wide store so a computed output can still reach STORE_V_FLAT_B128,
; but only the memory row itself (a wide load or an insert/bitcast chain over
; one) has a whole-vector row.  Arithmetic-valued stores have to be scalarised
; with their value chain; protecting the store anyway erased the arithmetic
; while the store still used it, and llc aborted with
;   While deleting: <4 x i32> %
;   Use still stuck around after Def is destroyed: store <4 x i32> <badref>
; which is what made test/Performance/q4unpack.cl (kernel q4u) fail to build.
define spir_kernel void @wide_store_arith(ptr addrspace(1) %out,
                                          ptr addrspace(1) %in) {
entry:
  %p = load <4 x i32>, ptr addrspace(1) %in, align 16
  %lo = and <4 x i32> %p, splat (i32 252645135)
  %tree = mul <4 x i32> %lo, splat (i32 30)
  %q = or <4 x i32> %tree, %lo
  store <4 x i32> %q, ptr addrspace(1) %out, align 16
  ret void
}
; CHECK-LABEL: wide_store_arith:
; The arithmetic is split per lane and the four lane results are still stored
; as one 16-byte row (ISel merges the adjacent lane stores back into b128).
; CHECK: store_v_flat_b128
; CHECK: exit
