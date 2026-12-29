// LG200 operations with no equivalent generic LLVM arithmetic expression.
// Keep signatures explicit; each new operation needs its own KCD evidence.
let TargetPrefix = "lggpu" in {
  // Raw descriptor words: first-active-lane address low/high, then 8 and
  // 0x27fac. This constructs registers; it does not validate or publish a
  // resource and is not an LLVM/OpenCL pointer ABI. Metadata units and the
  // descriptor's hardware consumption need their own memory tests.
  // Raw scalar flat reads: address is first-lane uniformized by selection.
  // No general pointer ABI or memory-order contract is implied.
  def int_lggpu_load_scalar_flat_w4 : Intrinsic<[llvm_v4i32_ty], [llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_load_scalar_flat_w1 : Intrinsic<[llvm_i32_ty], [llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_load_scalar_flat_w2 : Intrinsic<[llvm_i64_ty], [llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Raw scalar buffer reads consume all four descriptor words.
  def int_lggpu_load_scalar_flat_w8 : Intrinsic<[llvm_v8i32_ty], [llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_load_scalar_flat_w16 : Intrinsic<[llvm_v16i32_ty], [llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_load_scalar_buffer_w8 : Intrinsic<[llvm_v8i32_ty], [llvm_v4i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_load_scalar_buffer_w16 : Intrinsic<[llvm_v16i32_ty], [llvm_v4i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Metadata window matches the owned 64-byte wide-read test buffer.
  def int_lggpu_buffer_descriptor64 : Intrinsic<[llvm_v4i32_ty], [llvm_i64_ty],
      [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  // One descriptor per operand row, so the row's whole K span is reachable through the
  // instruction's own 12-bit immediate offset (uo12, 0..4095 bytes).  descriptor64 caps the
  // extent at 64 bytes and descriptor at 8, which is why our kernels could not use the immediate
  // form and recomputed a 64-bit address for every access (journal section 786).  The extent
  // here is 4096 bytes because that is exactly one A row at KMAX=1024 and exactly the range uo12
  // can name; it was measured that the bound is not what breaks an access with the offset enable
  // set (LGGPUISelDAGToDAG notes journal 155/156: 64 and 4096 both gave bad=0).
  def int_lggpu_buffer_descriptor_row : Intrinsic<[llvm_v4i32_ty], [llvm_i64_ty],
      [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_load_scalar_buffer_w4 : Intrinsic<[llvm_v4i32_ty], [llvm_v4i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_load_scalar_buffer_w1 : Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_load_scalar_buffer_w2 : Intrinsic<[llvm_i64_ty], [llvm_v4i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_buffer_descriptor : Intrinsic<[llvm_v4i32_ty], [llvm_i64_ty],
      [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_pack_i64 : DefaultAttrsIntrinsic<[llvm_i64_ty],
      [llvm_i32_ty, llvm_i32_ty], [IntrNoMem, IntrSpeculatable]>;
  // Fixed float layouts only: channels is an immediate 1, 2, 3 or 4.
  // C1/C2 have an 8-byte extent; C3/C4 have 16. Address is read from first lane.
  def int_lggpu_buffer_descriptor_f32 : Intrinsic<[llvm_v4i32_ty],
      [llvm_i64_ty, llvm_i32_ty],
      [IntrNoMem, IntrConvergent, IntrWillReturn, ImmArg<ArgIndex<1>>]>;
  // Return the component bit patterns. No numeric conversion is implied by
  // the LLVM integer/vector result type; use the matching f32 descriptor.
  def int_lggpu_load_buffer_fmtdesc_c2 : Intrinsic<[llvm_i64_ty], [llvm_v4i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_load_buffer_fmtdesc_c3 : Intrinsic<[llvm_v3i32_ty], [llvm_v4i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_load_buffer_fmtdesc_c4 : Intrinsic<[llvm_v4i32_ty], [llvm_v4i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Raw B32 at descriptor base, offset zero. Conservative ordered memory
  // effects; no ordinary LLVM pointer/address-space interpretation.
  def int_lggpu_load_buffer_b32 : Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Same row with an immediate byte offset, which the instruction carries in its
  // own $uo12 field (`load_v_buff_b128 …, s74, 0x040, offen`).  The vendor's inner
  // loops address a lane's operands this way and never materialise a 64-bit
  // address, while our flat loads must (journal section 146).  A separate
  // intrinsic keeps every existing offset-zero call site and test intact.
  def int_lggpu_load_buffer_b128_off : Intrinsic<[llvm_v4i32_ty],
      [llvm_v4i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn,
       ImmArg<ArgIndex<1>>]>;
  // Same row with a per-lane byte index as a third operand (idxen).  The descriptor is an SGPR
  // quad and therefore wave-uniform, so a kernel whose operand base differs per lane -- the fp32
  // GEMM's a_ptr = Ap + row0, where row0 carries the lane -- cannot put that base in a descriptor
  // at all.  Hardware read a lane's value as the shared base and the rest of the wave accessed
  // out of bounds, which is the VM protection fault of journal 792; this operand is the
  // mechanism the ISA provides for it (journal 793).
  def int_lggpu_load_buffer_b128_off_idx : Intrinsic<[llvm_v4i32_ty],
      [llvm_v4i32_ty, llvm_i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn,
       ImmArg<ArgIndex<1>>]>;
  def int_lggpu_load_buffer_b64_off : Intrinsic<[llvm_i64_ty],
      [llvm_v4i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn,
       ImmArg<ArgIndex<1>>]>;
  def int_lggpu_load_buffer_b32_off : Intrinsic<[llvm_i32_ty],
      [llvm_v4i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn,
       ImmArg<ArgIndex<1>>]>;
  // Execution-environment read. The selector is an immediate register id;
  // the compute launch gates the value to a constant on this part, and the
  // result is a plain i32 value, not an address or a status semantic.
  def int_lggpu_getreg : Intrinsic<[llvm_i32_ty], [llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn,
       ImmArg<ArgIndex<0>>]>;
  // User SGPR read. The dispatch packet fills the first scalar registers
  // before the shader starts (s6-s7 carry the kernarg pointer in the vendor's
  // own object, see journal 72), so a per-launch value can live there instead
  // of in the hidden geometry block. The index is an immediate physical SGPR
  // number; like getreg the read is a side effect and cannot be duplicated.
  def int_lggpu_getsgpr : Intrinsic<[llvm_i32_ty], [llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn,
       ImmArg<ArgIndex<0>>]>;
  // Raw formatted load, one component, format taken from the resource
  // descriptor at the descriptor base with offset zero.  The public format
  // decode is UNRESOLVED; with the verified raw descriptor the word passes
  // through unchanged, and that is the only mapping this interface promises.
  def int_lggpu_load_buffer_fmtdesc_c1 : Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Uses the public bit27-set assembly template at zero offset.
  // Raw u8 at descriptor base; i32 result is extended by the native row.
  def int_lggpu_load_buffer_u8 : Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Uses the public bit27-set assembly template at zero offset.
  // Raw i8 at descriptor base; i32 result is extended by the native row.
  def int_lggpu_load_buffer_i8 : Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Raw u16 at descriptor base; i32 result is extended by the native row.
  def int_lggpu_load_buffer_u16 : Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Raw i16 at descriptor base; i32 result is extended by the native row.
  def int_lggpu_load_buffer_i16 : Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Reserved after a real KCD/CPU counterexample in the raw descriptor
  // profile. Format decoding is not established; the admission gate refuses
  // this call instead of silently treating it as a raw 32-bit read.
  def int_lggpu_load_buffer_fmtinst_c1 : Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Raw two-word read at descriptor base; returns both halves as i64.
  def int_lggpu_load_buffer_b64 : Intrinsic<[llvm_i64_ty], [llvm_v4i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Packed float component bit patterns, at zero offset in the directly
  // matching descriptor.f32 layout. Both halves of every pair stay live.
  def int_lggpu_store_buffer_fmtdesc_c1 : Intrinsic<[], [llvm_v4i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_store_buffer_fmtdesc_c2 : Intrinsic<[], [llvm_v4i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_store_buffer_fmtdesc_c3 : Intrinsic<[], [llvm_v4i32_ty, llvm_i64_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_store_buffer_fmtdesc_c4 : Intrinsic<[], [llvm_v4i32_ty, llvm_i64_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Raw B32 store at descriptor base. Ordered effects, no pointer ABI claim.
  def int_lggpu_store_buffer_b32 : Intrinsic<[], [llvm_v4i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Uses the public bit27-set template; writes only the low byte.
  // Only the low 8 bits of data update the addressed buffer word.
  def int_lggpu_store_buffer_b8 : Intrinsic<[], [llvm_v4i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Only the low 16 bits of data update the addressed buffer word.
  def int_lggpu_store_buffer_b16 : Intrinsic<[], [llvm_v4i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Raw single-lane buffer RMW: data occupies the same word as returned old.
  def int_lggpu_atomic_buffer_add_i32 : Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_buffer_swap_i32 : Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_buffer_and_i32 : Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_buffer_or_i32 : Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_buffer_xor_i32 : Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Signedness changes only the native comparison; data/old remain i32 bits.
  def int_lggpu_atomic_buffer_smin_i32 : Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_buffer_smax_i32 : Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_buffer_umin_i32 : Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_buffer_umax_i32 : Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // These native rows omit the bl2 wire operand; threshold/data stays i32.
  def int_lggpu_atomic_buffer_inc_i32 : Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_buffer_dec_i32 : Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_buffer_sub_i32 : Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Full pair RMW: both incoming data words and both old words stay live.
  def int_lggpu_atomic_buffer_add_i64 : Intrinsic<[llvm_i64_ty], [llvm_v4i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_buffer_swap_i64 : Intrinsic<[llvm_i64_ty], [llvm_v4i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_buffer_and_i64 : Intrinsic<[llvm_i64_ty], [llvm_v4i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_buffer_or_i64 : Intrinsic<[llvm_i64_ty], [llvm_v4i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_buffer_xor_i64 : Intrinsic<[llvm_i64_ty], [llvm_v4i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Full-width signed/unsigned compare; data and old stay complete pairs.
  def int_lggpu_atomic_buffer_smin_i64 : Intrinsic<[llvm_i64_ty], [llvm_v4i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_buffer_smax_i64 : Intrinsic<[llvm_i64_ty], [llvm_v4i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_buffer_umin_i64 : Intrinsic<[llvm_i64_ty], [llvm_v4i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_buffer_umax_i64 : Intrinsic<[llvm_i64_ty], [llvm_v4i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Full-pair variants with the public no-bl2 operand layout.
  def int_lggpu_atomic_buffer_inc_i64 : Intrinsic<[llvm_i64_ty], [llvm_v4i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_buffer_dec_i64 : Intrinsic<[llvm_i64_ty], [llvm_v4i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_buffer_sub_i64 : Intrinsic<[llvm_i64_ty], [llvm_v4i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Packed compare/replacement pair; only the old low word is returned.
  // Full compare and replacement pairs; return only the old low pair.
  def int_lggpu_atomic_buffer_cmpswap_i64 : Intrinsic<[llvm_i64_ty],
      [llvm_v4i32_ty, llvm_i64_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_buffer_cmpswap_i32 : Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Four-word raw payload: two complete live vector pairs.
  def int_lggpu_store_buffer_b128 : Intrinsic<[], [llvm_v4i32_ty, llvm_i64_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Three-word raw payload: low pair followed by one independent word.
  def int_lggpu_store_buffer_b96 : Intrinsic<[], [llvm_v4i32_ty, llvm_i64_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Complete two-word raw store; both i64 halves are live vector data.
  def int_lggpu_store_buffer_b64 : Intrinsic<[], [llvm_v4i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Sixteen-byte raw descriptor variant for an owned 16-byte probe BO.
  def int_lggpu_buffer_descriptor16 : Intrinsic<[llvm_v4i32_ty], [llvm_i64_ty],
      [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  // Exactly three live words; the fourth register is not part of the result.
  def int_lggpu_load_buffer_b96 : Intrinsic<[llvm_v3i32_ty], [llvm_v4i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_load_buffer_b128 : Intrinsic<[llvm_v4i32_ty], [llvm_v4i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Native selection operand is zero; data occupies the first source field.
  // read.lane.zero reads active lane zero into a scalar word. broadcast.zero
  // requires an explicit first-lane scalar producer, then returns a vector
  // word. Neither interface promises empty-mask or arbitrary-lane semantics.
  def int_lggpu_read_lane_zero : Intrinsic<[llvm_i32_ty], [llvm_i32_ty],
      [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_broadcast_zero : Intrinsic<[llvm_i32_ty], [llvm_i32_ty],
      [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  // Reserved, rejected pending resolution of KCD counterexamples.
  // Raw low-half conversion: source is the low signed/unsigned 16-bit word;
  // result bits 15:0 hold binary16. Callers mask the unspecified upper half.
  // No source modifiers or clamp; this is not an ordinary i32 conversion.
  def int_lggpu_cvt_f16_i16 : Intrinsic<[llvm_i32_ty], [llvm_i32_ty],
      [IntrNoMem, IntrWillReturn]>;
  def int_lggpu_cvt_f16_u16 : Intrinsic<[llvm_i32_ty], [llvm_i32_ty],
      [IntrNoMem, IntrWillReturn]>;
  // Raw native SM byte offsets, not LLVM/OpenCL local pointers. The physical
  // storage identity is still unresolved. Keep memory effects conservative
  // and ordered; do not describe these operations as ordinary pointer loads.
  def int_lggpu_load_sm_i32 : Intrinsic<[llvm_i32_ty], [llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Raw matrix-plane read. Only address zero in the current single-lane
  // native context has an established ordinary-SM mapping. Do not use this
  // as a general local-pointer load or infer the other planes/lane layout.
  def int_lggpu_load_sm_matrix_x1 : Intrinsic<[llvm_i32_ty], [llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // X2 defines a complete result pair. In the tested single-lane context,
  // address zero returns SM[0] in both words, not consecutive SM[0]/SM[4].
  // Keep this a raw matrix operation; its general plane/lane map is unknown.
  def int_lggpu_load_sm_matrix_x2 : Intrinsic<[llvm_i64_ty], [llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Hardware-verified on LG200 KCD direct: loads 4x128 B (512 B total) into
  // four consecutive VGPRs where lanes [k*8..k*8+7] supply 16 B row byte
  // offsets for matrix k (0..3). imm8 in {0x00, 0x01, 0x02, 0x04} selects
  // cyclic 16 B-chunk shift with period P = 2 * imm8 (0x00/0x80 = unswizzled).
  def int_lggpu_load_sm_matrix_x4 : Intrinsic<[llvm_v4i32_ty],
      [llvm_i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn, ImmArg<ArgIndex<1>>]>;
  def int_lggpu_store_sm_i32 : Intrinsic<[], [llvm_i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;

  // B64 transfers both consecutive data registers; offset remains i32.
  def int_lggpu_load_sm_i64 : Intrinsic<[llvm_i64_ty], [llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_store_sm_i64 : Intrinsic<[], [llvm_i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Raw swizzle forms retain an explicit native address word. Their mapping
  // is an execution-environment contract, not an ordinary pointer/LDS ABI.
  // Keep both data words and conservative memory ordering, like raw SM B64.
  def int_lggpu_load_sm_swizzle_i64 : Intrinsic<[llvm_i64_ty], [llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_store_sm_swizzle_i64 : Intrinsic<[], [llvm_i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Raw SM permutation fields: VJ8 address/index, VK8 data. Their cross-lane
  // mapping depends on native launch state; these are not generic shuffles.
  // Conservatively order them with SM accesses and convergence boundaries.
  def int_lggpu_perm_sm_i32 : Intrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_bperm_sm_i32 : Intrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;

  // Four-byte dot product: d = sum over the four packed bytes of (signed first source) x (unsigned
  // second source).  The instruction table documents it as a pure product sum -- the destination is
  // not read -- and the hardware additionally adds the scalar LO[23:16] selects, which callers must
  // keep at zero.  LGGPUDot4 emits this call for the shape the selector can no longer recognise.
  // The third operand is the signedness pair: bit 1 = first source signed, bit 0 = second signed.
  def int_lggpu_dp4a : Intrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
      [IntrNoMem, IntrWillReturn]>;

  // Narrow loads return the sign/zero extended i32; narrow stores use
  // only the low byte/half of their i32 data operand.
  def int_lggpu_load_sm_u8 : Intrinsic<[llvm_i32_ty], [llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_load_sm_i8 : Intrinsic<[llvm_i32_ty], [llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_load_sm_u16 : Intrinsic<[llvm_i32_ty], [llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_load_sm_i16 : Intrinsic<[llvm_i32_ty], [llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_store_sm_i8 : Intrinsic<[], [llvm_i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_store_sm_i16 : Intrinsic<[], [llvm_i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;

  // Raw SM RMW: return the pre-add word at byte offset, then write old+data.
  // This does not assign LLVM local pointers or general atomic ordering to SM.
  def int_lggpu_atomic_sm_add_i32 : Intrinsic<[llvm_i32_ty],
      [llvm_i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;

  // Native B64 add: an i32 byte offset and a complete i64 addend -> old i64.
  // Keep the ordered raw-SM contract; do not imply LLVM local-pointer identity.
  def int_lggpu_atomic_sm_add_i64 : Intrinsic<[llvm_i64_ty],
      [llvm_i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;

  // Complete unsigned 64-bit subtraction, modulo 2^64. Both return old.
  // sub writes old-data; rsub writes data-old. Offset is a raw SM byte offset.
  def int_lggpu_atomic_sm_sub_i64 : Intrinsic<[llvm_i64_ty],
      [llvm_i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Reserved diagnostic ID: the overlapping old/data KCD layout failed.
  // UnmodelledCheck rejects this ID; there is no selector until understood.
  def int_lggpu_atomic_sm_rsub_i64 : Intrinsic<[llvm_i64_ty],
      [llvm_i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;

  // Unsigned thresholded SM updates return old. inc writes old+1 below
  // bound, otherwise zero; dec writes old-1 for 0<old<=bound, otherwise bound.
  def int_lggpu_atomic_sm_inc_i64 : Intrinsic<[llvm_i64_ty],
      [llvm_i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_sm_dec_i64 : Intrinsic<[llvm_i64_ty],
      [llvm_i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;

  // Full-width raw SM signed/unsigned min/max: offset,data -> old.
  // The type is i64 for both; the intrinsic name specifies comparison order.
  def int_lggpu_atomic_sm_smin_i64 : Intrinsic<[llvm_i64_ty],
      [llvm_i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_sm_smax_i64 : Intrinsic<[llvm_i64_ty],
      [llvm_i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_sm_umin_i64 : Intrinsic<[llvm_i64_ty],
      [llvm_i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_sm_umax_i64 : Intrinsic<[llvm_i64_ty],
      [llvm_i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;

  // Full-width raw SM bitwise RMW/swap: offset, i64 data -> old i64.
  // Ordering and address-space identity remain the same limited raw contract.
  def int_lggpu_atomic_sm_and_i64 : Intrinsic<[llvm_i64_ty],
      [llvm_i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_sm_or_i64 : Intrinsic<[llvm_i64_ty],
      [llvm_i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_sm_xor_i64 : Intrinsic<[llvm_i64_ty],
      [llvm_i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_sm_swap_i64 : Intrinsic<[llvm_i64_ty],
      [llvm_i32_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;

  // Native bitwise RMW/swap have the same offset,data -> old-word contract.
  def int_lggpu_atomic_sm_and_i32 : Intrinsic<[llvm_i32_ty],
      [llvm_i32_ty, llvm_i32_ty], [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_sm_or_i32 : Intrinsic<[llvm_i32_ty],
      [llvm_i32_ty, llvm_i32_ty], [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_sm_xor_i32 : Intrinsic<[llvm_i32_ty],
      [llvm_i32_ty, llvm_i32_ty], [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_sm_swap_i32 : Intrinsic<[llvm_i32_ty],
      [llvm_i32_ty, llvm_i32_ty], [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;

  // Reserved diagnostic declarations: GT failed KCD with overlapping and
  // distinct old-value layouts; LT failed with a distinct layout. These IDs
  // are rejected by UnmodelledCheck and have no instruction selector.
  def int_lggpu_atomic_sm_cmpswap_gt_f32 : Intrinsic<[llvm_float_ty],
      [llvm_i32_ty, llvm_float_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_sm_cmpswap_lt_f32 : Intrinsic<[llvm_float_ty],
      [llvm_i32_ty, llvm_float_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;

  // Native SM compare-exchange: offset, compare, replacement -> old word.
  // Compare and replacement are distinct logical operands even when a probe
  // aliases their registers. Keep the memory chain and convergence boundary;
  // this is not LLVM/OpenCL local-pointer cmpxchg or a general ordering claim.
  // Complete compare and replacement pairs, with a complete old-value result.
  def int_lggpu_atomic_sm_cmpswap_i64 : Intrinsic<[llvm_i64_ty],
      [llvm_i32_ty, llvm_i64_ty, llvm_i64_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_sm_cmpswap_i32 : Intrinsic<[llvm_i32_ty],
      [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;

  // SUB returns old and writes old-data.
  // Arithmetic wraps modulo 2^32; neither adds LLVM atomic ordering semantics.
  def int_lggpu_atomic_sm_sub_i32 : Intrinsic<[llvm_i32_ty],
      [llvm_i32_ty, llvm_i32_ty], [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Reverse subtract expands to an integer compare-exchange retry loop.
  // The native RSUB row remains unselected after its KCD counterexamples.
  def int_lggpu_atomic_sm_rsub_i32 : Intrinsic<[llvm_i32_ty],
      [llvm_i32_ty, llvm_i32_ty], [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;

  // Integer min/max compare old and data in the named signedness.
  // They return old and write the selected word at the native byte offset.
  def int_lggpu_atomic_sm_smin_i32 : Intrinsic<[llvm_i32_ty],
      [llvm_i32_ty, llvm_i32_ty], [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_sm_smax_i32 : Intrinsic<[llvm_i32_ty],
      [llvm_i32_ty, llvm_i32_ty], [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_sm_umin_i32 : Intrinsic<[llvm_i32_ty],
      [llvm_i32_ty, llvm_i32_ty], [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_sm_umax_i32 : Intrinsic<[llvm_i32_ty],
      [llvm_i32_ty, llvm_i32_ty], [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;

  // INC writes old+1 below bound, otherwise zero. DEC writes old-1 for
  // 0<old<=bound, otherwise bound. Both return old; bound is unsigned i32.
  def int_lggpu_atomic_sm_inc_i32 : Intrinsic<[llvm_i32_ty],
      [llvm_i32_ty, llvm_i32_ty], [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_atomic_sm_dec_i32 : Intrinsic<[llvm_i32_ty],
      [llvm_i32_ty, llvm_i32_ty], [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;

  // Scalar immediate subtract-with-borrow. The middle argument is a full
  // 32-bit literal; borrow is a word interpreted as (borrow != 0), not &1.
  // Data and borrow must be explicit read.first.lane results. Selection
  // stages the word through a scalar MOV and glues it to the SCC consumer.
  // Reverse form computes literal-data-borrow. Neither returns borrow-out.
  def int_lggpu_subb_imm_i32 : Intrinsic<[llvm_i32_ty],
      [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
      [IntrNoMem, IntrWillReturn, ImmArg<ArgIndex<1>>]>;
  def int_lggpu_subbrev_imm_i32 : Intrinsic<[llvm_i32_ty],
      [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
      [IntrNoMem, IntrWillReturn, ImmArg<ArgIndex<1>>]>;

  // Select low/high word of a literal pair with (uniform_index & 1).
  // The index must be an explicit first-active-lane read in this block.
  // This is a value operation, not access to arbitrary physical registers.
  def int_lggpu_extract_sgpr_word : Intrinsic<[llvm_i32_ty],
      [llvm_i64_ty, llvm_i32_ty],
      [IntrNoMem, IntrConvergent, IntrWillReturn, ImmArg<ArgIndex<0>>]>;

  // Untyped immediate equality writes SCC. Materialize its truth as 0/1;
  // do not expose or assume SCC's undocumented full-width representation.
  // Data must come from a same-block explicit first-active-lane read.
  def int_lggpu_legacy_eq_imm_i32 : Intrinsic<[llvm_i32_ty],
      [llvm_i32_ty, llvm_i32_ty],
      [IntrNoMem, IntrConvergent, IntrWillReturn, ImmArg<ArgIndex<1>>]>;

  // RD8=SCC legacy register comparison: captured inequality truth, 0/1.
  // Unlike the immediate opcode, equal inputs clear the condition flag.
  // Both words must be explicit same-block first-active-lane results.
  def int_lggpu_legacy_ne_i32 : Intrinsic<[llvm_i32_ty],
      [llvm_i32_ty, llvm_i32_ty],
      [IntrNoMem, IntrConvergent, IntrWillReturn]>;

  // Read the first active lane into the scalar register domain. The selected
  // lane depends on the execution mask, so preserve convergence boundaries.
  def int_lggpu_read_first_lane : Intrinsic<[llvm_i32_ty], [llvm_i32_ty],
      [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  // Read both words with the same active mask into one scalar pair.
  def int_lggpu_read_first_lane_i64 : Intrinsic<[llvm_i64_ty], [llvm_i64_ty],
      [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  // Hardware lane identifier. It depends on the executing lane, so callers
  // must not move it across convergence boundaries as a uniform constant.
  // A chain preserves its order relative to explicit execution-mask writes.
  // Native OpenCL v3 launch geometry, supplied by the runtime in v120-v126.
  // This is a software ABI, not a read of an undocumented hardware register.
  def int_lggpu_opencl_geometry : Intrinsic<[llvm_i32_ty], [llvm_i32_ty],
      [IntrNoMem, IntrWillReturn, ImmArg<ArgIndex<0>>]>;
  // One 64-bit word of the kernel argument record.  Same contract as the
  // geometry record: host-written, read-only while the kernel runs, so a read
  // is loop invariant and the work-group loop can hoist it (journal section 60).
  def int_lggpu_opencl_kernarg : Intrinsic<[llvm_i64_ty], [llvm_i32_ty],
      [IntrNoMem, IntrWillReturn, ImmArg<ArgIndex<0>>]>;
  // The wave lane number. It keeps the chained form the selector implements
  // (V_THREADID_U32 takes the DAG chain so a mask change stays ordered before
  // the read); the work-group loop hoists the call itself, see
  // LGGPUNativeGroupLoop, because the value is per-wave state and every group
  // in the loop would otherwise rebuild the lane and its remainder by hand.
  def int_lggpu_thread_id : Intrinsic<[llvm_i32_ty], [],
      [IntrNoMem, IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // The value the dispatch preloads into v0.  Lowered to a copy of the physical
  // v0 anchored at the entry node, with the register marked live-in, so nothing
  // can clobber it before the read.
  //
  // On this machine that value is the **wave lane, 0..31**: measured on hardware,
  // a 256-thread group's eight waves all read 0..31, and v_threadid_u32 returns
  // the same range.  No register exposes a group-wide work-item id or a wave
  // index within the group, so anything that needs one has to claim it from a
  // kernel-argument table -- which is what the vendor's own kernels do.  This
  // intrinsic therefore yields the local id, and a spill layout that keys on it
  // collides across waves; see the flag's comment in LGGPUInstrInfo.cpp.
  def int_lggpu_workitem_id : Intrinsic<[llvm_i32_ty], [],
      [IntrNoMem, IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Explicit native P0 state change. Callers must restore the entry mask
  // before returning or consuming an interface configured for that mask.
  // The literal form makes the exact transition visible in emitted code.
  def int_lggpu_set_exec_mask : Intrinsic<[], [llvm_i32_ty],
      [IntrNoMem, IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Native 8816 MMA with an explicit zero accumulator. A/B each occupy
  // four consecutive words; reserve the result quad even though only its
  // first two channels have established values.
  foreach A = ["i8", "u8"] in {
    foreach B = ["i8", "u8"] in {
      def int_lggpu_mma_8816_#A#_#B#_zero :
        Intrinsic<[llvm_v4i32_ty], [llvm_v4i32_ty, llvm_v4i32_ty],
                  [IntrNoMem, IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
    }
  }
  // Conservative 323216 boundary: constant repeated-word A/B, C=A, channel
  // zero only. Mixed words are rejected: their layout remains unknown. The selected
  // pseudo destroys all VGPR state, rather than inventing a result-window
  // width from the mnemonic. Callers cannot keep unrelated vectors across it.
  foreach A = ["i8", "u8"] in {
    foreach B = ["i8", "u8"] in {
      def int_lggpu_mma_323216_#A#_#B#_acc :
        Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty, llvm_v4i32_ty, llvm_v4i32_ty],
                  [IntrNoMem, IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
    }
  }
  // In-place 323216 accumulation. The hardware's accumulator is a 32-word
  // window and the destination is that same window, so successive calls add
  // into it instead of reading a 4-word C. The zero form initialises the whole
  // window; the accumulate form keeps A/B as the same constant 4-word windows
  // the C=A form accepts and returns window word zero.
  def int_lggpu_mma_323216_acc_zero :
      Intrinsic<[], [], [IntrNoMem, IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Define the whole 32-word accumulator window from one constant word with
  // ordinary register writes. This is not a tensor-unit operation, so it gives
  // the window a defined value without the faulting zero form. Needed because
  // the window form declares Uses V64..V95 and nothing defined them, so
  // -verify-machineinstrs rejected every window call (D25).
  def int_lggpu_mma_323216_acc_fill :
      Intrinsic<[], [llvm_i32_ty],
                [IntrNoMem, IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  foreach A = ["i8", "u8"] in {
    foreach B = ["i8", "u8"] in {
      def int_lggpu_mma_323216_#A#_#B#_acc_win :
        Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty, llvm_v4i32_ty],
                  [IntrNoMem, IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
    }
  }
  // Read one more word of the fixed accumulator window V64..V95 after an
  // accumulate. The window form returns word zero only; the layout measured in
  // loonggpu-re/authority/lg200/encoding.md (row = reg/8, col = (reg%8)/2,
  // all 32 dwords distinct, one MMA = 32x32x16) needs the other 31 words to
  // reach the kernel. The index must be a constant so the register is fixed at
  // selection time, and the call is side-effecting so its chain lands after the
  // MMA that produced the window.
  def int_lggpu_mma_323216_acc_win_word :
      Intrinsic<[llvm_i32_ty], [llvm_i32_ty],
                [IntrNoMem, IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // The same operations against the second accumulator window at V96..V127.
  // The ISA takes the accumulator base from GA11, so a second window needs no
  // encoding change at all; see the MMA323216AccWin2 comment in
  // LGGPUInstructions.td for why two windows are the point.
  def int_lggpu_mma_323216_acc_win2_zero :
      Intrinsic<[], [], [IntrNoMem, IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_mma_323216_acc_win2_fill :
      Intrinsic<[], [llvm_i32_ty],
                [IntrNoMem, IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  foreach A2 = ["i8", "u8"] in {
    foreach B2 = ["i8", "u8"] in {
      def int_lggpu_mma_323216_#A2#_#B2#_acc_win2 :
        Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty, llvm_v4i32_ty],
                  [IntrNoMem, IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
    }
  }
  def int_lggpu_mma_323216_acc_win2_word :
      Intrinsic<[llvm_i32_ty], [llvm_i32_ty],
                [IntrNoMem, IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Windows three and four, at V128 and V160. int8 x int8 with an int32
  // accumulator is the variant the probe kernels use, so only that one is
  // exposed here.
  foreach W = [3, 4] in {
    def int_lggpu_mma_323216_acc_win#W#_zero :
        Intrinsic<[], [], [IntrNoMem, IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
    def int_lggpu_mma_323216_acc_win#W#_fill :
        Intrinsic<[], [llvm_i32_ty],
                  [IntrNoMem, IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
    def int_lggpu_mma_323216_i8_i8_acc_win#W :
        Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty, llvm_v4i32_ty],
                  [IntrNoMem, IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
    def int_lggpu_mma_323216_u8_u8_acc_win#W :
        Intrinsic<[llvm_i32_ty], [llvm_v4i32_ty, llvm_v4i32_ty],
                  [IntrNoMem, IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
    def int_lggpu_mma_323216_acc_win#W#_word :
        Intrinsic<[llvm_i32_ty], [llvm_i32_ty],
                  [IntrNoMem, IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  }
  def int_lggpu_barrier : Intrinsic<[], [],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // OpenCL work-group synchronization under the explicit single-wave ABI.
  // Default memory effects intentionally block memory motion across phases.
  // This is separate from the raw ISA barrier intrinsic: the software local
  // pool is flat-backed and needs memory completion, not guessed LDS state.
  def int_lggpu_opencl_barrier : Intrinsic<[], [],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Native per-lane mask-count operation, not generic ctpop. Preserve
  // convergence boundaries: the result may depend on the executing lane
  // and mask context. KCD currently validates lane zero only.
  def int_lggpu_mbcnt : Intrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty],
                                  [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  // Observe instruction position and emit one explicit padding word. Keep
  // both ordered and observable: merging GETPC calls or deleting a NOP would
  // change the position being observed, even though neither accesses memory.
  def int_lggpu_getpc : Intrinsic<[llvm_i64_ty], [],
                                 [IntrNoMem, IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_nop : Intrinsic<[], [],
                               [IntrNoMem, IntrHasSideEffects, IntrConvergent, IntrWillReturn]>;
  // Explicit native constant-predicate compares. The last i32 argument is
  // 0 (always false) or 1 (always true). Return the comparison mask AND P0,
  // not an unconstrained mask containing inactive lanes. The immediate forms
  // require a constant RHS. Generic comparisons still fold normally.
  def int_lggpu_cmp_constant_i16 : Intrinsic<[llvm_i32_ty],
      [llvm_i16_ty, llvm_i16_ty, llvm_i32_ty], [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_cmp_constant_u16 : Intrinsic<[llvm_i32_ty],
      [llvm_i16_ty, llvm_i16_ty, llvm_i32_ty], [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_cmp_constant_i32 : Intrinsic<[llvm_i32_ty],
      [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty], [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_cmp_constant_u32 : Intrinsic<[llvm_i32_ty],
      [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty], [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_cmp_constant_i64 : Intrinsic<[llvm_i32_ty],
      [llvm_i64_ty, llvm_i64_ty, llvm_i32_ty], [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_cmp_constant_u64 : Intrinsic<[llvm_i32_ty],
      [llvm_i64_ty, llvm_i64_ty, llvm_i32_ty], [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_cmp_constant_f16 : Intrinsic<[llvm_i32_ty],
      [llvm_half_ty, llvm_half_ty, llvm_i32_ty], [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_cmp_constant_f32 : Intrinsic<[llvm_i32_ty],
      [llvm_float_ty, llvm_float_ty, llvm_i32_ty], [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_cmp_constant_f64 : Intrinsic<[llvm_i32_ty],
      [llvm_double_ty, llvm_double_ty, llvm_i32_ty], [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_cmp_constant_imm_i16 : Intrinsic<[llvm_i32_ty],
      [llvm_i16_ty, llvm_i16_ty, llvm_i32_ty], [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_cmp_constant_imm_u16 : Intrinsic<[llvm_i32_ty],
      [llvm_i16_ty, llvm_i16_ty, llvm_i32_ty], [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_cmp_constant_imm_i32 : Intrinsic<[llvm_i32_ty],
      [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty], [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_cmp_constant_imm_u32 : Intrinsic<[llvm_i32_ty],
      [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty], [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_cmp_constant_imm_f16 : Intrinsic<[llvm_i32_ty],
      [llvm_half_ty, llvm_half_ty, llvm_i32_ty], [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_cmp_constant_imm_f32 : Intrinsic<[llvm_i32_ty],
      [llvm_float_ty, llvm_float_ty, llvm_i32_ty], [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  // Scalar bit-mask utilities. The argument must come directly from
  // read.first.lane; a varying i32 is not implicitly made uniform. QUADMASK
  // compresses eight nonzero nibbles to bits 0..7, WQM expands each nonzero
  // nibble to 0xf. These return values, not execution-mask state changes.
  def int_lggpu_quadmask_i32 : Intrinsic<[llvm_i32_ty], [llvm_i32_ty],
                                       [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  def int_lggpu_wqm_i32 : Intrinsic<[llvm_i32_ty], [llvm_i32_ty],
                                  [IntrNoMem, IntrConvergent, IntrWillReturn]>;
  // Native trigonometric estimates. The input is a fraction of a full turn
  // (1.0 means 2*pi radians), not the radians accepted by llvm.sin/llvm.cos.
  // These expose the hardware operation without promising IEEE accuracy or
  // a software range reduction for large/non-finite inputs.
  def int_lggpu_sin_turns_f32 : Intrinsic<[llvm_float_ty], [llvm_float_ty],
                                        [IntrNoMem, IntrWillReturn]>;
  def int_lggpu_cos_turns_f32 : Intrinsic<[llvm_float_ty], [llvm_float_ty],
                                        [IntrNoMem, IntrWillReturn]>;
  // Three-input max/min in one row (v_max3_f32 / v_min3_f32).  These are the
  // hardware rows, NOT a folding of two minnum/maxnum calls: the ISA records that
  // the row flushes a denormal candidate to a signed zero before comparing, so a
  // denormal can never win against an equally-signed normal zero.  A caller that
  // asks for these accepts that behaviour; the selector must not synthesize them
  // from maxnum chains it was not asked to replace (journal section 296).
  def int_lggpu_max3_f32 : Intrinsic<[llvm_float_ty],
      [llvm_float_ty, llvm_float_ty, llvm_float_ty],
      [IntrNoMem, IntrSpeculatable, IntrWillReturn]>;
  def int_lggpu_min3_f32 : Intrinsic<[llvm_float_ty],
      [llvm_float_ty, llvm_float_ty, llvm_float_ty],
      [IntrNoMem, IntrSpeculatable, IntrWillReturn]>;
  // Middle of three (v_med3_f32).  Same row shape and the same denormal caveat as
  // max3/min3 above.  It has no LLVM IR spelling at all -- a median is not
  // expressible with cmp/select without either duplicating a comparison or changing
  // the denormal behaviour -- so an explicit intrinsic is the only route to it.
  def int_lggpu_med3_f32 : Intrinsic<[llvm_float_ty],
      [llvm_float_ty, llvm_float_ty, llvm_float_ty],
      [IntrNoMem, IntrSpeculatable, IntrWillReturn]>;
  // Native cube-map terms, with coordinates in x,y,z order. Each operation
  // directly selects its native instruction; no generic IEEE expansion is
  // assumed. Finite-input KCD tests pin ties, signed zero and subnormals.
  def int_lggpu_cubema_f32 : Intrinsic<[llvm_float_ty],
      [llvm_float_ty, llvm_float_ty, llvm_float_ty], [IntrNoMem, IntrWillReturn]>;
  def int_lggpu_cubeface_f32 : Intrinsic<[llvm_float_ty],
      [llvm_float_ty, llvm_float_ty, llvm_float_ty], [IntrNoMem, IntrWillReturn]>;
  def int_lggpu_cubes_f32 : Intrinsic<[llvm_float_ty],
      [llvm_float_ty, llvm_float_ty, llvm_float_ty], [IntrNoMem, IntrWillReturn]>;
  def int_lggpu_cubet_f32 : Intrinsic<[llvm_float_ty],
      [llvm_float_ty, llvm_float_ty, llvm_float_ty], [IntrNoMem, IntrWillReturn]>;
  // Async DMA copies between global and workgroup shared memory.
  // Operand 0 (vdata) is a per-lane descriptor VGPR (lane 0/1 = global VA lo/hi,
  // lane 2 = SM byte offset, lane 4 = row bytes, lane 5 = row count, lanes 6..9 = 1,
  // lane 22 = global stride bytes, lane 27 = extent bytes); operand 1 is an 8-bit
  // immediate offset (IMM8). Encoding verified against vendor llvm-mc (vmc) and
  // KCD direct hardware execution (work/fgemm32-pad-20261221.md §21.32).
  def int_lggpu_copy_sm_from_global : Intrinsic<[],
      [llvm_i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn, ImmArg<ArgIndex<1>>]>;
  def int_lggpu_copy_sm_to_global : Intrinsic<[],
      [llvm_i32_ty, llvm_i32_ty],
      [IntrHasSideEffects, IntrConvergent, IntrWillReturn, ImmArg<ArgIndex<1>>]>;
}
