===============================
User Guide for the LGGPU Target
===============================

.. warning::
   Disclaimer: The LGGPU backend is experimental and under active development.
   It is not yet feature complete or ready to be used outside of experimental
   or demonstration contexts.

.. contents::
   :local:

Introduction
============

The LGGPU target implements code generation for the LG200 family of GPUs, a
SIMT (single-instruction, multiple-thread) architecture with a wavefront width
of 32 lanes.  The backend covers two layers:

* an MC layer -- instruction definitions, assembler, disassembler and object
  code emitter -- driving ``llvm-mc``;
* a SelectionDAG-based code generator producing kernel code through ``llc``.

The target is experimental and is not built by default.  To build it, pass
``LGGPU`` in the ``LLVM_EXPERIMENTAL_TARGETS_TO_BUILD`` CMake option::

    cmake -G Ninja -S llvm -B build \
      -DLLVM_TARGETS_TO_BUILD="" \
      -DLLVM_EXPERIMENTAL_TARGETS_TO_BUILD="LGGPU"

See :doc:`CMake` for general information on building LLVM.

Target Triples
==============

The architecture name in the triple is ``lggpu``, so a complete triple looks
like ``lggpu-unknown-unknown``.  Only 64-bit addressing is modelled.

The data layout is::

    e-p:64:64-i16:16-i32:32-i64:64-f16:16-f32:32-f64:64-n32-S64

Address spaces
--------------

Programs use address space 1 for global memory accesses.  Address space 0 is
ordinary (generic) memory in the IR sense and is not otherwise special here.

Object files
------------

Objects are ELF64 with ``e_machine = 0x10b`` and ``EI_OSABI`` left at 0
(System V).  Relocations are limited to those a single object can resolve
locally; external linking relocations are not part of the current ABI.

Subtarget features
==================

The ``-mcpu`` values ``lg200`` and ``lg210`` are accepted, and the
corresponding ``+lg200`` / ``+lg210`` subtarget features select the ISA
version.  Both currently share one scheduling model.

Instruction Set
===============

Registers
---------

The register file consists of 256 vector general-purpose registers
(``v0``..``v255``), 256 scalar registers (``s0``..``s255``), four predicates
(``p0``..``p3``) and the read-only zero register ``zero``.  The carry state of
an add or subtract is a scalar register, printed ``vcc(sN)``.

Tuples of adjacent registers name their base register: ``v0-v1`` is a pair,
``v0-v3`` a quad.  For memory operations the base must be even.  That invariant
is carried by a dedicated register class rather than by the encoder, so the
register allocator is what enforces it.

Assembly syntax
---------------

Mnemonics use underscores (``v_add_i32``), not the dotted form found in some
vendor tools.  An instruction names its predicate first, then its destination,
then its sources::

    check k vm vs sm
    v_mov_imm_b32 p0, v0, 0x5a5a5a5a
    s_mov_imm_b32 (scc) s0, 0x00000010
    v_add_i32 p0, v2, v0, v1, vcc(s102)

The ``check k vm vs sm`` instruction waits for completion of the memory classes
named by its operand mask; it is emitted before a value that depends on an
asynchronous access.

Calling convention
==================

Kernel arguments are passed in ``v0``..``v7``.  A 64-bit argument occupies an
even-based pair and its odd half is reserved, so a following 32-bit argument
cannot overlap it.  Return values use the same assignment.  Arguments that do
not fit are passed on the stack.

The ``v0`` register also receives the lane index preloaded by the dispatch, so
a function that reads it reserves it from the register allocator.

Intrinsics
==========

Target-specific intrinsics are declared in
``llvm/include/llvm/IR/IntrinsicsLGGPU.td``.  They cover operations with no
equivalent generic IR expression, such as the matrix-multiply rows, the raw
buffer-descriptor reads and the explicit execution-mask manipulation.  Their
signatures are spelled out in that file; each one documents the hardware
operation it lowers to.

The backend refuses IR it does not model rather than selecting a wrong
instruction.  A call to an unsupported construct fails compilation with a
diagnostic naming the construct.

Writing kernels in IR
=====================

A kernel is a function with the ``spir_kernel`` calling convention.  Work-group
width, when it is known at compile time, is recorded as the
``reqd_work_group_size`` metadata node; the spill layout reads it from there.

Not every construct is modelled.  The backend rejects, among others, dynamic
stack allocation, dynamic vector indexing, and atomics whose scope or ordering
it cannot honour.  These refusals are deliberate and tested: an unsupported
shape fails loudly instead of producing plausible but wrong code.

Known limitations
=================

* The code generator targets straight-line kernels with simple control flow.
  Divergent control flow is handled conservatively, and the predication pass
  that would convert small diamonds is off by default.
* Register spilling is modelled for a single wave (32 lanes) per work-group.
  A wider group is refused unless the layout is asked for explicitly, and that
  layout needs a per-wave address key which this architecture does not provide
  through any register.
* Only the calls and intrinsics listed in ``IntrinsicsLGGPU.td`` and the
  OpenCL lowering are modelled; everything else is rejected at compile time.

Test coverage
=============

``llvm/test/CodeGen/LGGPU`` holds code-generation tests and
``llvm/test/MC/LGGPU`` holds assembler, disassembler and object-file tests.
The MC tests are the acceptance gate for the encoding layer and cover the
whole instruction catalog.
