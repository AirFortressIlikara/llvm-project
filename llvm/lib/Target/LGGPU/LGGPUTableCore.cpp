// LGGPUTableCore.cpp -- table-driven semantic core for the LG200 MC layer.
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The four MC components (AsmParser, InstPrinter, MCCodeEmitter, Disassembler)
// all route through this file so they cannot diverge.  Field semantics mirror
// the reference implementation in the public ISA repository codec
// (code/lg200/gpu/codec/codec.cpp); tools/check_corpus.py cross-checks the two
// at corpus scale as a hard gate.
#include "LGGPUTableCore.h"

#include "generated/LGGPUTables.inc"

#include "TargetInfo/LGGPUTargetInfo.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

#include <cctype>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>

using namespace llvm;

namespace lgpu {
namespace {

// MCOperand sentinel for a rule slot that is not printed (zero vector sources,
// omit-zero modifiers).  INT64_MIN is outside every valid operand domain
// (immediates are 32-bit patterns or small inline ints; i(-1) is -1).
constexpr int64_t kOmitted = INT64_MIN;
// Reserved-encoding placeholder texts (decode-side only; see Opd::Kind::Raw).
constexpr int64_t kRawInlineReserved = INT64_MIN + 1;
constexpr int64_t kRawReserved = INT64_MIN + 2;
constexpr int64_t kRawInvalid = INT64_MIN + 3;

std::map<std::string, unsigned> g_rowByName;
std::vector<unsigned> g_rowByOpcode;
std::map<std::string, unsigned> g_regByName;
std::vector<std::string> g_regText;
std::once_flag g_initOnce;

std::string upperMnemonic(const char *m) {
  std::string s;
  for (const char *p = m; *p; ++p)
    s += (char)(*p == '_' ? '_' : std::toupper((unsigned char)*p));
  return s;
}

uint32_t fieldMask(unsigned bits) {
  return bits >= 32 ? 0xffffffffu : ((1u << bits) - 1u);
}

uint32_t extractField(const GenField &f, uint32_t lo, uint32_t hi) {
  uint32_t v = (lo >> f.lo_shift) & fieldMask(f.lo_bits);
  v |= ((hi >> f.hi_shift) & fieldMask(f.hi_bits)) << f.lo_bits;
  return v;
}

/// True when `value` can be written into a field of `bits` bits without losing
/// information, either as an unsigned or as a sign-extended negative number.
///
/// Both spellings occur: an immediate arrives as a uint32, so `-1` is 0xffffffff
/// and has to be accepted for a 16-bit field (it is written as 0xffff), while
/// `0x800` must *not* be accepted for an 11-bit one -- it would encode exactly
/// like 0.  This is what the text parser uses to refuse a written literal that
/// cannot be represented; `insertField` itself stays lenient on purpose (see the
/// note there).
bool immediateFitsField(uint32_t value, unsigned bits) {
  if (bits >= 32)
    return true;
  const uint32_t m = fieldMask(bits);
  if ((value & ~m) == 0)
    return true;
  const int32_t s = (int32_t)value;
  const int32_t smin = -int32_t(1u << (bits - 1));
  const int32_t smax = int32_t(m >> 1);
  return s >= smin && s <= smax;
}

/// Bit width of the field a rule writes, or 0 when it is not a plain integer
/// rule.  Used only by the parser, to refuse a written literal that cannot fit.
unsigned ruleWidth(RuleSem sem) {
  switch (sem) {
  case RuleSem::Immediate8:
  case RuleSem::GeneralSource8:
  case RuleSem::OffsetSource8:
  case RuleSem::SccSource8:
  case RuleSem::ScalarCmp8:
    return 8;
  case RuleSem::Immediate12:
    return 12;
  case RuleSem::GeneralSource11:
    return 11;
  case RuleSem::Immediate16:
    return 16;
  case RuleSem::Immediate20:
    return 20;
  case RuleSem::Immediate23:
    return 23;
  case RuleSem::Immediate32:
    return 32;
  case RuleSem::Immediate40:
    return 40;
  default:
    return 0;
  }
}

void insertField(const GenField &f, uint32_t value, uint32_t &lo,
                 uint32_t &hi) {
  // Deliberately lenient: this masks `value` down to the field width, and the
  // selector relies on it.  The buffer rows take a vector descriptor in an
  // 8-bit GJ8 field, and the general-source encoding of that descriptor is
  // 0x100 + regno, so V0 arrives as 0x100 and is written as 0x00 -- which is
  // the correct vector register number in this field's own space.  Refusing
  // every overflowing value here would reject that shape.
  //
  // What must not be lenient is a *written* literal, because there the upper
  // bits are the programmer's intent rather than an encoding convention: the
  // parser refuses those (see parseOperandText).  Before that check existed,
  // `v_and_b32 p0, v0, v1, 0x800` and `..., 0x0` encoded to the same bytes.
  const uint32_t lm = fieldMask(f.lo_bits);
  lo &= ~(lm << f.lo_shift);
  lo |= (value & lm) << f.lo_shift;
  const uint32_t hm = fieldMask(f.hi_bits);
  hi &= ~(hm << f.hi_shift);
  hi |= (((value >> f.lo_bits) & hm) << f.hi_shift);
}

const GenField *findField(const GenRow &row, const char *name) {
  for (unsigned i = 0; i < row.field_count; ++i)
    if (std::strcmp(row.fields[i].name, name) == 0)
      return &row.fields[i];
  // Tuple variants: VD8 resolves VD8x2 etc. (mirror codec field_index).
  for (unsigned i = 0; i < row.field_count; ++i)
    if (std::strncmp(row.fields[i].name, name, std::strlen(name)) == 0 &&
        row.fields[i].name[std::strlen(name)] == 'x')
      return &row.fields[i];
  return nullptr;
}

// ---- inline constants (mirror codec inline_encode/inline_decode) ----------
bool inlineEncode(const Opd &op, uint32_t &value) {
  if (op.kind == Opd::Kind::InlineInt) {
    const int32_t n = (int32_t)op.value;
    if (n >= 1 && n <= 64) {
      value = 0x9fu + (uint32_t)n;
      return true;
    }
    if (n >= -16 && n <= -1) {
      value = 0xdfu + (uint32_t)(-n);
      return true;
    }
    return false;
  }
  if (op.kind == Opd::Kind::InlineFloat) {
    static const uint32_t kFloat[11] = {
        0x3f000000u, 0xbf000000u, 0x3f800000u, 0xbf800000u, 0x40000000u,
        0xc0000000u, 0x40800000u, 0xc0800000u, 0x40490fdbu, 0x402df854u,
        0x3e22f983u};
    for (unsigned k = 0; k < 11; ++k)
      if (op.value == kFloat[k]) {
        value = 0xf0u + k;
        return true;
      }
  }
  return false;
}

bool inlineDecode(uint32_t value, Opd &op) {
  if (value >= 0xa0u && value <= 0xdfu) {
    op.kind = Opd::Kind::InlineInt;
    op.value = value - 0x9fu;
    return true;
  }
  if (value >= 0xe0u && value <= 0xefu) {
    op.kind = Opd::Kind::InlineInt;
    op.value = 0x100000000u - (value - 0xdfu);
    return true;
  }
  static const uint32_t kFloat[11] = {
      0x3f000000u, 0xbf000000u, 0x3f800000u, 0xbf800000u, 0x40000000u,
      0xc0000000u, 0x40800000u, 0xc0800000u, 0x40490fdbu, 0x402df854u,
      0x3e22f983u};
  for (unsigned k = 0; k < 11; ++k)
    if (value == 0xf0u + k) {
      op.kind = Opd::Kind::InlineFloat;
      op.value = kFloat[k];
      return true;
    }
  return false;
}

bool isVecField(const GenRule &r) {
  return r.sem == RuleSem::VectorDest8 || r.sem == RuleSem::VectorSource8;
}

// ---- per-rule encode (mirror codec encode_field_value) ---------------------
bool encodeRule(const GenRow &row, const GenRule &r, const Opd &op,
                uint32_t &value, std::string &err) {
  const auto fail = [&](const char *why) {
    err = std::string("operand for field ") + r.field + ": " + why;
    return false;
  };
  // Omitted slots: vec fields encode the zero selector, modifiers encode 0.
  if (op.kind == Opd::Kind::Omitted) {
    value = isVecField(r) ? 102u : 0u;
    return true;
  }
  switch (r.sem) {
  case RuleSem::Predicate2:
    if (op.kind != Opd::Kind::Reg || op.reg_no < regNoForName("P0") ||
        op.reg_no > regNoForName("P3"))
      return fail("expected predicate p0-p3");
    value = op.reg_no - regNoForName("P0");
    return true;
  case RuleSem::VectorDest8:
  case RuleSem::VectorSource8: {
    if (op.kind != Opd::Kind::Reg)
      return fail("expected vector register");
    const unsigned v0 = regNoForName("V0");
    if (op.reg_no == regNoForName("ZERO")) {
      value = 102;
      return true;
    }
    if (op.reg_no < v0 || op.reg_no - v0 > 255)
      return fail("register not allowed in vector field");
    if (op.reg_no - v0 > 256u - static_cast<unsigned>(r.tuple))
      return fail("vector register tuple out of 8-bit range");
    value = op.reg_no - v0;
    return true;
  }
  case RuleSem::GeneralSource11:
  case RuleSem::GeneralSource8:
    if (op.kind == Opd::Kind::Imm) {
      // Reserved-encoding passthrough: values outside the register / inline
      // spaces decode to raw immediates (mirror decodeRule), and must
      // re-assemble to the identical field bits for corpus round trips.
      value = op.value;
      return true;
    }
    if (op.kind == Opd::Kind::InlineInt || op.kind == Opd::Kind::InlineFloat) {
      if (!inlineEncode(op, value))
        return fail("reserved inline constant encoding");
      return true;
    }
    if (op.kind != Opd::Kind::Reg)
      return fail("expected register or inline constant source");
    if (op.reg_no == regNoForName("ZERO")) {
      value = 102;
      return true;
    }
    if (op.reg_no == regNoForName("SCC"))
      return fail("SCC not allowed in general source");
    // 0x7c..0x7f: predicates share the 8-bit source window (the ISA codec's
    // RegClass::Predicate -> 0x7c + index; the vendor accepts
    // `s_and.b32 s1, p0, s6, scc`).  This must precede the scalar branch,
    // whose range is capped at s101.  See encoding.md 4c.
    if (op.reg_no >= regNoForName("P0") && op.reg_no <= regNoForName("P3")) {
      value = 0x7cu + (op.reg_no - regNoForName("P0"));
      return true;
    }
    {
      const unsigned v0 = regNoForName("V0");
      const unsigned s0 = regNoForName("S0");
      if (op.reg_no >= v0 && op.reg_no - v0 <= 255) {
        if (op.reg_no - v0 > 256u - static_cast<unsigned>(r.tuple))
          return fail("vector register tuple out of source range");
        value = 256u + (op.reg_no - v0);
        return true;
      }
      if (op.reg_no >= s0 && op.reg_no - s0 <= 255) {
        if (op.reg_no - s0 > 101)
          return fail("scalar source index out of range "
                      "(inline-constant space reserved)");
        value = op.reg_no - s0;
        return true;
      }
    }
    return fail("register class not allowed in general source");
  case RuleSem::Scalar8:
    if (op.kind != Opd::Kind::Reg)
      return fail("expected scalar register");
    if (op.reg_no == regNoForName("ZERO")) {
      value = 102;
      return true;
    }
    // 0x7c..0x7f are the predicate registers p0..p3, not s124..s127.
    // The ISA codec's encoder already does this (RegClass::Predicate ->
    // 0x7c + index); this port had dropped the branch, so `czb p0, ...` and
    // `s_and_b32 (scc) p1, p0, s6` were rejected with "register class not
    // allowed in scalar field" although the vendor assembler accepts them.
    // See loonggpu-re/authority/lg200/encoding.md 4c.
    if (op.reg_no >= regNoForName("P0") && op.reg_no <= regNoForName("P3")) {
      value = 0x7cu + (op.reg_no - regNoForName("P0"));
      return true;
    }
    {
      const unsigned s0 = regNoForName("S0");
      if (op.reg_no < s0 || op.reg_no - s0 > 255)
        return fail("register class not allowed in scalar field");
      // 124..127 encode the predicates, so a scalar spelled there would be
      // indistinguishable from p0..p3 (mirrors the ISA codec; the vendor
      // assembler rejects s124/s125 in this field).
      if (op.reg_no - s0 >= 0x7cu && op.reg_no - s0 <= 0x7fu)
        return fail("scalar index collides with the predicate encoding");
      value = op.reg_no - s0;
    }
    return true;
  case RuleSem::ScalarCmp8:
    if (op.kind != Opd::Kind::Reg)
      return fail("expected scalar register, SCC or zero");
    if (op.reg_no == regNoForName("SCC")) {
      value = 0x80;
      return true;
    }
    if (op.reg_no == regNoForName("ZERO")) {
      value = 102;
      return true;
    }
    {
      const unsigned s0 = regNoForName("S0");
      if (op.reg_no < s0 || op.reg_no - s0 > 0x80)
        return fail("register class not allowed in cmp field");
      value = op.reg_no - s0;
    }
    return true;
  case RuleSem::ScalarQuad8: {
    if (op.kind != Opd::Kind::Reg)
      return fail("expected scalar register quad");
    const unsigned s0 = regNoForName("S0");
    if (op.reg_no < s0 || op.reg_no - s0 > 255)
      return fail("register class not allowed in quad field");
    value = op.reg_no - s0;
    return true;
  }
  case RuleSem::OffsetSource8:
    if (op.kind == Opd::Kind::Imm) {
      value = op.value;
      return true;
    }
    if (op.kind == Opd::Kind::InlineInt || op.kind == Opd::Kind::InlineFloat) {
      if (!inlineEncode(op, value))
        return fail("reserved inline constant encoding");
      return true;
    }
    if (op.kind != Opd::Kind::Reg)
      return fail("expected register or inline constant source");
    if (op.reg_no == regNoForName("ZERO")) {
      value = 102;
      return true;
    }
    {
      const unsigned s0 = regNoForName("S0");
      if (op.reg_no < s0 || op.reg_no - s0 > 255)
        return fail("register class not allowed in offset source");
      value = op.reg_no - s0;
    }
    return true;
  case RuleSem::Vcc8:
    if (op.kind != Opd::Kind::Reg)
      return fail("expected vcc register");
    if (op.reg_no == regNoForName("ZERO")) {
      value = 102;
      return true;
    }
    {
      const unsigned s0 = regNoForName("S0");
      if (op.reg_no < s0 || op.reg_no - s0 > 255)
        return fail("vcc field requires vcc(sN)");
      value = op.reg_no - s0;
    }
    return true;
  case RuleSem::SccSource8:
    if (op.kind == Opd::Kind::Imm) {
      value = op.value;
      return true;
    }
    if (op.kind == Opd::Kind::InlineInt || op.kind == Opd::Kind::InlineFloat) {
      if (!inlineEncode(op, value))
        return fail("reserved inline constant encoding");
      return true;
    }
    if (op.kind != Opd::Kind::Reg)
      return fail("expected register or inline constant");
    if (op.reg_no == regNoForName("SCC")) {
      value = 0x80;
      return true;
    }
    if (op.reg_no == regNoForName("ZERO")) {
      value = 102;
      return true;
    }
    {
      const unsigned s0 = regNoForName("S0");
      if (op.reg_no < s0 || op.reg_no - s0 > 255)
        return fail("register class not allowed in scc-source");
      value = op.reg_no - s0;
    }
    return true;
  case RuleSem::Immediate32:
    if (op.kind != Opd::Kind::Imm)
      return fail("expected 32-bit immediate");
    value = op.value;
    return true;
  case RuleSem::Immediate40:
    if (op.kind != Opd::Kind::Imm)
      return fail("expected 40-bit immediate");
    value = op.value;
    return true;
  case RuleSem::SioId:
  case RuleSem::SioChannum:
  case RuleSem::SioChan:
    if (op.kind != Opd::Kind::Modifier && op.kind != Opd::Kind::Imm)
      return fail("expected SIO slot operand");
    value = op.value;
    return true;
  case RuleSem::Immediate16:
  case RuleSem::Immediate20:
  case RuleSem::Immediate23:
  case RuleSem::Immediate12:
  case RuleSem::Immediate8:
    if (op.kind != Opd::Kind::Imm)
      return fail("expected immediate");
    value = op.value;
    return true;
  case RuleSem::Modifier:
    if (op.kind == Opd::Kind::Modifier) {
      if (r.modifier == nullptr || op.text != r.modifier)
        return fail("unexpected modifier");
      value = op.value;
    } else {
      value = 0;
    }
    return true;
  }
  return fail("unhandled field semantics");
}

// ---- per-rule decode (mirror codec decode_field_value) ---------------------
Opd decodeRule(const GenRule &r, uint32_t value) {
  Opd op;
  switch (r.sem) {
  case RuleSem::Predicate2:
    op.kind = Opd::Kind::Reg;
    op.reg_no = regNoForName("P0") + (value & 3);
    return op;
  case RuleSem::VectorDest8:
  case RuleSem::VectorSource8:
    if (value == 102) {
      op.kind = Opd::Kind::Omitted;
      return op;
    }
    op.kind = Opd::Kind::Reg;
    op.reg_no = regNoForName("V0") + value;
    return op;
  case RuleSem::GeneralSource11:
  case RuleSem::GeneralSource8:
    if (value >= 0x80u && value <= 0xffu) {
      if (inlineDecode(value, op))
        return op;
      op.kind = Opd::Kind::Raw;
      op.text = "<inline-reserved>";
      return op;
    }
    if (value >= 256 && value < 512) {
      op.kind = Opd::Kind::Reg;
      op.reg_no = regNoForName("V0") + (value - 256);
      return op;
    }
    if (value == 102) {
      op.kind = Opd::Kind::Reg;
      op.reg_no = regNoForName("ZERO");
      return op;
    }
    // 0x7c..0x7f are the predicate registers p0..p3, not reserved values
    // (mirrors the ISA codec's decode after the predicate-overlay fix).
    if (value >= 0x7cu && value <= 0x7fu) {
      op.kind = Opd::Kind::Reg;
      op.reg_no = regNoForName("P0") + (value - 0x7cu);
      return op;
    }
    if (value > 102) {
      op.kind = Opd::Kind::Raw;
      op.text = "<reserved-encoding>";
      return op;
    }
    op.kind = Opd::Kind::Reg;
    op.reg_no = regNoForName("S0") + value;
    return op;
  case RuleSem::Scalar8:
    if (value == 102) {
      op.kind = Opd::Kind::Reg;
      op.reg_no = regNoForName("ZERO");
      return op;
    }
    if (value >= 0x7cu && value <= 0x7fu) {
      op.kind = Opd::Kind::Reg;
      op.reg_no = regNoForName("P0") + (value - 0x7cu);
      return op;
    }
    op.kind = Opd::Kind::Reg;
    op.reg_no = regNoForName("S0") + value;
    return op;
  case RuleSem::ScalarQuad8:
    // No zero special case: the codec prints s(value)-s(value+3) verbatim.
    op.kind = Opd::Kind::Reg;
    op.reg_no = regNoForName("S0") + value;
    return op;
  case RuleSem::ScalarCmp8:
    if (value == 0x80) {
      op.kind = Opd::Kind::Reg;
      op.reg_no = regNoForName("SCC");
      return op;
    }
    if (value == 102) {
      op.kind = Opd::Kind::Reg;
      op.reg_no = regNoForName("ZERO");
      return op;
    }
    if (value > 0x80) {
      op.kind = Opd::Kind::Raw;
      op.text = "<reserved-encoding>";
      return op;
    }
    op.kind = Opd::Kind::Reg;
    op.reg_no = regNoForName("S0") + value;
    return op;
  case RuleSem::SccSource8:
    if (value == 0x80) {
      op.kind = Opd::Kind::Reg;
      op.reg_no = regNoForName("SCC");
      return op;
    }
    if (value == 102) {
      op.kind = Opd::Kind::Reg;
      op.reg_no = regNoForName("ZERO");
      return op;
    }
    if (value >= 0x80u && value <= 0xffu) {
      if (inlineDecode(value, op))
        return op;
      op.kind = Opd::Kind::Raw;
      op.text = "<inline-reserved>";
      return op;
    }
    op.kind = Opd::Kind::Reg;
    op.reg_no = regNoForName("S0") + value;
    return op;
  case RuleSem::OffsetSource8:
    if (value == 102) {
      op.kind = Opd::Kind::Reg;
      op.reg_no = regNoForName("ZERO");
      return op;
    }
    if (value >= 0x80u && value <= 0xffu) {
      if (inlineDecode(value, op))
        return op;
      op.kind = Opd::Kind::Raw;
      op.text = "<inline-reserved>";
      return op;
    }
    op.kind = Opd::Kind::Reg;
    op.reg_no = regNoForName("S0") + value;
    return op;
  case RuleSem::Vcc8:
    // No zero special case: the codec prints vcc(s<value>) verbatim.
    op.kind = Opd::Kind::Reg;
    op.reg_no = regNoForName("S0") + value;
    return op;
  case RuleSem::Immediate32:
  case RuleSem::Immediate40:
  case RuleSem::Immediate23:
    op.kind = Opd::Kind::Imm;
    op.value = value;
    return op;
  case RuleSem::SioId:
  case RuleSem::SioChannum:
  case RuleSem::SioChan:
    op.kind = Opd::Kind::Modifier;
    op.text = r.sem == RuleSem::SioId
                  ? "sio"
                  : (r.sem == RuleSem::SioChannum ? "channum" : "chan");
    op.value = value;
    return op;
  case RuleSem::Immediate16:
  case RuleSem::Immediate12:
  case RuleSem::Immediate20:
  case RuleSem::Immediate8:
    op.kind = Opd::Kind::Imm;
    op.value = value;
    return op;
  case RuleSem::Modifier:
    if (value == 0 && r.omit_zero) {
      op.kind = Opd::Kind::Omitted;
      return op;
    }
    op.kind = Opd::Kind::Modifier;
    op.text = r.modifier ? r.modifier : "";
    op.value = value;
    return op;
  }
  op.kind = Opd::Kind::Imm;
  op.value = value;
  return op;
}

// ---- operand formatting (mirror codec format_operand) ----------------------
std::string formatRegText(const Opd &op, const GenRule &r) {
  char buf[64];
  if (op.reg_no == regNoForName("ZERO"))
    return "zero";
  if (op.reg_no == regNoForName("SCC"))
    return "SCC";
  if (r.sem == RuleSem::Vcc8) {
    std::snprintf(buf, sizeof(buf), "vcc(s%u)",
                  op.reg_no - regNoForName("S0"));
    return buf;
  }
  const unsigned v0 = regNoForName("V0");
  const unsigned s0 = regNoForName("S0");
  const unsigned p0 = regNoForName("P0");
  if (op.reg_no >= p0 && op.reg_no - p0 < 4) {
    std::snprintf(buf, sizeof(buf), "p%u", op.reg_no - p0);
    return buf;
  }
  const bool isvec = op.reg_no >= v0 && op.reg_no - v0 <= 255;
  const unsigned idx = isvec ? (op.reg_no - v0) : (op.reg_no - s0);
  if (r.tuple > 1)
    std::snprintf(buf, sizeof(buf), "%c%u-%c%u", isvec ? 'v' : 's', idx,
                  isvec ? 'v' : 's', idx + r.tuple - 1);
  else
    std::snprintf(buf, sizeof(buf), "%c%u", isvec ? 'v' : 's', idx);
  return buf;
}

std::string formatOpd(const Opd &op, const GenRule &r) {
  char buf[64];
  switch (op.kind) {
  case Opd::Kind::Omitted:
    return "";
  case Opd::Kind::Raw:
    return op.text;
  case Opd::Kind::Reg:
    return formatRegText(op, r);
  case Opd::Kind::Imm:
    switch (r.sem) {
    case RuleSem::Immediate12:
      std::snprintf(buf, sizeof(buf), "0x%03x", op.value);
      break;
    case RuleSem::Immediate16:
      std::snprintf(buf, sizeof(buf), "0x%04x", op.value);
      break;
    case RuleSem::Immediate8:
      std::snprintf(buf, sizeof(buf), "0x%02x", op.value);
      break;
    case RuleSem::Immediate20:
      std::snprintf(buf, sizeof(buf), "0x%05x", op.value);
      break;
    default:
      std::snprintf(buf, sizeof(buf), "0x%08x", op.value);
      break;
    }
    return buf;
  case Opd::Kind::InlineInt:
    std::snprintf(buf, sizeof(buf), "i(%d)", (int32_t)op.value);
    return buf;
  case Opd::Kind::InlineFloat: {
    static const struct {
      uint32_t bits;
      const char *text;
    } kFloats[] = {{0x3f800000u, "1.0"},
                   {0x40000000u, "2.0"},
                   {0xbf800000u, "-1.0"},
                   {0xc0000000u, "-2.0"}};
    for (const auto &e : kFloats)
      if (e.bits == op.value)
        return std::string("f(") + e.text + ")";
    std::snprintf(buf, sizeof(buf), "f(0x%08x)", op.value);
    return buf;
  }
  case Opd::Kind::Modifier:
    if (op.text == "sio") {
      std::snprintf(buf, sizeof(buf), "SIO%u", op.value);
      return buf;
    }
    if (op.text == "channum" || op.text == "chan") {
      std::snprintf(buf, sizeof(buf), "%s(%u)", op.text.c_str(), op.value);
      return buf;
    }
    if (op.text == "dmask") {
      std::string t = "dmask:";
      for (int bit = 3; bit >= 0; --bit)
        t += ((op.value >> bit) & 1u) ? '1' : '0';
      return t;
    }
    if (op.value == 1)
      return op.text;
    std::snprintf(buf, sizeof(buf), "%s(%u)", op.text.c_str(), op.value);
    return buf;
  }
  return "<invalid>";
}

}  // namespace

// --------------------------------------------------------------------------
void initMaps(const MCSubtargetInfo &STI) {
  std::call_once(g_initOnce, [&]() {
    std::unique_ptr<MCInstrInfo> mii(getTheLGGPUTarget().createMCInstrInfo());
    std::unique_ptr<MCRegisterInfo> mri(
        getTheLGGPUTarget().createMCRegInfo(STI.getTargetTriple()));
    for (unsigned r = 0; r < kGenRowCount; ++r)
      g_rowByName[kGenRows[r].mnemonic] = r;
    g_rowByOpcode.assign(mii->getNumOpcodes(), ~0u);
    for (unsigned op = 0; op < mii->getNumOpcodes(); ++op) {
      // Def names are uppercased mnemonics; map back through the row table.
      for (unsigned r = 0; r < kGenRowCount; ++r)
        if (upperMnemonic(kGenRows[r].mnemonic) == mii->getName(op)) {
          g_rowByOpcode[op] = r;
          break;
        }
    }
    const unsigned nregs = mri->getNumRegs();
    g_regText.resize(nregs);
    for (unsigned i = 1; i < nregs; ++i) {
      const char *n = mri->getName(i);
      if (n == nullptr)
        continue;
      std::string t;
      for (const char *p = n; *p; ++p)
        t += (char)std::tolower((unsigned char)*p);
      g_regText[i] = t;
      g_regByName[n] = i;
    }
  });
}

unsigned rowForOpcode(unsigned opcode) {
  return opcode < g_rowByOpcode.size() ? g_rowByOpcode[opcode] : ~0u;
}

unsigned opcodeForRow(unsigned row) {
  for (unsigned op = 0; op < g_rowByOpcode.size(); ++op)
    if (g_rowByOpcode[op] == row)
      return op;
  return ~0u;
}

unsigned regNoForName(const std::string &Name) {
  auto it = g_regByName.find(Name);
  return it == g_regByName.end() ? 0 : it->second;
}

std::string regText(unsigned reg_no) {
  return reg_no < g_regText.size() ? g_regText[reg_no] : std::string();
}

int findRowByName(const std::string &Mnemonic) {
  auto it = g_rowByName.find(Mnemonic);
  return it == g_rowByName.end() ? -1 : (int)it->second;
}

const char *mnemonicForRow(unsigned row) {
  return row < kGenRowCount ? kGenRows[row].mnemonic : nullptr;
}

int findRowByWords(uint32_t lo, uint32_t hi) {
  int best = -1;
  unsigned bestBits = 0;
  for (unsigned r = 0; r < kGenRowCount; ++r) {
    const GenRow &row = kGenRows[r];
    if ((lo & row.fixed_lo) != (row.inst_lo & row.fixed_lo) ||
        (hi & row.fixed_hi) != (row.inst_hi & row.fixed_hi))
      continue;
    const unsigned bits = __builtin_popcount(row.fixed_lo) +
                          __builtin_popcount(row.fixed_hi);
    if ((int)bits > (int)bestBits || best < 0) {
      bestBits = bits;
      best = (int)r;
    }
  }
  if (best < 0)
    return -1;
  // Disambiguation for rows whose fixed masks have holes (mirror the codec's
  // find_generated_row_by_words override): prefer siowrite / flat rows when
  // the generic winner is one of the holey rows.
  const char *w = kGenRows[best].mnemonic;
  const bool holey = std::strcmp(w, "v_sub_imm_f32") == 0 ||
                     std::strncmp(w, "load_sm_", 8) == 0 ||
                     std::strncmp(w, "atomic_sm_", 10) == 0 ||
                     std::strncmp(w, "load_v_flat_", 12) == 0 ||
                     std::strncmp(w, "store_v_flat_", 13) == 0;
  if (holey) {
    for (unsigned r = 0; r < kGenRowCount; ++r) {
      const GenRow &row = kGenRows[r];
      const bool flat = std::strncmp(row.mnemonic, "load_v_flat_", 12) == 0 ||
                        std::strncmp(row.mnemonic, "store_v_flat_", 13) == 0;
      if (std::strcmp(row.mnemonic, "siowrite") != 0 && !flat)
        continue;
      if ((lo & row.fixed_lo) == (row.inst_lo & row.fixed_lo) &&
          (hi & row.fixed_hi) == (row.inst_hi & row.fixed_hi))
        return (int)r;
    }
  }
  return best;
}

// --------------------------------------------------------------------------
bool encode(const Inst &I, uint32_t &lo, uint32_t &hi, std::string &err) {
  if (I.row >= kGenRowCount) {
    err = "bad row";
    return false;
  }
  const GenRow &row = kGenRows[I.row];
  lo = row.tmpl_lo;
  hi = row.tmpl_hi;

  if (row.special == 1) {  // no_operands
    return true;
  }
  if (row.special == 2) {  // check
    uint32_t mask = I.ops.empty() ? 0 : I.ops[0].value;
    lo = (lo & ~0xfu) | (mask & 0xfu);
    return true;
  }
  if (row.special == 3) {  // sioexport
    uint32_t sioid = 0, pred = 0, channum = 0;
    for (const Opd &op : I.ops) {
      if (op.kind == Opd::Kind::Modifier && op.text == "sio")
        sioid = op.value;
      else if (op.kind == Opd::Kind::Reg)
        pred = op.reg_no - regNoForName("P0");
      else if (op.kind == Opd::Kind::Modifier && op.text == "channum")
        channum = op.value;
      else {
        err = "unsupported sioexport operand";
        return false;
      }
    }
    const GenField *f;
    if ((f = findField(row, "M.sioid1")) == nullptr ||
        findField(row, "PJ2") == nullptr ||
        findField(row, "M.channum12") == nullptr) {
      err = "sioexport fields missing";
      return false;
    }
    insertField(*f, sioid, lo, hi);
    insertField(*findField(row, "PJ2"), pred, lo, hi);
    insertField(*findField(row, "M.channum12"), channum, lo, hi);
    return true;
  }
  if (row.special == 4) {  // siowrrot_imm
    uint32_t sioid = 1, pred = 0, vj = 0, channum = 0, imm = 0, chan = 0;
    for (const Opd &op : I.ops) {
      if (op.kind == Opd::Kind::Modifier && op.text == "sio")
        sioid = op.value;
      else if (op.kind == Opd::Kind::Reg &&
               op.reg_no >= regNoForName("P0") && op.reg_no <= regNoForName("P3"))
        pred = op.reg_no - regNoForName("P0");
      else if (op.kind == Opd::Kind::Reg)
        vj = op.reg_no - regNoForName("V0");
      else if (op.kind == Opd::Kind::Modifier && op.text == "channum")
        channum = op.value;
      else if (op.kind == Opd::Kind::Modifier && op.text == "chan")
        chan = op.value;
      else if (op.kind == Opd::Kind::Imm)
        imm = op.value & 0xffffu;
      else {
        err = "unsupported siowrrot_imm operand";
        return false;
      }
    }
    const GenField *fs = findField(row, "M.sioid1");
    const GenField *fp = findField(row, "PJ2");
    const GenField *fv = findField(row, "VJ8");
    const GenField *fc = findField(row, "M.channum12");
    const GenField *fi = findField(row, "IK16");
    const GenField *fn = findField(row, "M.chan12");
    if (!fs || !fp || !fv || !fc || !fi || !fn) {
      err = "siowrrot_imm fields missing";
      return false;
    }
    insertField(*fs, sioid, lo, hi);
    insertField(*fp, pred, lo, hi);
    insertField(*fv, vj, lo, hi);
    insertField(*fc, channum, lo, hi);
    insertField(*fi, imm, lo, hi);
    insertField(*fn, chan, lo, hi);
    return true;
  }

  // Generic rows: one operand per rule, in rule order.
  if (I.ops.size() != row.rule_count) {
    err = std::string(row.mnemonic) + ": operand count mismatch";
    return false;
  }
  for (unsigned i = 0; i < row.rule_count; ++i) {
    const GenRule &r = row.rules[i];
    const GenField *f = findField(row, r.field);
    if (f == nullptr) {
      err = std::string("missing field in layout: ") + r.field;
      return false;
    }
    uint32_t value = 0;
    if (!encodeRule(row, r, I.ops[i], value, err))
      return false;
    insertField(*f, value, lo, hi);
  }
  if ((lo & row.fixed_lo) != (row.inst_lo & row.fixed_lo) ||
      (hi & row.fixed_hi) != (row.inst_hi & row.fixed_hi)) {
    err = "encoded instruction violates fixed mask";
    return false;
  }
  return true;
}

bool decode(unsigned rowNum, uint32_t lo, uint32_t hi, Inst &I,
            std::string &err) {
  if (rowNum >= kGenRowCount) {
    err = "bad row";
    return false;
  }
  const GenRow &row = kGenRows[rowNum];
  I.row = rowNum;
  I.ops.clear();
  if (row.special == 1) {
    return true;
  }
  if (row.special == 2) {
    Opd op;
    op.kind = Opd::Kind::Imm;
    op.value = lo & 0xfu;
    I.ops.push_back(op);
    return true;
  }
  if (row.special == 3) {
    const GenField *fs = findField(row, "M.sioid1");
    const GenField *fp = findField(row, "PJ2");
    const GenField *fc = findField(row, "M.channum12");
    if (!fs || !fp || !fc) {
      err = "sioexport fields missing";
      return false;
    }
    Opd sio;
    sio.kind = Opd::Kind::Modifier;
    sio.text = "sio";
    sio.value = extractField(*fs, lo, hi);
    Opd pred;
    pred.kind = Opd::Kind::Reg;
    pred.reg_no = regNoForName("P0") + extractField(*fp, lo, hi);
    Opd cn;
    cn.kind = Opd::Kind::Modifier;
    cn.text = "channum";
    cn.value = extractField(*fc, lo, hi);
    I.ops = {sio, pred, cn};
    return true;
  }
  if (row.special == 4) {
    const GenField *fs = findField(row, "M.sioid1");
    const GenField *fp = findField(row, "PJ2");
    const GenField *fv = findField(row, "VJ8");
    const GenField *fc = findField(row, "M.channum12");
    const GenField *fi = findField(row, "IK16");
    const GenField *fn = findField(row, "M.chan12");
    if (!fs || !fp || !fv || !fc || !fi || !fn) {
      err = "siowrrot_imm fields missing";
      return false;
    }
    Opd sio;
    sio.kind = Opd::Kind::Modifier;
    sio.text = "sio";
    sio.value = extractField(*fs, lo, hi);
    Opd pred;
    pred.kind = Opd::Kind::Reg;
    pred.reg_no = regNoForName("P0") + extractField(*fp, lo, hi);
    Opd vj;
    vj.kind = Opd::Kind::Reg;
    vj.reg_no = regNoForName("V0") + extractField(*fv, lo, hi);
    Opd cn;
    cn.kind = Opd::Kind::Modifier;
    cn.text = "channum";
    cn.value = extractField(*fc, lo, hi);
    Opd imm;
    imm.kind = Opd::Kind::Imm;
    imm.value = extractField(*fi, lo, hi);
    Opd ch;
    ch.kind = Opd::Kind::Modifier;
    ch.text = "chan";
    ch.value = extractField(*fn, lo, hi);
    I.ops = {sio, pred, vj, cn, imm, ch};
    return true;
  }
  for (unsigned i = 0; i < row.rule_count; ++i) {
    const GenRule &r = row.rules[i];
    const GenField *f = findField(row, r.field);
    if (f == nullptr) {
      err = std::string("missing field in layout: ") + r.field;
      return false;
    }
    I.ops.push_back(decodeRule(r, extractField(*f, lo, hi)));
  }
  return true;
}

// --------------------------------------------------------------------------
std::string format(const Inst &I) {
  if (I.row >= kGenRowCount)
    return "<bad-row>";
  const GenRow &row = kGenRows[I.row];
  std::string out = row.mnemonic;
  if (row.special == 1)
    return out;
  if (row.special == 2) {
    static const char *kScope[4] = {"k", "vm", "vs", "sm"};
    const uint32_t mask = I.ops.empty() ? 0 : I.ops[0].value;
    std::string names;
    for (unsigned i = 0; i < 4; ++i)
      if (mask & (1u << i)) {
        if (!names.empty())
          names += ' ';
        names += kScope[i];
      }
    out += names.empty() ? " none" : (" " + names);
    return out;
  }
  if (row.special == 3 || row.special == 4) {
    std::string text;
    bool first = true;
    for (const Opd &op : I.ops) {
      GenRule r{};
      r.tuple = 1;
      text += (first ? " " : ", ");
      first = false;
      text += formatOpd(op, r);
    }
    return out + text;
  }
  if (row.asm_prefix != nullptr && row.asm_prefix[0]) {
    out += " ";
    out += row.asm_prefix;
  }
  std::string operandText;
  bool printed = false;
  for (unsigned i = 0; i < row.rule_count && i < I.ops.size(); ++i) {
    const std::string t = formatOpd(I.ops[i], row.rules[i]);
    if (t.empty())
      continue;
    operandText += (printed ? ", " : "");
    operandText += t;
    printed = true;
  }
  if (!operandText.empty()) {
    if (!out.empty() && out.back() != ' ')
      out += " ";
    out += operandText;
  }
  if (row.suffix != nullptr && row.suffix[0])
    out += row.suffix;
  return out;
}

namespace {

// Split `text` on commas at paren depth 0.
std::vector<std::string> splitOperands(const std::string &text) {
  std::vector<std::string> out;
  std::string cur;
  int depth = 0;
  for (char c : text) {
    if (c == '(')
      ++depth;
    if (c == ')')
      --depth;
    if (c == ',' && depth == 0) {
      out.push_back(cur);
      cur.clear();
      continue;
    }
    cur += c;
  }
  out.push_back(cur);
  std::vector<std::string> trimmed;
  for (std::string s : out) {
    size_t b = s.find_first_not_of(" \t");
    size_t e = s.find_last_not_of(" \t");
    if (b == std::string::npos)
      continue;
    trimmed.push_back(s.substr(b, e - b + 1));
  }
  return trimmed;
}

bool parseRegToken(const std::string &tok, const GenRule &r, Opd &op) {
  // forms: vN, vN-vM, sN, sN-sM, pN, zero, SCC, vcc(sN)
  if (tok == "zero") {
    op.kind = Opd::Kind::Reg;
    op.reg_no = regNoForName("ZERO");
    return true;
  }
  if (tok == "SCC") {
    op.kind = Opd::Kind::Reg;
    op.reg_no = regNoForName("SCC");
    return true;
  }
  if (tok.rfind("vcc(s", 0) == 0 && tok.back() == ')') {
    const unsigned n = std::strtoul(tok.c_str() + 5, nullptr, 10);
    op.kind = Opd::Kind::Reg;
    op.reg_no = regNoForName("S0") + n;
    return true;
  }
  if (tok.size() >= 2 && tok[0] == 'p' && std::isdigit((unsigned char)tok[1])) {
    const unsigned n = std::strtoul(tok.c_str() + 1, nullptr, 10);
    if (n > 3)
      return false;
    op.kind = Opd::Kind::Reg;
    op.reg_no = regNoForName("P0") + n;
    return true;
  }
  char kind = tok[0];
  if (kind != 'v' && kind != 's')
    return false;
  if (!std::isdigit((unsigned char)tok[1]))
    return false;
  const unsigned base = std::strtoul(tok.c_str() + 1, nullptr, 10);
  if (base > 255)
    return false;
  op.kind = Opd::Kind::Reg;
  op.reg_no = (kind == 'v' ? regNoForName("V0") : regNoForName("S0")) + base;
  (void)r;
  return true;
}

bool parseOne(const std::string &tok, const GenRule &r, Opd &op,
              std::string &err) {
  switch (r.sem) {
  case RuleSem::Predicate2:
  case RuleSem::VectorDest8:
  case RuleSem::VectorSource8:
  case RuleSem::GeneralSource11:
  case RuleSem::GeneralSource8:
  case RuleSem::Scalar8:
  case RuleSem::ScalarCmp8:
  case RuleSem::ScalarQuad8:
  case RuleSem::OffsetSource8:
  case RuleSem::Vcc8:
  case RuleSem::SccSource8:
    if (tok.rfind("i(", 0) == 0 && tok.back() == ')') {
      op.kind = Opd::Kind::InlineInt;
      op.value = (uint32_t)std::strtol(tok.c_str() + 2, nullptr, 0);
      return true;
    }
    if (tok.rfind("f(", 0) == 0 && tok.back() == ')') {
      op.kind = Opd::Kind::InlineFloat;
      const std::string v = tok.substr(2, tok.size() - 3);
      static const struct {
        const char *text;
        uint32_t bits;
      } kFloats[] = {{"1.0", 0x3f800000u}, {"2.0", 0x40000000u},
                     {"-1.0", 0xbf800000u}, {"-2.0", 0xc0000000u}};
      op.value = 0;
      for (const auto &e : kFloats)
        if (v == e.text)
          op.value = e.bits;
      if (op.value == 0 && v.rfind("0x", 0) == 0)
        op.value = std::strtoul(v.c_str(), nullptr, 16);
      return true;
    }
    // Reserved-encoding passthrough: disassembly prints values outside the
    // register/inline spaces as plain hex; accept them verbatim so corpus
    // round trips are exact (mirror encodeRule's Imm passthrough).
    if ((r.sem == RuleSem::GeneralSource8 || r.sem == RuleSem::GeneralSource11 ||
         r.sem == RuleSem::OffsetSource8 || r.sem == RuleSem::SccSource8 ||
         r.sem == RuleSem::ScalarCmp8) &&
        std::isdigit((unsigned char)tok[0])) {
      const char *s = tok.c_str();
      char *end = nullptr;
      const unsigned long long v = std::strtoull(s, &end, 0);
      if (end != s && *end == '\0') {
        // A written literal that does not fit this field cannot be encoded: the
        // low bits would be kept and the rest dropped, so `v_and_b32
        // p0, v0, v1, 0x800` and `..., 0x0` used to produce identical bytes.
        // The check lives here, on the text, and not in insertField, because
        // the selector legitimately writes 0x100+regno into an 8-bit descriptor
        // field (see the note on insertField).
        if (!immediateFitsField((uint32_t)v, ruleWidth(r.sem))) {
          err = "value 0x" + llvm::utohexstr((uint32_t)v) +
                " does not fit the " + std::to_string(ruleWidth(r.sem)) +
                "-bit field of this operand";
          return false;
        }
        op.kind = Opd::Kind::Imm;
        op.value = (uint32_t)v;
        return true;
      }
    }
    return parseRegToken(tok, r, op);
  case RuleSem::Immediate32:
  case RuleSem::Immediate40:
  case RuleSem::Immediate16:
  case RuleSem::Immediate20:
  case RuleSem::Immediate23:
  case RuleSem::Immediate12:
  case RuleSem::Immediate8: {
    // Strict: only 0x…/decimal tokens.  A register-shaped token must not be
    // silently coerced to 0 (strtoul) -- that hides operand misalignment.
    const char *s = tok.c_str();
    char *end = nullptr;
    const unsigned long long v = std::strtoull(s, &end, 0);
    if (end == s || *end != '\0') {
      err = "expected immediate, got '" + tok + "'";
      return false;
    }
    // Same refusal as the general-source branch: a literal wider than the field
    // would keep its low bits and lose the rest with no diagnostic.
    if (!immediateFitsField((uint32_t)v, ruleWidth(r.sem))) {
      err = "value 0x" + llvm::utohexstr((uint32_t)v) + " does not fit the " +
            std::to_string(ruleWidth(r.sem)) + "-bit immediate field";
      return false;
    }
    op.kind = Opd::Kind::Imm;
    op.value = (uint32_t)v;
    return true;
  }
  case RuleSem::SioId:
    if (tok.rfind("SIO", 0) == 0) {
      op.kind = Opd::Kind::Modifier;
      op.text = "sio";
      op.value = std::strtoul(tok.c_str() + 3, nullptr, 10);
      return true;
    }
    err = "expected SIO<n>";
    return false;
  case RuleSem::SioChannum:
  case RuleSem::SioChan: {
    const std::string name = r.sem == RuleSem::SioChannum ? "channum" : "chan";
    if (tok.rfind(name + "(", 0) == 0 && tok.back() == ')') {
      op.kind = Opd::Kind::Modifier;
      op.text = name;
      op.value = std::strtoul(tok.c_str() + name.size() + 1, nullptr, 10);
      return true;
    }
    err = "expected " + name + "(<n>)";
    return false;
  }
  case RuleSem::Modifier: {
    const std::string name = r.modifier ? r.modifier : "";
    if (name == "sio") {
      if (tok.rfind("SIO", 0) != 0) {
        err = "expected SIO<n>";
        return false;
      }
      op.kind = Opd::Kind::Modifier;
      op.text = name;
      op.value = std::strtoul(tok.c_str() + 3, nullptr, 10);
      return true;
    }
    if (name == "channum" || name == "chan") {
      if (tok.rfind(name + "(", 0) != 0 || tok.back() != ')') {
        err = "expected " + name + "(<n>)";
        return false;
      }
      op.kind = Opd::Kind::Modifier;
      op.text = name;
      op.value = std::strtoul(tok.c_str() + name.size() + 1, nullptr, 10);
      return true;
    }
    if (tok == name) {
      op.kind = Opd::Kind::Modifier;
      op.text = name;
      op.value = 1;
      return true;
    }
    if (name == "dmask" && tok.rfind("dmask:", 0) == 0) {
      op.kind = Opd::Kind::Modifier;
      op.text = name;
      op.value = std::strtoul(tok.c_str() + 6, nullptr, 2);
      return true;
    }
    if (tok.rfind(name + "(", 0) == 0 && tok.back() == ')') {
      op.kind = Opd::Kind::Modifier;
      op.text = name;
      op.value = std::strtoul(tok.c_str() + name.size() + 1, nullptr, 0);
      return true;
    }
    err = "expected modifier " + name;
    return false;
  }
  }
  err = "unhandled operand";
  return false;
}

}  // namespace

bool parse(unsigned rowNum, const std::string &region, Inst &I,
           std::string &err) {
  if (rowNum >= kGenRowCount) {
    err = "bad row";
    return false;
  }
  const GenRow &row = kGenRows[rowNum];
  I.row = rowNum;
  I.ops.clear();
  std::string text = region;

  // Strip asm prefix literal ("(scc)" / "SCC").
  if (row.asm_prefix != nullptr && row.asm_prefix[0]) {
    std::string pfx = row.asm_prefix;
    while (!pfx.empty() && (pfx.back() == ' ' || pfx.back() == ','))
      pfx.pop_back();
    size_t b = text.find_first_not_of(" \t");
    if (b == std::string::npos || text.compare(b, pfx.size(), pfx) != 0) {
      err = std::string("expected prefix ") + pfx;
      return false;
    }
    text = text.substr(b + pfx.size());
    size_t c = text.find_first_not_of(" \t,");
    text = c == std::string::npos ? "" : text.substr(c);
  }
  // Strip suffix literal (", SCC").
  if (row.suffix != nullptr && row.suffix[0]) {
    std::string suf = row.suffix;
    size_t p = text.rfind(suf);
    if (p == std::string::npos) {
      err = std::string("expected suffix ") + suf;
      return false;
    }
    text = text.substr(0, p);
  }

  if (row.special == 1) {
    return true;  // bare mnemonic; any trailing operands ignored
  }
  if (row.special == 2) {
    Opd op;
    op.kind = Opd::Kind::Imm;
    op.value = 0;
    if (!text.empty() && text != "none") {
      static const char *kScope[4] = {"k", "vm", "vs", "sm"};
      size_t pos = 0;
      while (pos < text.size()) {
        size_t sp = text.find(' ', pos);
        const std::string tok =
            text.substr(pos, sp == std::string::npos ? std::string::npos
                                                     : sp - pos);
        bool found = false;
        for (unsigned i = 0; i < 4; ++i)
          if (tok == kScope[i]) {
            op.value |= 1u << i;
            found = true;
            break;
          }
        if (!found) {
          err = "check scope operand must list k/vm/vs/sm (or none)";
          return false;
        }
        if (sp == std::string::npos)
          break;
        pos = sp + 1;
      }
    }
    I.ops.push_back(op);
    return true;
  }
  if (row.special == 3) {
    // sioexport SIO0, p0, channum(8)
    const std::vector<std::string> toks = splitOperands(text);
    if (toks.size() != 3) {
      err = "sioexport takes 3 operands";
      return false;
    }
    Opd sio;
    sio.kind = Opd::Kind::Modifier;
    sio.text = "sio";
    if (toks[0].rfind("SIO", 0) != 0) {
      err = "expected SIO<n>";
      return false;
    }
    sio.value = std::strtoul(toks[0].c_str() + 3, nullptr, 10);
    Opd pred;
    pred.kind = Opd::Kind::Reg;
    {
      Opd tmp;
      GenRule r{};
      r.sem = RuleSem::Predicate2;
      if (!parseRegToken(toks[1], r, tmp) || tmp.reg_no < regNoForName("P0") ||
          tmp.reg_no > regNoForName("P3")) {
        err = "expected p0-p3";
        return false;
      }
      pred = tmp;
    }
    Opd cn;
    cn.kind = Opd::Kind::Modifier;
    cn.text = "channum";
    if (toks[2].rfind("channum(", 0) != 0 || toks[2].back() != ')') {
      err = "expected channum(<n>)";
      return false;
    }
    cn.value = std::strtoul(toks[2].c_str() + 8, nullptr, 10);
    I.ops = {sio, pred, cn};
    return true;
  }
  if (row.special == 4) {
    // siowrrot_imm SIO1, p0, v0, channum(2), 0x0000, chan(0)
    const std::vector<std::string> toks = splitOperands(text);
    if (toks.size() != 6) {
      err = "siowrrot_imm takes 6 operands";
      return false;
    }
    Opd sio;
    sio.kind = Opd::Kind::Modifier;
    sio.text = "sio";
    if (toks[0].rfind("SIO", 0) != 0) {
      err = "expected SIO<n>";
      return false;
    }
    sio.value = std::strtoul(toks[0].c_str() + 3, nullptr, 10);
    Opd pred;
    pred.kind = Opd::Kind::Reg;
    {
      Opd tmp;
      GenRule r{};
      r.sem = RuleSem::Predicate2;
      if (!parseRegToken(toks[1], r, tmp)) {
        err = "expected p0-p3";
        return false;
      }
      pred = tmp;
    }
    Opd vj;
    GenRule rv{};
    rv.sem = RuleSem::VectorSource8;
    if (!parseRegToken(toks[2], rv, vj)) {
      err = "expected vector register";
      return false;
    }
    Opd cn;
    cn.kind = Opd::Kind::Modifier;
    cn.text = "channum";
    if (toks[3].rfind("channum(", 0) != 0 || toks[3].back() != ')') {
      err = "expected channum(<n>)";
      return false;
    }
    cn.value = std::strtoul(toks[3].c_str() + 8, nullptr, 10);
    Opd imm;
    imm.kind = Opd::Kind::Imm;
    imm.value = std::strtoul(toks[4].c_str(), nullptr, 0) & 0xffffu;
    Opd ch;
    ch.kind = Opd::Kind::Modifier;
    ch.text = "chan";
    if (toks[5].rfind("chan(", 0) != 0 || toks[5].back() != ')') {
      err = "expected chan(<n>)";
      return false;
    }
    ch.value = std::strtoul(toks[5].c_str() + 5, nullptr, 10);
    I.ops = {sio, pred, vj, cn, imm, ch};
    return true;
  }

  std::vector<std::string> toks = splitOperands(text);
  size_t ti = 0;
  for (unsigned i = 0; i < row.rule_count; ++i) {
    const GenRule &r = row.rules[i];
    Opd op;
    if (r.sem == RuleSem::Modifier) {
      // Optional: consumed only when the token matches the modifier name
      // (mirror encode_generic's modifier matching).
      op.kind = Opd::Kind::Omitted;
      op.value = 0;
      if (ti < toks.size()) {
        Opd tmp;
        std::string e2;
        if (parseOne(toks[ti], r, tmp, e2)) {
          op = tmp;
          ++ti;
        }
      }
      I.ops.push_back(op);
      continue;
    }
    if (isVecField(r) && r.sem == RuleSem::VectorSource8 && ti < toks.size()) {
      // Non-output vector fields accept omission: unless the next token is a
      // real vector register, the field encodes the zero selector (102) and
      // the token belongs to a later rule (mirror encode_generic's vec-field
      // skip: buffer-atomic forms omit VQ8 from text entirely).
      Opd tmp;
      const unsigned v0 = regNoForName("V0");
      const bool isVector = parseRegToken(toks[ti], r, tmp) &&
                            tmp.reg_no >= v0 && tmp.reg_no - v0 <= 255;
      if (!isVector) {
        op.kind = Opd::Kind::Omitted;
        I.ops.push_back(op);
        continue;
      }
    }
    if (ti >= toks.size()) {
      err = std::string(row.mnemonic) + ": missing operand for field " +
            r.field;
      return false;
    }
    if (!parseOne(toks[ti], r, op, err))
      return false;
    ++ti;
    I.ops.push_back(op);
  }
  if (ti != toks.size()) {
    err = std::string(row.mnemonic) + ": too many operands";
    return false;
  }
  return true;
}

// Helper: emit one Opd as an MCOperand.
static void addOpdToMCInst(const Opd &op, MCInst &MI) {
  switch (op.kind) {
  case Opd::Kind::Reg:
    MI.addOperand(MCOperand::createReg(op.reg_no));
    break;
  case Opd::Kind::Omitted:
    MI.addOperand(MCOperand::createImm(kOmitted));
    break;
  case Opd::Kind::InlineFloat:
  case Opd::Kind::InlineInt: {
    // Inline constants cross the MCInst boundary as their *field encoding*
    // (the 0xa0-0xfa slot value); mcInstToInst decodes back to i()/f().
    uint32_t code = 0;
    if (!inlineEncode(op, code))
      code = op.value;  // unreachable: parse validates encodability
    MI.addOperand(MCOperand::createImm(code));
    break;
  }
  case Opd::Kind::Imm:
  case Opd::Kind::Modifier:
    MI.addOperand(MCOperand::createImm(op.value));
    break;
  case Opd::Kind::Raw:
    MI.addOperand(MCOperand::createImm(op.text == "<inline-reserved>"
                                          ? kRawInlineReserved
                                      : op.text == "<reserved-encoding>"
                                          ? kRawReserved
                                          : kRawInvalid));
    break;
  }
}

// --------------------------------------------------------------------------
void instToMCInst(const Inst &I, MCInst &MI) {
  MI.clear();
  MI.setOpcode(opcodeForRow(I.row));
  const GenRow &rowRef = kGenRows[I.row];

  if (rowRef.rule_count == 0) {
    // Special instructions (no_operands, check, sioexport, siowrrot_imm):
    // I.ops are in their natural order with no rule-based permutation.
    for (const Opd &op : I.ops)
      addOpdToMCInst(op, MI);
    return;
  }

  // Normal instructions: emit operands in LLVM's MCInst order:
  // outputs first, then inputs.  I.ops is in rule (assembly) order;
  // we permute to out-then-in to match LLVM's MCInstLower convention.
  // First pass: output operands
  for (unsigned i = 0; i < rowRef.rule_count && i < I.ops.size(); ++i)
    if (rowRef.rules[i].is_output)
      addOpdToMCInst(I.ops[i], MI);
  // Second pass: input operands
  for (unsigned i = 0; i < rowRef.rule_count && i < I.ops.size(); ++i)
    if (!rowRef.rules[i].is_output)
      addOpdToMCInst(I.ops[i], MI);
}

// Build a mapping from MCInst operand index to rule index.
// LLVM's MCInstLower emits output operands first (in OutOperandList order),
// then input operands (in InOperandList order).  The rules array has them
// interleaved in assembly order.  This function computes the permutation
// so that mcInstToInst can reconstruct I.ops in rule order.
static void buildMCOpToRuleMap(const GenRow &row,
                               llvm::SmallVectorImpl<unsigned> &map) {
  map.clear();
  // First pass: output rules (is_output=true) in rule order
  for (unsigned i = 0; i < row.rule_count; ++i)
    if (row.rules[i].is_output)
      map.push_back(i);
  // Second pass: input rules (is_output=false) in rule order
  for (unsigned i = 0; i < row.rule_count; ++i)
    if (!row.rules[i].is_output)
      map.push_back(i);
}

bool mcInstToInst(const MCInst &MI, Inst &I, std::string &err) {
  const unsigned row = rowForOpcode(MI.getOpcode());
  if (row == ~0u) {
    err = "unknown opcode";
    return false;
  }
  I.row = row;
  I.ops.clear();
  const GenRow &rowRef = kGenRows[row];

  // Special instructions (no rules): operands are in natural order,
  // no out/in permutation needed.
  if (rowRef.rule_count == 0) {
    for (unsigned i = 0; i < MI.getNumOperands(); ++i) {
      const MCOperand &mo = MI.getOperand(i);
      Opd op;
      if (mo.isReg()) {
        op.kind = Opd::Kind::Reg;
        op.reg_no = mo.getReg();
      } else if (mo.isImm() && mo.getImm() == kOmitted) {
        op.kind = Opd::Kind::Omitted;
      } else if (mo.isImm() && mo.getImm() >= kRawInlineReserved &&
                 mo.getImm() <= kRawInvalid) {
        op.kind = Opd::Kind::Raw;
        op.text = mo.getImm() == kRawInlineReserved
                      ? "<inline-reserved>"
                  : mo.getImm() == kRawReserved ? "<reserved-encoding>"
                                                : "<invalid>";
      } else if (mo.isImm()) {
        op.value = (uint32_t)mo.getImm();
        if (rowRef.special == 3) {
          // sioexport: [sio, pred, channum] -- only the pred is a register.
          op.kind = Opd::Kind::Modifier;
          op.text = i == 0 ? "sio" : "channum";
        } else if (rowRef.special == 4) {
          // siowrrot_imm: [sio, pred, vj, channum, imm, chan]
          op.kind = Opd::Kind::Modifier;
          op.text = i == 0 ? "sio" : (i == 3 ? "channum" : (i == 5 ? "chan" : ""));
          if (i == 4) {
            op.kind = Opd::Kind::Imm;
            op.text.clear();
          }
        } else {
          op.kind = Opd::Kind::Imm;
        }
      } else {
        err = "unsupported MCOperand kind";
        return false;
      }
      I.ops.push_back(op);
    }
    return true;
  }

  // Normal instructions: MCInst operands are in out-then-in order (LLVM
  // convention).  Build a mapping back to rule (assembly) order.
  llvm::SmallVector<unsigned, 16> mcOpToRule;
  buildMCOpToRuleMap(rowRef, mcOpToRule);

  I.ops.resize(rowRef.rule_count);
  for (unsigned mcIdx = 0; mcIdx < MI.getNumOperands(); ++mcIdx) {
    const MCOperand &mo = MI.getOperand(mcIdx);
    unsigned ruleIdx = (mcIdx < mcOpToRule.size()) ? mcOpToRule[mcIdx]
                                                    : mcIdx;
    Opd op;
    if (mo.isReg()) {
      op.kind = Opd::Kind::Reg;
      op.reg_no = mo.getReg();
    } else if (mo.isImm() && mo.getImm() == kOmitted) {
      op.kind = Opd::Kind::Omitted;
    } else if (mo.isImm() && mo.getImm() >= kRawInlineReserved &&
               mo.getImm() <= kRawInvalid) {
      op.kind = Opd::Kind::Raw;
      op.text = mo.getImm() == kRawInlineReserved
                    ? "<inline-reserved>"
                : mo.getImm() == kRawReserved ? "<reserved-encoding>"
                                              : "<invalid>";
    } else if (mo.isImm()) {
      op.value = (uint32_t)mo.getImm();
      if (ruleIdx < rowRef.rule_count) {
        const GenRule &r = rowRef.rules[ruleIdx];
        if (r.sem == RuleSem::Modifier || r.sem == RuleSem::SioId ||
            r.sem == RuleSem::SioChannum || r.sem == RuleSem::SioChan) {
          op.kind = Opd::Kind::Modifier;
          op.text = r.modifier ? r.modifier
                   : (r.sem == RuleSem::SioId
                          ? "sio"
                          : (r.sem == RuleSem::SioChannum ? "channum"
                                                          : "chan"));
        } else if (r.sem == RuleSem::GeneralSource8 ||
                   r.sem == RuleSem::GeneralSource11 ||
                   r.sem == RuleSem::OffsetSource8 ||
                   r.sem == RuleSem::SccSource8) {
          // Imm operand in a general-source slot is an inline constant.
          Opd decoded;
          if (inlineDecode(op.value, decoded))
            op = decoded;
          else
            op.kind = Opd::Kind::Imm;
        } else {
          op.kind = Opd::Kind::Imm;
        }
      } else {
        op.kind = Opd::Kind::Imm;
      }
    } else {
      err = "unsupported MCOperand kind";
      return false;
    }
    if (ruleIdx < I.ops.size())
      I.ops[ruleIdx] = op;
  }
  return true;
}

bool formatMCInst(const MCInst &MI, const MCAsmInfo &MAI, std::string &Out,
                  std::string &err) {
  llvm::SmallVector<std::pair<unsigned, std::string>, 4> ExprOps;
  MCInst Tmp = MI;
  for (unsigned mcIdx = 0, e = Tmp.getNumOperands(); mcIdx != e; ++mcIdx) {
    const MCOperand &MO = Tmp.getOperand(mcIdx);
    if (!MO.isExpr())
      continue;
    std::string Sym;
    raw_string_ostream SO(Sym);
    MAI.printExpr(SO, *MO.getExpr());
    ExprOps.emplace_back(mcIdx, SO.str());
    Tmp.getOperand(mcIdx) = MCOperand::createImm(0);
  }
  Inst I;
  if (!mcInstToInst(Tmp, I, err))
    return false;
  if (!ExprOps.empty()) {
    const GenRow &rowRef = kGenRows[I.row];
    llvm::SmallVector<unsigned, 16> mcOpToRule;
    if (rowRef.rule_count != 0)
      buildMCOpToRuleMap(rowRef, mcOpToRule);
    for (const auto &Entry : ExprOps) {
      unsigned ruleIdx = Entry.first;
      if (rowRef.rule_count != 0)
        ruleIdx = (Entry.first < mcOpToRule.size()) ? mcOpToRule[Entry.first]
                                                    : Entry.first;
      if (ruleIdx < I.ops.size()) {
        I.ops[ruleIdx].kind = Opd::Kind::Raw;
        I.ops[ruleIdx].text = Entry.second;
      }
    }
  }
  Out = format(I);
  return true;
}

}  // namespace lgpu
