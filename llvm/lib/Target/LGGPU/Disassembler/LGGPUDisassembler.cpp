//===-- LGGPUDisassembler.cpp - LG200 disassembler -----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// 8-byte fixed-width instructions: LO word then HI word, little-endian.
// Row selection (fixed-mask, most-specific-wins) and operand decode live in
// the shared table core.
//
//===----------------------------------------------------------------------===//

#include "LGGPUTableCore.h"
#include "TargetInfo/LGGPUTargetInfo.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCDisassembler/MCDisassembler.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/Endian.h"

using namespace llvm;

namespace {

class LGGPUDisassembler : public MCDisassembler {
public:
  LGGPUDisassembler(const MCSubtargetInfo &STI, MCContext &Ctx)
      : MCDisassembler(STI, Ctx) {}

  DecodeStatus getInstruction(MCInst &Instr, uint64_t &Size,
                              ArrayRef<uint8_t> Bytes, uint64_t Address,
                              raw_ostream &CStream) const override;
};

MCDisassembler *createLGGPUDisassembler(const Target & /*T*/,
                                        const MCSubtargetInfo &STI,
                                        MCContext &Ctx) {
  return new LGGPUDisassembler(STI, Ctx);
}

} // namespace

MCDisassembler::DecodeStatus LGGPUDisassembler::getInstruction(
    MCInst &Instr, uint64_t &Size, ArrayRef<uint8_t> Bytes, uint64_t /*Address*/,
    raw_ostream & /*CStream*/) const {
  lgpu::initMaps(STI);
  if (Bytes.size() < 8) {
    Size = 0;
    return Fail;
  }
  const uint32_t lo = support::endian::read32le(Bytes.data());
  const uint32_t hi = support::endian::read32le(Bytes.data() + 4);
  const int row = lgpu::findRowByWords(lo, hi);
  if (row < 0) {
    Size = 0;
    return Fail;
  }
  lgpu::Inst I;
  std::string err;
  if (!lgpu::decode((unsigned)row, lo, hi, I, err)) {
    Size = 0;
    return Fail;
  }
  lgpu::instToMCInst(I, Instr);
  Size = 8;
  return Success;
}

extern "C" LLVM_ABI LLVM_EXTERNAL_VISIBILITY void
LLVMInitializeLGGPUDisassembler() {
  TargetRegistry::RegisterMCDisassembler(getTheLGGPUTarget(),
                                         createLGGPUDisassembler);
}
