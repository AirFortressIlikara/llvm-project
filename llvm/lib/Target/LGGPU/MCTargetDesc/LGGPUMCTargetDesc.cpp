//===-- LGGPUMCTargetDesc.cpp ---------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "LGGPUMCTargetDesc.h"
#include "LGGPUMCAsmInfo.h"
#include "LGGPUMCCodeEmitter.h"
#include "LGGPUMCInstPrinter.h"
#include "TargetInfo/LGGPUTargetInfo.h"
#include "llvm/MC/MCAsmBackend.h"
#include "llvm/MC/MCCodeEmitter.h"
#include "llvm/MC/MCELFObjectWriter.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCObjectWriter.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/MCTargetOptions.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/Endian.h"

// The enum sections must be pulled in before the MC descriptors: the
// generated operand tables reference LGGPU::SGPRRegClassID and friends.
#define GET_REGINFO_ENUM
#include "LGGPUGenRegisterInfo.inc"

#define GET_INSTRINFO_ENUM
#include "LGGPUGenInstrInfo.inc"

#define GET_SUBTARGETINFO_ENUM
#include "LGGPUGenSubtargetInfo.inc"

#define GET_INSTRINFO_MC_DESC
#define ENABLE_INSTR_PREDICATE_VERIFIER
#include "LGGPUGenInstrInfo.inc"

#define GET_SUBTARGETINFO_MC_DESC
#include "LGGPUGenSubtargetInfo.inc"

#define GET_REGINFO_MC_DESC
#include "LGGPUGenRegisterInfo.inc"

using namespace llvm;

static MCInstrInfo *createLGGPUMCInstrInfo() {
  MCInstrInfo *X = new MCInstrInfo();
  InitLGGPUMCInstrInfo(X);
  return X;
}

static MCRegisterInfo *createLGGPUMCRegisterInfo(const Triple & /*TT*/) {
  MCRegisterInfo *X = new MCRegisterInfo();
  InitLGGPUMCRegisterInfo(X, 0, 0, 0, 0);
  return X;
}

static MCSubtargetInfo *createLGGPUMCSubtargetInfo(const Triple &TT,
                                                   StringRef CPU,
                                                   StringRef FS) {
  std::string CPUName = std::string(CPU);
  if (CPUName.empty())
    CPUName = "lg200";
  return createLGGPUMCSubtargetInfoImpl(TT, CPUName, /*TuneCPU*/ CPUName, FS);
}

// The table encoder writes fixed instruction fields. Symbolic branches use
// next-PC instruction displacements; local address carry chains use the low
// 32 bits of an absolute label difference, including its shifted high half.
namespace {
class LGGPUAsmBackend : public MCAsmBackend {
public:
  LGGPUAsmBackend() : MCAsmBackend(llvm::endianness::little) {}

  MCFixupKindInfo getFixupKindInfo(MCFixupKind Kind) const override {
    if (Kind == LGGPU::FK_PCRel_Insn)
      return {/*Name=*/"FK_PCRel_Insn", /*TargetOffset=*/0,
              /*TargetSize=*/32, /*Flags=*/0};
    if (Kind == LGGPU::FK_Local_Imm32)
      return {"FK_Local_Imm32", 0, 32, 0};
    return MCAsmBackend::getFixupKindInfo(Kind);
  }

  void applyFixup(const MCFragment &, const MCFixup &Fixup, const MCValue &,
                  uint8_t *Data, uint64_t Value, bool IsResolved) override {
    if (Fixup.getKind() == LGGPU::FK_Local_Imm32) {
      if (!IsResolved)
        report_fatal_error("LGGPU block address requires a resolved local label difference");
      support::endian::write32le(Data, (uint32_t)Value);
      return;
    }
    if (Fixup.getKind() != LGGPU::FK_PCRel_Insn)
      return;
    // The framework already made a PCRel fixup relative to the fixup's own
    // address, so Value == target - branch_address.  The ISA wants an
    // instruction-count displacement from PC+8 (see FK_PCRel_Insn).
    // NOTE: `Data` already points AT the fixup location (MCAssembler passes
    // Contents.data() + Fixup.getOffset()).  Adding the offset again writes
    // past the instruction and silently leaves the placeholder behind --
    // measured: a self-loop `b` encoded 0 instead of -1.
    int64_t Displacement = ((int64_t)Value - 8) / 8;
    support::endian::write32le(Data, (uint32_t)Displacement);
  }

  bool writeNopData(raw_ostream &OS, uint64_t Count,
                    const MCSubtargetInfo *) const override {
    // `Count` is a *byte* count, not an instruction count: MCAssembler asks for
    // exactly the number of bytes the fragment needs.  This loop used to run
    // `Count` times writing eight bytes each, so any padding request emitted
    // eight times the bytes it promised and tripped
    //   MCAssembler.cpp:555: Assertion `OS.tell() - Start == FragmentSize`
    // as soon as a layout actually needed a NOP (two functions and
    // -align-all-functions=4 is enough).  Pad a whole nop at a time and fill any
    // remainder with zero bytes, which is what the padding directive itself
    // asks for.
    //
    // 8-byte nop encoding: `nop` = 0x40300000_00000000 (catalog row nop).
    static const char Nop[8] = {0, 0, 0, 0, 0, 0, 0x30, 0x40};
    while (Count >= sizeof(Nop)) {
      OS.write(Nop, sizeof(Nop));
      Count -= sizeof(Nop);
    }
    for (uint64_t i = 0; i != Count; ++i)
      OS.write('\0');
    return true;
  }
  std::unique_ptr<MCObjectTargetWriter>
  createObjectTargetWriter() const override {
    return createLGGPUELFObjectWriter(/*Is64Bit=*/true);
  }
};
} // namespace

// ELF objects carry a real machine number now.  It used to be a placeholder 0
// ("object emission is not part of the phase-1 acceptance path"), but every gate
// here emits objects (`llc -filetype=obj`), and an e_machine of 0 tells a reader
// the file is for no machine at all: `readelf -h` printed "系统架构: 无" and any
// standard ELF consumer rejects the object as unrecognisable.
//
// 0x10b is what the vendor code objects use.  Observed in
// work/vendor-tensile/SS_UA_Ailk_Bljk.co, whose ELF header reads
// e_machine = 0x10b, elf_type = DYN, EI_OSABI = 0x2b -- the same number the
// ISA-level work in this repository has been reading out of those files.
//
// The OSABI stays 0 (System V) rather than copying 0x2b: the vendor sets a
// private OSABI, and a private value is what makes a file unreadable to readelf
// and llvm-objdump.  Nothing in our path needs it, and keeping System V costs
// nothing we can observe.
std::unique_ptr<MCObjectTargetWriter>
llvm::createLGGPUELFObjectWriter(bool Is64Bit) {
  class LGGPUELFObjectWriter : public MCELFObjectTargetWriter {
  public:
    explicit LGGPUELFObjectWriter(bool Is64Bit)
        : MCELFObjectTargetWriter(Is64Bit, /*OSABI=*/0, /*EMachine=*/0x10b,
                                  /*HasRelocationAddend=*/true) {}
    unsigned getRelocType(const MCFixup &Fixup, const MCValue &Target,
                          bool IsPCRel) const override {
      // Supported branches/local differences resolve in this object.
      // External linking relocations remain outside the current target ABI.
      //
      // Returning 0 used to be the answer for *every* relocation, and 0 is
      // R_*_NONE: an object that needed a relocation would have got an entry
      // that no linker applies, so the reference would silently become zero
      // instead of failing.  Name the case instead; the gates show no shape
      // reaches it, because every branch and local literal is resolved here.
      report_fatal_error("no relocation is modelled for this target: the object "
                         "cannot express a reference that ELF has to resolve "
                         "(external symbol or cross-section difference)",
                         /*GenCrashDiag=*/false);
      (void)Fixup;
      (void)Target;
      (void)IsPCRel;
    }
  };
  return std::make_unique<LGGPUELFObjectWriter>(Is64Bit);
}

static MCAsmBackend *createLGGPUAsmBackend(const Target & /*T*/,
                                           const MCSubtargetInfo & /*STI*/,
                                           const MCRegisterInfo & /*MRI*/,
                                           const MCTargetOptions & /*Options*/) {
  return new LGGPUAsmBackend();
}

extern "C" LLVM_ABI LLVM_EXTERNAL_VISIBILITY void
LLVMInitializeLGGPUTargetMC() {
  RegisterMCAsmInfo<LGGPUMCAsmInfo> X(getTheLGGPUTarget());
  TargetRegistry::RegisterMCInstrInfo(getTheLGGPUTarget(),
                                      createLGGPUMCInstrInfo);
  TargetRegistry::RegisterMCRegInfo(getTheLGGPUTarget(),
                                    createLGGPUMCRegisterInfo);
  TargetRegistry::RegisterMCSubtargetInfo(getTheLGGPUTarget(),
                                          createLGGPUMCSubtargetInfo);
  TargetRegistry::RegisterMCCodeEmitter(getTheLGGPUTarget(),
                                        createLGGPUMCCodeEmitter);
  TargetRegistry::RegisterMCAsmBackend(getTheLGGPUTarget(),
                                       createLGGPUAsmBackend);
  TargetRegistry::RegisterMCInstPrinter(getTheLGGPUTarget(),
                                        createLGGPUMCInstPrinter);
}
