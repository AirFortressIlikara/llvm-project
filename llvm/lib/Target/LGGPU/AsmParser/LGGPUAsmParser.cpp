//===-- LGGPUAsmParser.cpp - LG200 assembler parser -----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The parser is deliberately thin: it grabs the raw operand region text and
// hands it to the shared table-driven core (LGGPUTableCore.cpp), which owns
// the grammar.  This keeps the assembler, printer, emitter and disassembler
// on one semantic implementation.
//
//===----------------------------------------------------------------------===//

#include "LGGPUTableCore.h"
#include "MCTargetDesc/LGGPUMCTargetDesc.h"
#include "TargetInfo/LGGPUTargetInfo.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCParser/MCAsmParser.h"
#include "llvm/MC/MCParser/MCAsmParserExtension.h"
#include "llvm/MC/MCParser/MCParsedAsmOperand.h"
#include "llvm/MC/MCParser/MCTargetAsmParser.h"
#include "llvm/MC/MCStreamer.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/Compiler.h"

using namespace llvm;

namespace {

// One parsed operand: the whole instruction core state.  The matcher is a
// direct translation of core state to MCInst, so the operand list carries a
// single payload rather than per-field operands.
class LGGPUOperand : public MCParsedAsmOperand {
public:
  explicit LGGPUOperand(lgpu::Inst I) : I(std::move(I)) {}
  lgpu::Inst I;
  const MCExpr *Target = nullptr;

  void print(raw_ostream &OS, const MCAsmInfo &) const override {
    OS << lgpu::format(I);
  }
  bool isToken() const override { return false; }
  bool isReg() const override { return false; }
  MCRegister getReg() const override { return 0; }
  bool isImm() const override { return false; }
  bool isMem() const override { return false; }
  SMLoc getStartLoc() const override { return SMLoc(); }
  SMLoc getEndLoc() const override { return SMLoc(); }
};

class LGGPUAsmParser : public MCTargetAsmParser {
  const MCSubtargetInfo &STI;

public:
  LGGPUAsmParser(const MCSubtargetInfo &STI, MCAsmParser &Parser,
                 const MCInstrInfo &MII, const MCTargetOptions &Options)
      : MCTargetAsmParser(Options, STI, MII), STI(STI) {
    setAvailableFeatures(STI.getFeatureBits());
  }

  bool parseInstruction(ParseInstructionInfo &Info, StringRef Name,
                        SMLoc NameLoc, OperandVector &Operands) override;
  bool matchAndEmitInstruction(SMLoc IDLoc, unsigned &Opcode,
                               OperandVector &Operands, MCStreamer &Out,
                               uint64_t &ErrorInfo,
                               bool MatchingInlineAsm) override;

  // Not used: the table core owns register parsing.
  bool parseRegister(MCRegister & /*Reg*/, SMLoc & /*StartLoc*/,
                     SMLoc & /*EndLoc*/) override {
    return true;
  }
  ParseStatus tryParseRegister(MCRegister & /*Reg*/, SMLoc & /*StartLoc*/,
                               SMLoc & /*EndLoc*/) override {
    return ParseStatus::NoMatch;
  }
  void convertToMapAndConstraints(unsigned /*Kind*/,
                                  const OperandVector & /*Operands*/) override {}
};

bool LGGPUAsmParser::parseInstruction(ParseInstructionInfo & /*Info*/,
                                      StringRef Name, SMLoc NameLoc,
                                      OperandVector &Operands) {
  lgpu::initMaps(STI);
  const int row = lgpu::findRowByName(Name.str());
  if (row < 0)
    return Error(SMLoc(), "unknown instruction mnemonic '" + Name + "'");
  // Symbols belong to LLVM MC, not the numeric ISA codec. Parse branch target
  // expressions here, let the shared core validate the ordinary operands, and
  // hand unresolved expressions to the same fixup path used by llc.
  if (Name == "b" || Name == "cb" || Name == "czb") {
    std::string Region;
    if (Name != "b") {
      StringRef Condition;
      if (getParser().parseIdentifier(Condition) ||
          getParser().parseToken(AsmToken::Comma))
        return true;
      Region = Condition.str() + ", ";
    }
    const MCExpr *Target;
    if (getParser().parseExpression(Target))
      return true;
    int64_t Absolute;
    bool IsAbsolute = Target->evaluateAsAbsolute(Absolute);
    Region += IsAbsolute ? std::to_string(Absolute) : "0";
    lgpu::Inst I;
    std::string Err;
    if (!lgpu::parse((unsigned)row, Region, I, Err))
      return Error(NameLoc, Err);
    auto Operand = std::make_unique<LGGPUOperand>(std::move(I));
    Operand->Target = IsAbsolute ? nullptr : Target;
    Operands.push_back(std::move(Operand));
    return getParser().parseToken(AsmToken::EndOfStatement);
  }
  // Raw operand region: everything from the first operand token to the end of
  // statement.  The framework has already lexed one token past the mnemonic,
  // and LexUntilEndOfStatement scans from *after* the current token -- so the
  // region must start at the current token's own location or the first operand
  // is silently dropped.
  std::string Region;
  if (!getLexer().getTok().is(AsmToken::EndOfStatement)) {
    const char *Begin = getLexer().getTok().getLoc().getPointer();
    StringRef Tail = getLexer().LexUntilEndOfStatement();
    Region.assign(Begin, Tail.data() + Tail.size() - Begin);
  }
  lgpu::Inst I;
  std::string err;
  if (!lgpu::parse((unsigned)row, Region, I, err))
    return Error(SMLoc(), err);
  Operands.push_back(std::make_unique<LGGPUOperand>(std::move(I)));
  // Consume the end-of-statement token.
  getLexer().Lex();
  return false;
}

bool LGGPUAsmParser::matchAndEmitInstruction(SMLoc IDLoc, unsigned & /*Opcode*/,
                                             OperandVector &Operands,
                                             MCStreamer &Out,
                                             uint64_t & /*ErrorInfo*/,
                                             bool MatchingInlineAsm) {
  if (Operands.size() != 1)
    return Error(IDLoc, "malformed instruction");
  const auto &Op = static_cast<const LGGPUOperand &>(*Operands[0]);
  MCInst MI;
  lgpu::instToMCInst(Op.I, MI);
  if (Op.Target)
    MI.getOperand(MI.getNumOperands() - 1) = MCOperand::createExpr(Op.Target);
  Out.emitInstruction(MI, STI);
  return false;
}

} // namespace

extern "C" LLVM_ABI LLVM_EXTERNAL_VISIBILITY void LLVMInitializeLGGPUAsmParser() {
  RegisterMCAsmParser<LGGPUAsmParser> X(getTheLGGPUTarget());
}
