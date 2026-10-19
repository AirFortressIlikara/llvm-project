//===-- LGGPUSelectionDAGInfo.h - SelectionDAG info for LGGPU ---*- C++ -*-===//
#ifndef LLVM_LIB_TARGET_LGGPU_LGGPUSELECTIONDAGINFO_H
#define LLVM_LIB_TARGET_LGGPU_LGGPUSELECTIONDAGINFO_H

#include "llvm/CodeGen/SelectionDAGTargetInfo.h"

#define GET_SDNODE_ENUM
#include "LGGPUGenSDNodeInfo.inc"

namespace llvm {

class LGGPUSelectionDAGInfo : public SelectionDAGTargetInfo {
public:
  // No special DAG lowering needed for phase 2.
};

} // namespace llvm

#endif
