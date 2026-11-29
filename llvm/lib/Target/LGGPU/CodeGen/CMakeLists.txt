include_directories( ${CMAKE_CURRENT_BINARY_DIR}/.. ${CMAKE_CURRENT_SOURCE_DIR}/.. )

add_llvm_component_library(LLVMLGGPUCodeGen
  ../LGGPUAsmPrinter.cpp
  ../LGGPUISelDAGToDAG.cpp
  ../LGGPUISelDAGMem.cpp
  ../LGGPUISelDAGIntrinsic.cpp
  ../LGGPUISelDAGBranch.cpp
  ../LGGPUISelDAGConvert.cpp
  ../LGGPUISelDAGALU.cpp
  ../LGGPUISelDAGF64.cpp
  ../LGGPUISelLowering.cpp
  ../LGGPUFlatLoadFence.cpp
  ../LGGPULoopLoadHoist.cpp
  ../LGGPUUnmodelledCheck.cpp
  ../LGGPUNarrowIntOps.cpp
  ../LGGPUNativeGroupLoop.cpp
  ../LGGPUOpenCLLowering.cpp
  ../LGGPUUniformControl.cpp
  ../LGGPUDot4.cpp
  ../LGGPUMatrixize.cpp
  ../LGGPUSIMTControl.cpp
  ../LGGPUIfConvert.cpp
  ../LGGPULowerSMAtomics.cpp
  ../LGGPUInstrInfo.cpp
  ../LGGPUMCInstLower.cpp
  ../LGGPURegisterInfo.cpp
  ../LGGPUSubtarget.cpp
  ../LGGPUMachineFunctionInfo.cpp
  ../LGGPUSchedStrategy.cpp
  ../LGGPUWideLoad.cpp
  ../LGGPUTargetMachine.cpp

  LINK_COMPONENTS
  Analysis
  AsmPrinter
  CodeGen
  Core
  LGGPUDesc
  LGGPUInfo
  MC
  SelectionDAG
  Support
  Target
  TransformUtils

  ADD_TO_COMPONENT
  LGGPU
)

add_dependencies(LLVMLGGPUCodeGen LGGPUCommonTableGen)
