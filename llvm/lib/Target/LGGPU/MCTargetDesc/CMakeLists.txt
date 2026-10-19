include_directories( ${CMAKE_CURRENT_BINARY_DIR}/.. ${CMAKE_CURRENT_SOURCE_DIR}/.. )

add_llvm_component_library(LLVMLGGPUDesc
  LGGPUMCAsmInfo.cpp
  LGGPUMCCodeEmitter.cpp
  LGGPUMCInstPrinter.cpp
  LGGPUMCTargetDesc.cpp
  ../LGGPUTableCore.cpp

  LINK_COMPONENTS
  LGGPUInfo
  MC
  MCDisassembler
  Support
  TargetParser

  ADD_TO_COMPONENT
  LGGPU
)

add_dependencies(LLVMLGGPUDesc LGGPUCommonTableGen)
