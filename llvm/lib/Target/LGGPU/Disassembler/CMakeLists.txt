include_directories( ${CMAKE_CURRENT_BINARY_DIR}/.. ${CMAKE_CURRENT_SOURCE_DIR}/.. )

add_llvm_component_library(LLVMLGGPUDisassembler
  LGGPUDisassembler.cpp

  LINK_COMPONENTS
  LGGPUDesc
  LGGPUInfo
  MC
  MCDisassembler
  Support

  ADD_TO_COMPONENT
  LGGPU
)

add_dependencies(LLVMLGGPUDisassembler LGGPUCommonTableGen)
