add_llvm_component_library(LLVMLGGPUInfo
  LGGPUTargetInfo.cpp

  LINK_COMPONENTS
  MC
  Support

  ADD_TO_COMPONENT
  LGGPU
)
