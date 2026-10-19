# LGGPU target: native MC components and SelectionDAG code generation.
# The generated/ dir is produced by tools/gen_td.py -- never hand-edit it.

set(LLVM_TARGET_DEFINITIONS LGGPU.td)

tablegen(LLVM LGGPUGenInstrInfo.inc -gen-instr-info)
tablegen(LLVM LGGPUGenRegisterInfo.inc -gen-register-info)
tablegen(LLVM LGGPUGenSubtargetInfo.inc -gen-subtarget)
tablegen(LLVM LGGPUGenDAGISel.inc -gen-dag-isel)
tablegen(LLVM LGGPUGenCallingConv.inc -gen-callingconv)
tablegen(LLVM LGGPUGenSDNodeInfo.inc -gen-sd-node-info)
add_public_tablegen_target(LGGPUCommonTableGen)

add_llvm_component_group(LGGPU)

include_directories(${CMAKE_CURRENT_SOURCE_DIR})

add_subdirectory(MCTargetDesc)
add_subdirectory(AsmParser)
add_subdirectory(Disassembler)
add_subdirectory(TargetInfo)
add_subdirectory(CodeGen)
