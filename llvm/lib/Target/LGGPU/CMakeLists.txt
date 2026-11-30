# LGGPU target: native MC components and SelectionDAG code generation.
# The generated/ dir is produced by tools/gen_td.py -- never hand-edit it.

set(LLVM_TARGET_DEFINITIONS LGGPU.td)

llvm_tablegen(LGGPUGenInstrInfo.inc -gen-instr-info)
llvm_tablegen(LGGPUGenRegisterInfo.inc -gen-register-info)
llvm_tablegen(LGGPUGenSubtargetInfo.inc -gen-subtarget)
# No -gen-dag-isel: the .td declares no patterns and selection is written by
# hand, so the generated matcher would be a zero-length table.  The matcher
# entry point is provided by LGGPUISelDAGToDAG.cpp instead.
llvm_tablegen(LGGPUGenCallingConv.inc -gen-callingconv)
llvm_tablegen(LGGPUGenSDNodeInfo.inc -gen-sd-node-info)
add_public_tablegen_target(LGGPUCommonTableGen)

add_llvm_component_group(LGGPU)

include_directories(${CMAKE_CURRENT_SOURCE_DIR})

add_subdirectory(MCTargetDesc)
add_subdirectory(AsmParser)
add_subdirectory(Disassembler)
add_subdirectory(TargetInfo)
add_subdirectory(CodeGen)
