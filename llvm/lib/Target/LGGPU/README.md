# LGGPU 后端阅读入口

这里是实际源码目录，直接在当前 LLVM Git 仓库编辑、查看 diff 和提交。
LLVM 版本为 llvmorg-22.1.8；本地开发分支是 lggpu-learning。

建议先读：

1. `LGGPUTargetMachine.cpp`：pass 如何接入 LLVM 编译管线。
2. `LGGPUISelLowering.cpp`：值类型、参数和返回值如何进入寄存器。
3. `LGGPUISelDAGToDAG.cpp`：从 `Select` 和普通 `ISD::ADD` 开始。
4. `LGGPUInstrInfo.cpp`：元组如何逐字拷贝；`LGGPURegisterInfo.cpp`：保留寄存器。
5. `LGGPUMCInstLower.cpp`：机器IR的活性信息与真正编码字段的区别。
6. `MCTargetDesc/`：MC指令如何编码；`AsmParser/`和`Disassembler/`处理汇编往返。

Intrinsics 的实际定义在 LLVM 标准位置
`llvm/include/llvm/IR/IntrinsicsLGGPU.td`。
最小 LLVM 测试在 `llvm/test/CodeGen/LGGPU/basic.ll`，可跟踪加法和返回第二个
参数的路径；更广的 KCD/CPU 测试工具仍保留在外层实验仓库。

`generated/`来自公开ISA目录和生成器，不能直接手改。C++选择路径、
TableGen类型/依赖声明、MC真实字段必须保持一致。P0是入口活跃lane掩码；
CHECK是保守完成边界；未建模IR必须清楚拒绝，不能靠删检查“简化”。

现有构建在外层`build`，不在源码树。正常学习修改无需导出bundle；需要
把本地LLVM提交保存到外层交付包时，再运行外层`tools/llvm_source.py export`。
