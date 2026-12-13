# Rivet 自动微分

[文档首页](../README.md) · [实施路线图](../todo.md) · [旧版使用指南与实验记录](legacy-README.md)

自动微分是 `rivet-core` 的内置能力，使用 `--no-default-features` 时也可用。已有项目请从 Cargo 依赖的 `features` 列表中移除 `autograd`。普通张量按需建图，推理可使用 Rust 的 `rivet_core::autograd::no_grad` 或 Python 的 `rivet.autograd.no_grad()`。

[Pliron 可微分编译器设计](ir-migration.md)说明高层 IR、线性化与转置、可插拔后端和现有手写 IR 的迁移路线。

[线性化残差与重算](residuals.md)介绍残差来源、内存预算与符号零。

[跨层算子目录](operation-catalog.md)列出设备入口、语义操作、分解依赖与变换覆盖。
[原语注册](primitives.md#统一注册与能力查询)介绍统一定义、后端实现和[自动生成的规则矩阵](primitive-rules.md)。

[抽象值、切空间与符号形状](abstract-types.md)介绍多类型 IR、离散方向和动态形状特化。

[按已知输入切分程序](partial-eval.md)介绍如何在多次调用间复用参数预处理结果。

本目录的设计目标是让即时训练、函数变换和编译执行共享一套求导规则。下面五篇是目标规范。文中的类型、签名和 IR 均为设计示意，交付状态以路线图中的双端验收为准。旧版指南、算子覆盖和性能数据只描述对应版本。

| 阅读问题 | 规范 |
| --- | --- |
| 从一次前向怎样得到 JVP、VJP 和高阶导数？ | [直接线性化与转置](design.md) |
| 哪些约束交给 Rust，哪些留在运行时？ | [五层架构与原语协议](architecture.md) |
| 怎样判定一段程序可以转置？ | [SSA、线性指令与验证器](ir.md) |
| 动态分支、残差、梯度槽和编译如何协作？ | [即时执行与资源管理](execution.md) |
| Rust 和 Python 调用者能依赖哪些行为？ | [双端 API 契约和验收样例](contract.md) |

第一次实现从 [M1](../todo.md#m1) 的广播平方和开始。沿同一个例子检查前向值、残差、线性程序、转置和叶子累加，能在接入编译后端之前定位语义分歧。

实现示例见[原语查询与线性映射](primitives.md)，验证命令及结果见[验收记录](acceptance.md)。

[分支、循环与隐式求解](control.md)说明控制流的追踪边界和求解器契约。

[实数求解、分解与特殊函数](real_math.md)列出矩阵因子约定、奇异输入和可微参数范围。

[复数和混合精度](complex_precision.md)给出实内积、共轭、全纯性检查和主参数精度约定。

[CUDA 运行时](cuda_runtime.md)与[设备端程序](cuda_program.md)介绍异步生命周期、编译、转置、重算和网格。

[自定义规则复验](custom_acceptance.md) · [Taylor 模式](taylor.md) · [矩阵自由曲率和稀疏导数](curvature.md)

[最新验收记录](acceptance.md#release-recheck) · [数值边界](boundaries.md) · [科学计算](scientific.md) · [七类工作负载](workloads.md) · [规模与开销](scaling.md)
