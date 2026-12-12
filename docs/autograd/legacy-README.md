# 自动微分

> 历史资料。本文记录旧实现，目标设计见[自动微分目录](README.md)，新进度见[路线图](../todo.md)。

[文档首页](../README.md) · [Tensor 指南](../tensor/README.md) · [设计说明](legacy-design.md)

Rust 启用 `rivet-core/autograd`，Python 从 `rivet.autograd` 导入。CPU F32/F64 支持[多层函数求导](higher.md)。先读[建图与记录模式](recording.md)，再用[线性回归](training.md)运行一次训练。

## 选择接口

| 任务 | 指南 |
| --- | --- |
| 查询已构建的图 | [读取梯度](gradients.md) · [检查与导出计算图](inspection.md) |
| 对函数求导 | [多个输入](multi.md) · [辅助输出](auxiliary.md) · [二阶与混合偏导](higher.md) |
| 计算方向导数 | [JVP 与线性化](forward.md) · [符号零](symbolic.md) · [VJP](vjp.md) · [Jacobian、Hessian 与 HVP](jacobian.md) |
| 处理批次 | [逐样本 vmap](vmap.md) · [同一图的批量 VJP](batched.md) |
| 处理嵌套参数 | [Python 参数树](parameter-trees.md) · [Rust 参数树](rust-trees.md) · [Rust TensorTree](vjp-tree.md) |
| 扩展与排错 | [自定义导数](custom.md) · [梯度检查](check.md) · [Hook 与异常定位](debug.md) |
| 控制训练成本 | [检查点与重放](checkpoint.md) · [并行反传](parallel.md) · [低精度输入](precision.md) · [混合精度](mixed-precision.md) · [损失缩放](scaler.md) |

## 查找算子的求导规则

先查[支持矩阵](support.md)确认阶数、类型和限制，再按算子族查看公式和边界行为。

- 基础运算包括[算术与广播](arithmetic.md)、[数学函数](math.md)、[激活](activation.md)、[形状与归约](shape.md)。
- 选择与统计包括[极值与裁剪](extrema.md)、[统计与累积](statistics.md)、[排序与分位数](ordering.md)、[掩码](masks.md)。
- 数据布局包括[索引与切片](indexing.md)、[高级索引与更新](advanced.md)、[填充](padding.md)。
- 向量和矩阵包括[范数与相似度](vector.md)、[特征归一化](normalization.md)、[融合矩阵运算](affine.md)、[结构化线性代数](structured.md)。
- 空间与信号处理包括[卷积和池化](spatial.md)、[插值与折叠](interpolation.md)、[网格采样](grid.md)、[FFT 与 STFT](spectral.md)。

## 引擎与验证

[数组程序、抽象求值与算子级批量化](legacy-ir.md)

[实施进度](progress.md) · [多层架构](legacy-architecture.md) · [框架对照](parity.md) · [基线审计](trace-audit.md)

- [共享契约](legacy-contract.md) · [接口分类](inventory.md) · [扩展评估](extensions.md)
- [图存储与快照](graph-storage.md) · [执行计划与工作区](legacy-execution.md)
- [接入前性能基线](baseline.md) · [验收与性能对照](validation.md)
