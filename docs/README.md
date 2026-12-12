# Rivet 文档

从[项目首页](../README.md)查看安装说明与端到端示例。下表按使用场景列出入口。

| 我想做什么 | 从这里开始 |
| --- | --- |
| 创建、切片和计算张量 | [Tensor 指南](tensor/README.md) · [Rust 与 Python 对照](tensor/parity.md) |
| 训练模型或计算导数 | [自动微分设计](autograd/README.md) · [旧版线性回归](autograd/training.md) · [旧版支持矩阵](autograd/support.md) |
| 搭建数据流水线 | [流水线 IR 与 DAG](pipeline-ir.md) · [视觉处理](vision/README.md) |
| 了解实现与性能 | [各 crate 架构图](arch-lini/README.md) · [性能报告](perf/README.md) |

## 自动微分开发进度

[设计说明](autograd/design.md)介绍直接线性化与转置。[开发路线图](todo.md)从广播平方和的双端验收开始，依次覆盖运行时、高阶变换、编译组合和规模化。[旧版验收记录](autograd/validation.md)保留历史测试与性能数据。
