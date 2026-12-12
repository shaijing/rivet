# Rivet 文档

从[项目首页](../README.md)查看安装说明与端到端示例。下表按使用场景列出入口。

| 我想做什么 | 从这里开始 |
| --- | --- |
| 创建、切片和计算张量 | [Tensor 指南](tensor/README.md) · [Rust 与 Python 对照](tensor/parity.md) |
| 训练模型或计算导数 | [自动微分指南](autograd/README.md) · [线性回归](autograd/training.md) · [求导支持矩阵](autograd/support.md) |
| 搭建数据流水线 | [流水线 IR 与 DAG](pipeline-ir.md) · [视觉处理](vision/README.md) |
| 了解实现与性能 | [各 crate 架构图](arch-lini/README.md) · [性能报告](perf/README.md) |

## 自动微分开发进度

[设计说明](autograd/design.md)介绍现有接口和引擎。[验收记录](autograd/validation.md)汇总测试范围与性能数据。

[开发路线图](todo.md)以 JAX 的函数变换能力为目标，按高阶内核、变换体系和框架验收三个里程碑推进。复选框表示待实现或待复验的内容。
