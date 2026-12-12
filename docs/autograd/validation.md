# 自动微分验收与性能对照

> 历史资料。本文记录旧实现，目标设计见[自动微分目录](README.md)，新进度见[路线图](../todo.md)。

## 环境和范围

2026-12-12，Linux x86_64，Intel Core Ultra 7 270K Plus，Rust 1.100.1，CPython 3.13.15。对照版本为 `f34f7fb`。功能入口见[自动微分指南](legacy-design.md)。默认 Python 扩展已启用 CPU 自动微分，Rust 构建需启用 `rivet-core/autograd`。

[执行矩阵](../../tests/autograd/validation/test_autograd_orders.py)从真实 BackendOp 注册表读取名称，核对两阶查询返回的集合。229 个名称的执行覆盖分为 179 个 Python 通用入口、14 个[空间与频域入口](../../tests/autograd/validation/test_autograd_spatial_orders.py)及 36 个 [Rust 入口](../../crates/rivet-core/tests/autograd/validation/autograd_orders.rs)。同一个名称还可能对应多个 Rust 方法。注册表没有穷举每个形状或选项。前向支持、数据操作数的反向支持、掩码或索引是否可导是三个独立问题。

## 数值缺陷

| 用例 | 先前结果 | 修复后 |
| --- | ---: | ---: |
| 先对 b 求 a·sin(b) 的导数，再对 a 求导，b=0.5 | 0 | 0.8775825618903728 |
| F32 Tensor 幂，x=0.5，n=4，种子 1e38 | +∞ | 约 5e37 |
| F32 Tensor 幂，x=1e−25，n=3，种子 1e30 | 0 | 约 3e−20 |
| F32 除法分母，x=1e−20，y=1e20，种子 1e30 | −0 | 约 −1e−30 |
| F32 位模式 0x3f808001 转 BF16 再提升 | 0x3f800000 | 0x3f810000 |

[混合偏导](../../tests/autograd/transforms/test_autograd_mixed.py)覆盖八种局部函数、闭包、别名、反序参数与非连续种子。对[幂和除法](../../tests/autograd/operators/test_autograd_power_division.py)及[极值](../../tests/autograd/operators/test_autograd_extremes.py)使用解析结果与高精度参考，单独检查符号，并在非零微小值上使用零绝对容差。[前向模式](../../tests/autograd/validation/test_autograd_forward.py)还核对 JVP 与 VJP 的内积恒等式和四种二阶组合。

## 本地源码与数值对照

| 框架 | 对照内容 | Rivet 的选择 |
| --- | --- | --- |
| PyTorch `baee9fdf` | `torch/autograd/__init__.py` 的多目标梯度、`tools/autograd/derivatives.yaml` 的归约与选择规则 | 同一遍历支持多个根和中间目标。无索引极值均分，返回索引时按前向位置回传。重复覆盖只给最后一个写入者梯度。 |
| JAX `907b63dcc5` | `jax/_src/api.py` 的函数变换、`lax/slicing.py` 的 gather 与 scatter 转置 | 复用固定点线性化，支持树形种子和参数。单输入 VJP 仍直接返回 Tensor，该历史版本的函数变换最多两层，当前数据见[进度](progress.md)。 |
| Candle `27c7147` | `candle-core/src/backprop.rs` 中 GradStore 和并列值掩码 | 梯度容器使用逻辑身份，提供借用读取和所有权移除。持久梯度另行原子提交。 |
| Burn `b774326` | `burn-autodiff` 的检查点策略和乘积零值处理 | 以固定分段或用户成本控制重算。前后缀递推同时处理单零和多零处的高阶项。 |

PyTorch 和 JAX 用于可执行数值对照，Candle 和 Burn 用于源码与设计对照。非光滑点按各个算子的文档约定。低精度结果若与解析值冲突，使用存储后的输入和更高精度确认。

## Release 复测

在同机相同输入上交替检查。时间为每次调用的中位数。单线程函数变换固定 CPU 6，Rayon 单线程，64×128 F32，七轮。共享图使用 4×4 F32，深度 10,000，九轮，以开始支持多根查询的 `53fe020` 为基线。程序及更详细的内存定义见[微基准](baseline.md)、[图存储](graph-storage.md)和[执行计划](legacy-execution.md)。

| 操作 | 对照 µs | 最终 µs |
| --- | ---: | ---: |
| 未追踪前向 | 46.233 | 45.766 |
| 构建 VJP | 45.556 | 45.679 |
| 一阶求导 | 117.810 | 109.394 |
| 二阶求导 | 197.623 | 186.380 |
| 重复浮点幂 VJP | 96.092 | 51.889 |
| 重复分母 VJP | 8.368 | 3.594 |
| 共享图重复 VJP | 6804.946 | 3033.559 |
| 共享图直接查询 | 6656.957 | 5415.053 |

三轮 4×4 微基准中，add、mul、transpose 和 narrow 的追踪分配次数从 7、13、5、11 降至 6、10、4、10。关闭 feature 与启用但未追踪的分配次数保持相同，均为 5、5、3、3。包含释放的追踪转置从 74.508 到 80.533 ns，narrow 从 108.040 到 115.480 ns。单独计时构图时，转置从 D 阶段 85.78 到最终 84.66 ns。节点从 D 阶段的 96 B 增至 120 B，包含内联边和可选调试状态的初始化槽。4×4 乘法每结果存活空间从 592 B 降至 568 B，三输入 LayerNorm 从 688 B 增至 712 B。逐组释放后分配器计数均归零。

5 万节点链的反传峰值 RSS 从 22,848 降至 21,692 KiB，释放后从 21,612 降至 19,540 KiB。另一个深度 10,000 的多根实验中，首次反传后 RSS 从 49,968 升至 52,640 KiB，两个图都释放后从 57,436 升至 62,228 KiB。缓存计划和分配器持有内存会影响 RSS。批量、重算和调度的单独数据见[分块 VJP](batched.md)、[检查点](checkpoint.md)、[自动混合精度](mixed-precision.md)和[并行反传](parallel.md)。

## 解码后 CIFAR-10

离线训练集、batch 128、3 个 epoch，取第 2 和第 3 个 epoch 的稳态吞吐量。各设置独立运行三轮，表中为中位数，单位 img/s。固定 4 worker 的独立测量从 1,313,350 到 1,321,782。下表为复用同一份缓存的 worker sweep。

| worker | Normalize → CHW 对照 | 最终 | ToTensor → Normalize 对照 | 最终 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 278727 | 660059 | 240882 | 245275 |
| 1 | 488407 | 485158 | 221531 | 223855 |
| 2 | 764554 | 760410 | 592593 | 737809 |
| 4 | 1331707 | 1316417 | 982693 | 1201652 |
| 8 | 1373700 | 1368480 | 1367093 | 1386592 |
| 16 | 1318090 | 1316243 | 1311830 | 1319614 |

新增回调错误变体后，0 worker 的 Normalize → CHW 一度降到 226,105 img/s。固定同一 CPU 逐版测量、拆开裁剪和布局转换，并检查采样与生成代码后，发现写入迭代器在成功路径反复销毁预先构造的错误。将错误构造移入迭代提前耗尽分支，同时保留短迭代器、超长迭代器和容量校验。三通道查表、NHWC 到 NCHW 专用循环和写入最终对齐分配的方式均保留。
