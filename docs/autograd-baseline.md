# 自动微分接入前的 CPU 推理基线

2026-12-12 在 Intel Core Ultra 7 270K Plus、Linux x86_64、Rust 1.100.1、CPython 3.13.15 上测量。参考源码为 `8d17da6`。Rust 微基准只在该快照上补入相同的测量代码。A 阶段另外测量关闭和开启 `autograd` 的构建。三者都使用默认分配器，均未记录计算图。

## 小张量

[autograd_baseline](../crates/rivet-core/benches/autograd_baseline.rs) 使用预先构造的 4×4 连续 CPU F32 输入。固定逻辑 CPU 2，Rayon 单线程。每轮启动独立进程，Criterion 预热 300 ms、测量 1 s、采样 40 次。表中时间单位为 ns，取各轮估计值的中位数。括号内列出原快照三次估计值。结果包含输出销毁。

| 操作 | 参考快照 | A 关闭 feature | A 开启 feature | 每次分配 | 写入数据 |
| --- | ---: | ---: | ---: | ---: | ---: |
| add | 69.384（69.140、69.555、69.384） | 69.013 | 71.151 | 5 | 64 B |
| mul | 70.555（70.555、69.756、71.025） | 69.236 | 71.045 | 5 | 64 B |
| transpose(0, 1) | 35.664（35.664、35.608、36.167） | 35.559 | 35.624 | 3 | 0 B |
| narrow(0, 1, 2) | 36.831（36.773、36.831、37.333） | 36.882 | 36.738 | 3 | 0 B |

[分配计数器](../crates/rivet-core/benches/support/mod.rs) 在计时外统计一次预热后的调用，包含 Rust 全局分配与重新分配。三组计数一致。两个视图共享输入 storage，元数据仍有分配。关闭 feature 的加法三轮在 66.811–76.357 ns 之间，重新测量时需关注运行间波动。

## 元数据与进程峰值内存

三组中 `size_of::<Tensor>()` 均为 8 B，`Tensor_` 内联部分均为 80 B。内联大小不含 Arc 引用计数、形状和步幅的堆分配以及底层数据。

在 Criterion 统计分析之前，保留同一输入的 100,000 个独立转置视图，从 Linux `/proc/self/status` 读取 VmHWM。下表单位为 KiB，每列按运行顺序对应。本次两处采样的 VmRSS 与各自 VmHWM 相同。数字包括进程、分配器与持有句柄的 Vec，不能用来精确推算单个节点的字节数。

| 配置 | 创建前峰值 | 持有视图时峰值 |
| --- | --- | --- |
| 参考快照 | 4,188 / 4,388 / 4,288 | 22,096 / 22,296 / 22,196 |
| A 关闭 feature | 4,456 / 4,196 / 4,256 | 22,364 / 22,104 / 22,164 |
| A 开启 feature | 4,140 / 4,244 / 4,196 | 22,112 / 22,216 / 22,104 |

## Decoded CIFAR-10

Release 扩展，离线缓存，batch 128，4 workers，3 epochs。每次取第 2、3 轮的稳态吞吐，管线为 `Normalize().hwc_to_chw()`。先运行快照，再运行 A 阶段版本，每组独立启动三次。

| 版本 | 三次 img/s | 均值 img/s | 中位数 img/s |
| --- | --- | ---: | ---: |
| 参考快照 | 1,334,015 / 1,319,528 / 1,324,846 | 1,326,130 | 1,324,846 |
| A 开启 feature | 1,337,733 / 1,344,555 / 1,353,081 | 1,345,123 | 1,344,555 |

本次未改动图像内核。以上数据作为后续加入历史字段和追踪逻辑时的对照。当前没有实际追踪模式，构图、反传和释放成本留到引擎接入后测量。

## 复测

在仓库根目录执行。微基准使用 Cargo 默认 bench 优化配置。下例把运行进程固定在 CPU 2，可按机器调整。Python 图像基准保持正常多核调度。

```bash
source .venv/bin/activate
for features in bench-internals bench-internals,autograd; do
  exe=$(cargo bench -j 12 -p rivet-core --bench autograd_baseline \
    --features "$features" --no-run --message-format=json | python -c '
import json, sys
for item in map(json.loads, sys.stdin):
    if item.get("executable") and item["target"]["name"] == "autograd_baseline":
        print(item["executable"])
')
  for i in 1 2 3; do
    RAYON_NUM_THREADS=1 python -c '
import os, sys
os.sched_setaffinity(0, {2})
os.execv(sys.argv[1], sys.argv[1:])
' "$exe" --bench --noplot
  done
done

maturin develop --release -j 12
for i in 1 2 3; do
  .venv/bin/python bench/compare_cifar10_torchvision_rivet_decoded.py \
    --offline --batch 128 --workers 4 --epochs 3
done
```

## B 阶段复测

在同一机器上按上面的 CPU 绑定和 Criterion 配置复测，启用 `autograd`，输入均为未追踪值。B 阶段在 Tensor 元数据中保存可选历史，内联部分从 80 B 增至 88 B，公开句柄仍为 8 B。关闭 feature 时元数据仍为 80 B。

| 操作 | 三次估计值（ns） | 中位数（ns） | 每次分配 |
| --- | --- | ---: | ---: |
| add | 67.248 / 67.155 / 67.686 | 67.248 | 5 |
| mul | 66.902 / 66.633 / 67.564 | 66.902 | 5 |
| transpose(0, 1) | 35.832 / 35.852 / 36.682 | 35.852 | 3 |
| narrow(0, 1, 2) | 37.060 / 36.945 / 37.816 | 37.060 | 3 |

初版转置和窄切片的中位数为 40.505 ns 和 39.162 ns。将线程局部模式检查移至追踪分支后，复测仍有额外开销。最终让已校验的转置和窄切片直接共享布局，避免再次计算逻辑字节数，并在布局操作处启用内联。这两种变换不会增加元素个数。广播和其他可能扩大的布局仍要校验逻辑字节数。持有 10 万个视图时三次进程峰值分别为 22,120、22,032、21,980 KiB。

最终 Release 构建与 `613289a` 的扩展在相同配置下交替运行三轮，CIFAR-10 仍使用 4 workers、batch 128、3 epochs。

| 版本 | 三次 img/s | 均值 img/s |
| --- | --- | ---: |
| `613289a` | 1,345,315 / 1,337,408 / 1,332,731 | 1,338,485 |
| B 阶段 | 1,318,927 / 1,319,802 / 1,322,639 | 1,320,456 |

平均吞吐下降 1.35%。小张量视图优化前的三轮同机对照差值为 −1.65%。修正视图开销后，整条流水线仍有小幅差距。此次未改动图像归一化、布局转换内核或 worker 调度。现有测量无法将端到端差距归因于某一项改动。

## 自动微分验收

参考提交 `c262e26`。在上面的机器上执行以下脚本，三个配置分别启动新进程，默认各运行三轮。按机器调整 CPU 编号，省略 `--cpu` 可使用系统调度。脚本使用 Cargo 的 bench 优化配置。在 Linux 读取内存，若启用但不追踪的分配次数与关闭 feature 不同，脚本会以非零状态退出。

```bash
.venv/bin/python bench/check_autograd.py --cpu 2
```

下表每格表示三次 Criterion 时间估计的中位数（ns）和单次预热调用的 Rust 分配次数。追踪组的两个输入均为叶子。此处仅计前向和结果销毁，反传另测。

| 4×4 F32 | 关闭 feature | 启用但不追踪 | 追踪 |
| --- | ---: | ---: | ---: |
| add | 72.027 / 5 | 68.781 / 5 | 118.960 / 7 |
| mul | 71.700 / 5 | 69.795 / 5 | 184.900 / 13 |
| transpose | 36.636 / 3 | 36.786 / 3 | 74.784 / 5 |
| narrow | 39.022 / 3 | 40.017 / 3 | 108.470 / 11 |

四项无追踪调用均无新增分配。计时差异会受到调度与分配器缓存影响。启用 feature 时内联元数据保持 88 B，关闭时为 80 B。

### 保留计算图与释放

[测量代码](../crates/rivet-core/benches/autograd_baseline.rs) 用同一个不追踪的常量乘以 4×4 F32 叶子，连续创建 50,000 个乘法节点。反传前后检查梯度、弱引用与常量存储所有权。下表是独立进程的一次采样，单位 KiB。

| 配置 | 起始 RSS | 前向结束 RSS | 反传峰值 VmHWM | 释放后 RSS |
| --- | ---: | ---: | ---: | ---: |
| 关闭 feature | 4,740 | 4,740 | 无反传 | 4,740 |
| 启用但不追踪 | 5,608 | 5,864 | 无反传 | 5,864 |
| 追踪 | 5,324 | 20,292 | 22,788 | 21,696 |

追踪进程前向 RSS 增量约合每个乘法节点 307 B，包含边、布局、常量快照和分配器开销。释放后 RSS 仍高于初始值。RSS 衡量进程驻留页，不能直接说明哪些张量仍存活。单独的[多轮训练测试](../crates/rivet-core/tests/autograd_completion.rs)连续运行 256 步，每步先故意提供错误种子，再正常反传并更新参数。旧参数和损失的弱引用须失效，共享常量须恢复独占存储。

同机 Release CIFAR-10 配置仍为 4 workers、batch 128、3 epochs。三轮交替运行，原版本 1,311,158 / 1,333,066 / 1,323,818 img/s，改动后 1,321,275 / 1,310,607 / 1,323,132 img/s。均值从 1,322,681 到 1,318,338 img/s（−0.33%）。
