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
