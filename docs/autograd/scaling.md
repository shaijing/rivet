# 自动微分的规模与开销

2026-12-12 在 Intel Core Ultra 7 270K Plus 的逻辑 CPU 6 测量。使用 Rust 1.100.1、Python 3.13.15、JAX 和 jaxlib 0.11.2、mimalloc 和 BLAS。使用独立进程测量不同运行模式。[原始计数与耗时](results/regression_cpu.txt)按下列顺序记录。

```bash
source .venv/bin/activate
maturin develop --release -j 12
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 JAX_PLATFORMS=cpu
python bench/autograd/check_autograd.py --cpu 6 --runs 3
RIVET_BENCH_TRACK=1 taskset -c 6 cargo bench -j 6 -p rivet-core --bench autograd_graph --features bench-internals,autograd
python bench/autograd/autograd_transforms.py --cpu 6 --runs 7
for b in linearize jacobian vmap; do
    python bench/autograd/autograd_$b.py --cpu 6 --runs 7
done
for policy in save fixed cost; do
    python bench/autograd/autograd_checkpoint.py --cpu 6 --runs 5 --policy "$policy"
done
python bench/autograd/check_ad_scaling.py --cpu 6 --runs 15
```

## 记录成本

4×4 F32 输入预先分配。表中列出三次 Criterion 估计的中位数，单位为 ns。括号内为单独预热调用的分配次数。基准启用 bench-internals 后，Rust 全局分配与独立的 mimalloc 张量分配分别计数。只在测量窗口内累加，普通构建不含计数逻辑。加法、乘法各有一次张量分配，两种视图为零次。关闭 autograd 与开启后不追踪的每项分配数完全相同。

| 操作 | 关闭 autograd | 开启但不追踪 | 追踪 |
| --- | ---: | ---: | ---: |
| add | 77.630 (5) | 81.948 (5) | 120.460 (6) |
| mul | 77.947 (5) | 79.359 (5) | 193.340 (10) |
| transpose | 36.667 (3) | 38.323 (3) | 78.899 (4) |
| narrow | 43.291 (3) | 41.156 (3) | 107.850 (10) |

追踪 50,000 次连续乘法时，进程 RSS 从 16,836 KiB 增至 29,416 KiB，反向峰值为 34,300 KiB。逐元素梯度均为 1，释放后弱引用失效。另测持有 10,000 个结果并释放，所有操作的计数窗口净存活字节均回到零。RSS 包括分配器保留页，不能直接代表存活对象大小。

与[同机起点](acceptance.md)比较，64×128 F32 未追踪、建图、一阶、二阶和混合导数分别由 46.569、46.208、109.316、186.728、198.800 µs 变为 47.853、48.707、112.450、188.989、197.543 µs。历史起点使用不同分配器，无法仅据此归因。32 层 checkpoint 的固定策略将快照从 11,534,336 B 减至 2,097,152 B，反向从 13.929 ms 增至 20.833 ms。

## 阶数、批长与方向数

[独立进程记录](results/scaling_cpu.jsonl)以种子 2702 生成 F64 输入，宽度为 32。模型为所有元素四次幂之和。前 k−1 层沿相同方向求 JVP，最外层线性化并批量应用方向。以解析导数交叉核对，最大绝对误差 1.73e−11。每个后端先测首次调用，另预热两次，再取 15 次中位数。Rivet 的 CPU 调用同步完成，JAX 每次阻塞至结果就绪。

Rivet 每次重新构建已验证的线性映射，以 16 个方向为一块，拒绝退回逐方向计算。JAX 用 jit 编译整段 linearize 和 vmap，首次调用计入编译。两者比较相同任务的执行成本，包含不同的编译与复用策略。进程峰值取 Linux ru_maxrss，含框架初始化。残差为 Rivet 线性映射的逻辑字节，JAX 没有在此处提供同口径计数。

| 批长 | 阶数 | 方向数 | Rivet 稳态 µs | JAX 稳态 µs | Rivet 残差 B |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 8 | 15.279 | 8.561 | 768 |
| 1 | 2 | 8 | 31.202 | 8.891 | 1280 |
| 1 | 3 | 8 | 50.128 | 9.54 | 1536 |
| 1 | 4 | 8 | 65.151 | 8.602 | 1280 |
| 32 | 1 | 8 | 29.965 | 17.268 | 24576 |
| 32 | 2 | 8 | 60.345 | 23.438 | 40960 |
| 32 | 3 | 8 | 102.286 | 25.849 | 49152 |
| 32 | 4 | 8 | 122.114 | 19.052 | 40960 |
| 1024 | 1 | 8 | 1094.046 | 343.143 | 786432 |
| 1024 | 2 | 8 | 2303.659 | 1564.406 | 1310720 |
| 1024 | 3 | 8 | 3976.755 | 1788.586 | 1572864 |
| 1024 | 4 | 8 | 4147.241 | 528.435 | 1310720 |
| 32 | 2 | 1 | 34.13 | 9.383 | 40960 |
| 32 | 2 | 32 | 147.592 | 59.228 | 40960 |

批长 1,024、四阶、八个方向时，Rivet 稳态耗时约为 JAX 的 7.85 倍，进程峰值为 92,488 KiB。批长 32 的二阶测量从一个方向增至 32 个方向时，残差维持在 40,960 B，块数由一增至二。

## 视觉流水线复测

```bash
for i in 1 2 3 4 5; do
    .venv/bin/python bench/compare_cifar10_torchvision_rivet_decoded.py --offline --batch 128 --workers 4 --epochs 3
done
.venv/bin/python bench/compare_cifar10_torchvision_rivet_decoded.py --offline --batch 128 --worker-sweep --epochs 3
```

使用完整数据，稳态取第 2、3 轮。四 worker 吞吐依次为 1,417,178、1,418,438、1,407,777、1,398,255、1,397,887 img/s，均值 1,407,907 img/s。TorchVision 均值 48,272 img/s。Rivet 较同机 `970fc81` [参考均值](../../bench/pipeline_baseline.md#decoded-cifar-10-worker-sweep)高 1.98%，仍处在参考波动范围内。独立的 worker 扫描如下，单位为 img/s。

| workers | Normalize → CHW | ToTensor → Normalize |
| ---: | ---: | ---: |
| 0 | 678408 | 243344 |
| 1 | 675731 | 274242 |
| 2 | 1051171 | 912258 |
| 4 | 1438284 | 1396878 |
| 8 | 1418262 | 1427278 |
| 16 | 1414411 | 1389688 |
