# 自动微分对照记录

> 历史资料。本文记录旧实现，目标设计见[自动微分目录](README.md)，新进度见[路线图](../todo.md)。

## 01 · CPU 标量高阶求导

在 Intel Core Ultra 7 270K Plus、Linux x86_64、Python 3.13.15 上，用 [共享脚本](../../bench/validation/autograd_reference_orders.py) 分进程执行。JAX 和 jaxlib 均为 0.11.2，显式开启 x64。PyTorch 2.14.0+cu130 使用 `torch.func` 和 CPU 张量。参考环境可与 Rivet 环境分开安装，运行 Rivet 用例无需导入其他框架。

```bash
# REF_PYTHON 指向安装上述参考版本的解释器
"$REF_PYTHON" bench/validation/autograd_reference_orders.py jax
"$REF_PYTHON" bench/validation/autograd_reference_orders.py torch
.venv/bin/python bench/validation/autograd_reference_orders.py rivet
```

使用固定输入，检查标量形状和 F64 类型。解析对照取 `rtol=1e-13`、`atol=1e-14`。F 表示方向为 1 的 JVP，R 表示 grad，按内层到外层排列。脚本对运行错误、形状或类型不符、数值超差均返回非零退出码。

| 用例 | JAX 与 PyTorch 的实测结果 | Rivet 基线 `29a38b4` |
| --- | --- | --- |
| `x**4`，x=2，一至六阶 | 32、48、48、24、0、0 | 32、48，三至六阶拒绝 |
| exp，x=0.5，一至九阶 | 均为 1.6487212707001282 | 前两阶一致，三至九阶拒绝 |
| sin，x=0.5，一至九阶 | cos、−sin、−cos、sin 循环，九阶为 0.8775825618903728 | 前两阶一致，三至九阶拒绝 |
| `exp(a*b)`，a=0.5、b=0.25，aab、aba、baa | 均为 `(2*b+a*b**2)*exp(a*b)`，即 0.6019851156917515 | 三种均拒绝 |
| sin，x=0.5，FFF、FFR、FRF、FRR、RFF、RFR、RRF、RRR | 均为 −0.8775825618903728 | 八种均拒绝 |

两套参考实现分别通过 35/35，最大绝对误差均为 0。基线通过 6/35，最大绝对误差为 0 的统计只含这六个数值，其余 29 项均为 `HigherOrderUnsupported`。此表仅覆盖上述标量样例，尚需独立核验 Rust 执行结果、其他原语、树、批处理、编译及设备组合。

## 追踪和生命周期的源码依据

以下为本地源码提交，与上面的运行时包版本分开记录。

- JAX `907b63dcc5` 的 `jax/_src/interpreters/ad.py` 中，`JVPTrace` 按 tag 身份拆出当前层，未命中时保留原值并给出符号零切向。规则在父追踪中执行，因此外层依赖仍然有效。`LinearizeTrace` 区分父追踪与记录切向程序的追踪，`linearize_subtrace_2` 复用来自输入或输出的残差。`jax/_src/core.py` 的 `Trace.invalidate` 与 `ensure_no_leaks` 把有效期和泄漏诊断分开。Rivet 需要按调用身份判断归属，退出时仅剥离当前变换，保留祖先历史。
- PyTorch `baee9fdf` 的 `torch/csrc/autograd/engine.cpp` 在 `GraphTask` 内维护依赖计数和待执行输入，按 `keep_graph_` 决定是否释放保存值。工作线程阻塞等待同队列的嵌套反传会造成死锁。Rivet 应分别检查函数变换嵌套、执行器重入和原图保留，工作线程要能恢复调用上下文。
- Candle `27c7147` 的 `candle-core/src/backprop.rs` 按 TensorId 存储梯度，处理节点时移走临时梯度。默认 detach 会切断更高阶依赖。Rivet 可复用临时槽的所有权，在外层仍需跟踪时须保留梯度的历史。
- Burn `b774326` 的 `crates/burn-autodiff/src/tensor.rs` 通过 `NodeGuard` 保护子节点注册过程。`grads.rs` 的 `consume_if_registered` 对临时梯度执行移除，持久梯度则保留。Rivet 应区分注册期间引用、可复用残差、单次执行的临时量和持久槽，分别检查释放时机。

## M1 追踪层改造后

Release 下 Rivet Python 通过同一脚本 35/35，最大绝对误差为 0。Rust 的 autograd_higher 覆盖 x=2 的四次幂一至六阶、exp 与 sin 一至十阶、x=0.5 的八种三层组合、跳层捕获以及 HVP 方向依赖。Python 另测 x=2 的四次幂至十阶。两个测试入口均复用 Rust 的求导实现。

[一元函数对照](../../bench/validation/autograd_reference_unary.py) 使用 mpmath 1.3.0、60 位精度，按 `|误差|/(1+|参考|)` 统计。F64、F32 各 180 个一至五阶导数和 288 个三层正反向组合，另有 252 个 F64 幂和除法混合偏导至六阶。F64 三组最坏误差依次为 1.65e-13、1.17e-14、9.76e-16。F32 两组为 6.63e-4、5.45e-6。最差样例是 x≈0.4 时 sin(x)/x 的五阶导数，F32 运算发生相消，结果 −0.05526543，参考 −0.05596541。该脚本同时报告按项幅度调整的误差。高阶中间值超过 F64 可表示范围时仍需专项验证。

注册表测试检查 CPU 浮点规则对正阶开放，逐项执行一至三阶及活跃种子。三阶用例覆盖一个选定输入和方向。更高阶覆盖代表性规则，网格采样对照六阶多项式，卷积与 STFT 对照四阶交叉项。未穷举每个算子的所有布局、极值、方向、混合精度与组合。

## 02.3 · 线性转置

同一对照脚本增加 F64 的 2×3 矩阵与种子 [1, −2]。JAX linear_transpose、PyTorch func.vjp 和 Rivet linear_transpose 均返回 [−6, −7, −8]。Rivet 的独立入口使用具体张量构建线性化，JAX 还允许只给出抽象形状和类型。Rivet 尚缺该抽象追踪路径、float0 和整数到整数的转置。Rust 和 Python 专项测试另验证非线性函数在线性化点的正向与转置复用、八个并发方向、重复根、常量、嵌套树、种子求导和外层系数变化。

## 02.5 · JVP

[test_autograd_forward.py](../../tests/autograd/validation/test_autograd_forward.py) 对 OPS 与 CASES 的 179 个名称检查直接传播、伴随内积和两步长方向差分。又将输入乘以标量 t，对输出平方和在 t=1 处检查三层 F/R 的八种排列是否与 RRR 一致。这是模式间的一致性检查，独立高阶精度参见上述解析和 mpmath 对照。自定义 VJP 单独验证转置计数。未纳入的 Python 配置和设备仍需单独验收。

## 02.2 · 离散输入与符号零

[对照脚本](../../bench/validation/autograd_reference_symbolic.py)在 JAX 0.11.2 x64 与 Rivet 上执行相同的索引、布尔选择与停梯度函数。JVP 为 [0.5, 0, 0.5]，VJP 为 [0, 0, −0.25]，F64 值逐项相同。索引和布尔输出在 JAX 使用 float0，Rivet 使用 NoTangent 并将形状保留在所属槽。断开连接的浮点参数在 JAX 返回全零数组，Rivet 的符号接口返回 Unused。普通函数梯度仍返回同形零张量。

## 03.2 · 树输出 Hessian

[共享测试](../../bench/validation/autograd_reference_hessian.py) 使用 JAX 与 jaxlib 0.11.2 CPU x64、随机种子 1470。对非连续输入、嵌套列表与字典、逆序参数、空轴和混合块正则项的梯度逐叶比较结构、轴序、dtype 和数值。chunk_size 取 1、4、32。共 55 个叶子，最大绝对误差 2.22e-16，位于混合块惩罚项的 bias 梯度。另用解析结果检查 F32 和 F64 混合参数的总预算与重复输出。

## 03.1 与 03.4 · 混合变换

Rust 和 Python 分别执行 grad、value_and_grad、jvp、vjp、linearize、jacfwd、jacrev、hessian、hvp 的 81 个有序二元组合和 729 个有序三元组合。输入 1.25，基函数 x⁷。用单项式系数和指数推导期望值，方向和种子本身依赖 x，逐例检查回调只执行一次。另测广播、矩形矩阵、非连续方向与混合种子。

[独立对照](../../bench/validation/autograd_reference_compositions.py) 选取 16 个 F64 数值结果，JAX 0.11.2 与 PyTorch 2.14.0+cu130 在 CPU 上的最大绝对误差均为 0。PyTorch 在 jacfwd 内调用 linearize 的探测报嵌套前向 AD 不受支持，混合块对照显式使用单方向 torch.func.jvp，标量案例仍测试 linearize。JAX 混合块直接使用 linearize。

## 应用级对照

[共享脚本](../../bench/autograd/autograd_applications.py)使用固定 F64 输入，比较每个损失以及所有参数和方向的梯度。运行命令为 `OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python bench/autograd/autograd_applications.py --cpu 6 --runs 7 --calls 5`，使用含 JAX 和 PyTorch 的测试环境。计时列为首次调用 / 稳态中位耗时，单位 µs。首次调用包含框架初始化及适用的编译。每次 JAX 计算后同步。

| 用例 | 损失 | 相对 Rivet 最大绝对差 | Rivet Release | torch.func | JAX eager | jax.jit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 正弦网络的 Poisson 残差与边界损失 | 66.4505377980 | 1.42e-14 | 976.34 / 31.39 | 569350.57 / 416.69 | 532297.07 / 8604.21 | 61439.74 / 9.36 |
| 四次回归的 Hessian 与 HVP 正则化 | 44.3763715191 | 5.68e-14 | 386.71 / 56.35 | 29420.47 / 2942.95 | 761217.31 / 25961.19 | 141830.72 / 7.15 |
| 五步带动量 SGD 的验证损失 | 1.4811060144 | 2.22e-16 | 85.31 / 59.73 | 1000.27 / 840.46 | 163818.08 / 17956.31 | 199012.22 / 11.15 |

Rivet 在这些小型 CPU 用例的稳态仍慢于编译后的 JAX。元学习案例得到初值梯度 [−0.12692297, 0.05581727]、学习率梯度 7.26289869、动量梯度 0.80261064、衰减梯度 −0.32775451。当前按步展开，尚未对照 scan。Rust 与 Python 另有解析回归用例。

## 自定义 PyTree 节点

Python 拆分与还原遵循 JAX 的子项、元数据参数顺序。Rivet 拒绝含 Tensor 的元数据并允许注销。验证了有序字典、重复位置、静态项、变长节点、梯度、辅助值、线性化、转置和嵌套 Hessian。Python 的节点类必须能容纳变换后的子项类型。Rust 的强类型结构若只能保存 Tensor，可通过 Tree::Custom 读取包含子树的高阶块。

## 03.3 · 参数选择与空树

JAX 0.11.2 CPU 实测 grad 接受空字典参数，空输出的 vjp 返回零余切。对空字典参数，jacfwd 和 hessian 报至少需要一个数组或 dtype，jacrev 报结构叶数不足。Rivet 在这些路径返回对应空结构。JAX 按位置选择仅通过关键字提供的参数时报 TypeError，Rivet 支持按声明位置选择这些参数。Rivet 保持非负、互异、非空的 argnums 约束。

## 数组程序的算子级批量化

[基准](../../bench/autograd/autograd_ir_vmap.py) 每组独立进程，CPU 6，Rayon 与 OpenBLAS 各一线程，128 维 F64，种子 519，7 轮中位数。目标为每行与共享权重逐元素相乘后的平方和，同时计算两侧梯度。Rivet 程序在每组构图调用用户函数一次，之后每次执行 6 条数组指令，用户回调零次。显式循环每次回调次数等于批长。JAX 使用 jit(vmap(grad)) 并等待完成。RSS 是含导入和输入的进程高水位。

| 批长 | 程序 µs | 显式循环 µs | JAX µs | 程序峰值 KiB | 循环峰值 KiB | JAX 峰值 KiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.241 | 5.228 | 4.604 | 49664 | 49684 | 551200 |
| 32 | 4.665 | 123.643 | 10.807 | 49664 | 49620 | 554032 |
| 1024 | 670.871 | 4066.532 | 57.041 | 55576 | 56980 | 561900 |

批长 1024 时程序解释器显著慢于 JAX 编译执行。程序规则覆盖上述[静态原语](legacy-ir.md)，未覆盖全部即时张量入口。普通回调 vmap 仍需独立验收。
