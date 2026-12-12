# 自动微分实施记录

> 历史资料。本文记录旧实现，目标设计见[自动微分目录](README.md)，新进度见[路线图](../todo.md)。

## M1 · 01 追踪与生命周期

起点为 29a38b4，Rust 1.100.1，Python 3.13，Linux x86_64。新增 autograd_higher 两个 Rust 测试与三个 Python 用例在原实现均复现 HigherOrderUnsupported。跟踪[设计](legacy-architecture.md)、[源码审计](trace-audit.md)和[对照](parity.md)。

同机 maturin develop --release -j 12 后，运行 RAYON_NUM_THREADS=1 .venv/bin/python bench/autograd/autograd_transforms.py --runs 7 --cpu 6。64×128 F32，种子 795，中位耗时如下。

| 版本 | 未追踪 µs | VJP 建图 µs | 一阶 µs | 二阶 µs | 混合 µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 29a38b4 | 46.864 | 46.424 | 111.818 | 189.113 | 201.122 |
| 多层追踪 | 48.016 | 47.335 | 110.870 | 188.732 | 200.650 |

.venv/bin/python bench/autograd/check_autograd.py --runs 3 的 4×4 基线按 add、mul、transpose、narrow 顺序。关闭 feature 和未追踪分配均为 5/5/3/3，追踪为 6/10/4/10。三组耗时分别为 67.231/67.595/36.635/38.929、68.667/69.886/38.614/41.497、118.000/188.830/79.607/114.940 ns。5 万乘法链反传峰值 21920 KiB，释放后 RSS 19756 KiB。

同机复测分配计数三组均未变。关闭 feature 为 68.603/67.846/36.693/38.908 ns，未追踪为 68.870/70.171/36.827/41.124 ns，追踪为 114.210/188.920/80.258/109.020 ns。深链反传峰值 21868 KiB，释放后 RSS 19640 KiB。64×128 未追踪波动 +2.5%，一阶、二阶均在 1% 以内。未改 Tensor 通用构造、视觉热内核、数据批处理和 worker 调度。

### 01.1–01.5 验收

- 原有两层限制由共享调用帧和逐层投影替代。更新已有 Rust 与 PyO3 共用的 grad、VJP、JVP、HVP 和阶数查询路径。失败样例与验证范围见[对照](parity.md)。变换签名保持不变。
- 高阶测试暴露并修复幂的三阶假零、prod_dims 越界、向量范数与归一化的缺失依赖。补齐网格、空间和谱变换对活跃种子的再求导，保留一阶与二阶终端内核。原三阶拒绝用例改用解析值、差分或精确错误类别复核，仍拒绝过期操作数和非法反向重入。
- Rust 运行 cargo check -j 12 -p rivet-core --lib 及 rivet-core 启用 autograd 的 --lib 和所有 tests/autograd/*/*.rs 单独目标，287 项通过，Clippy -D warnings 通过。覆盖跨线程记录、回调 panic、并行反向、重放、失效 pullback、缓存复用、万节点投影链与弱引用回收。
- maturin develop -j 12 和 maturin develop --release -j 12 成功。Release 运行 JAX_PLATFORMS=cpu 下的 tests/autograd/，1939 项通过，零跳过。仓库 .venv 缺少 JAX，测试进程在 sys.path 尾部追加 /home/lingyu/ws/pyWS/rivet-py/.venv/lib/python3.13/site-packages，未更改运行依赖。PyTorch 发出一条 torch.jit.script 弃用警告。两个独立对照脚本通过。
- 后续推进 02 原语契约、零切向、线性转置和算子能力核验。M1 尚未完成。GPU 可见一张 RTX 4070 Ti，Rivet GPU、分布式与编译组合均未验证。

## M1 · 02 原语和转置

01 的提交为 `e992ce9 feat(core): preserve nested autograd histories`。当前在同一个线性化计划上实现双向应用，增加 Rust 单张量、多参数、树入口及对应的 PyO3 绑定、Python 导出和类型。用具体验证脚本和专项测试对照，尚待抽象输入与零切空间能力，保留 02.3 未勾选。

- 同一组 Rust 目标 290 项通过，Clippy -D warnings 和关闭 feature 的库检查通过。Release Python 1942 项通过，零跳过，沿用上述 CPU JAX 环境。
- RAYON_NUM_THREADS=1 .venv/bin/python bench/autograd/autograd_linearize.py --runs 7 --cpu 6 使用 F64、种子 324、每轮 100 次。长度 16/512/4096 的中位耗时（µs）分别为构建 12.60/15.16/28.67，逐次 JVP 17.32/24.27/67.63，复用正向 4.29/7.86/37.72，复用转置 4.00/6.30/29.79。逐项验证伴随内积。

### 02.5 · 直接切向传播

线性转置阶段提交为 `5f43ca1 feat(core): transpose reusable linearizations`。替换内置原语的局部反向追踪及逐输出基收缩，提供每次扫图独立的 [JvpStats](forward.md)。保留 custom_vjp 的局部转置。单方向 JVP、VJP 与 HVP 只按图传递张量，无需稠密导数矩阵。

- 同一 Rust 范围 303 项通过，Clippy -D warnings 通过。Release Python 2168 项通过，零跳过，包含 179 个入口各八种三层正反组合和直接执行统计、131072 元素插值、三角求解两侧、重复索引、并列与非连续方向。
- 同机 Release，`RAYON_NUM_THREADS=1 taskset -c 6 .venv/bin/python bench/autograd/autograd_slice_jvp.py`，F64、5 轮每轮 10 次。长度 16/128/512 的切片平方和反套前从 12.77/97.83/978.92 µs 到 6.34/6.53/7.59 µs，复测为 6.37/6.22/7.69 µs。测试先对照解析结果。基线使用 5f43ca1。
- 相同 linearize 微基准的复用正向为 4.17/7.88/37.62 µs，复用转置为 3.98/6.37/29.82 µs。新增诊断只在显式请求时收集路径。后续处理 02.2 的无切空间和符号零。

### 02.2 · 符号切向量

02.5 提交为 `7763b51 perf(core): propagate JVPs without basis sweeps`。新增[符号线性化](symbolic.md)和结构化 JVP。符号零、离散槽与断开连接分别表示。验证了 2³⁴ 元素广播视图的零方向、重复输出、混合整数索引、跳过未激活的重算以及对方向继续求导。JAX x64 的 float0 对照通过。

同一 Rust 范围 309 项、Release Python 2175 项通过，零跳过。Clippy、Ruff、格式检查通过。相同 linearize 微基准长度 16/512/4096 的普通 JVP 为 17.42/23.83/66.88 µs，复用正向为 4.36/8.01/37.74 µs，复用转置为 3.93/6.34/29.76 µs。符号计划的部分根反传仍须重建局部槽调度。尚未验证跨设备种子。

### 03.2 · 向量和树输出的 Hessian

符号方向阶段为 `f332f02 feat(core): propagate symbolic tangent slots`。复用多输出 VJP 和切向计划，扩展 [Hessian](jacobian.md) 和树接口。保留标量目标的 grad 与 HVP，新增 jacobian 等价入口。先验证形状和完整字节预算，再分块生成基向量。全空输出不创建基向量。单输出 Rust hessian_many 保留原有预算预检，零预算空输出用 hessian_outputs。

Rust 314 项通过，Clippy -D warnings 和关闭 feature 检查通过。Release Python 2188 项通过，零跳过，JAX x64 对照覆盖 55 个叶子。对照 f332f02，运行 `RAYON_NUM_THREADS=1 .venv/bin/python bench/autograd/autograd_jacobian.py --cpu 6`，F64、块 16、7 轮各 50 次。映射尺寸 8→64、8→8、64→8 的标量损失 Hessian 中位数由 16.04/14.26/64.01 变为 15.94/14.32/63.80 µs，HVP 从 6.68/6.43/6.48 变为 6.51/6.61/6.48 µs。下一步为矩阵自由算子和高阶方向收缩。

### 03.1、03.4 · 变换组合与矩阵自由求导

向量和树 Hessian 提交为 `04eda57 feat(core): support tensor and tree Hessian outputs`。新增可复用 Jacobian 和 Hessian 算子、多方向收缩、缓存 pullback 的显式种子求导和组合矩阵。Rust 322 项、Release Python 2217 项通过，零跳过。Clippy、Ruff 与关闭 feature 检查通过。对照见[混合变换](parity.md)。

`RAYON_NUM_THREADS=1 .venv/bin/python bench/autograd/autograd_operators.py --cpu 6`，Release F64，7 轮中位数。长度为 16/4096/131072 时，复用 J 耗时 0.44/2.61/705.56 µs，复用 H 耗时 0.52/2.29/693.88 µs，逐次 HVP 为 3.45/9.36/1270.47 µs。最大尺寸对应 128 GiB 稠密矩阵，整个基准进程峰值 RSS 54044 KiB。exp 一、二、四、八、十阶方向收缩分别为 1.15/1.88/4.57/13.52/20.39 µs。下一步为可微参数更新。

### 03.5 · 函数式参数更新

03.1 与 03.4 提交为 `5de5cab feat(core): add matrix-free derivative operators`。新增 Rust 和 PyO3 的 sgd_step、速度和静态配置处理及[可执行示例](../../examples/differentiable_sgd.py)。Rust 330 项、Release Python 2224 项通过，零跳过，Clippy、Ruff、格式检查通过。示例验证损失为 0.004002444458256972。PINN、曲率正则与五步元学习的独立结果和性能见[应用对照](parity.md)。10.5 其余工作仍在进行，尤其是 scan、编译和隐式微分。

### 03.3 · 自定义树注册

可微 SGD 提交为 `2216334 feat(core): differentiate functional SGD updates`。补测应用规模 8，24 个训练点、16 个特征或隐藏单元。Poisson、曲率正则化、五步更新的 Release 中位耗时为 44.70/150.17/67.26 µs，JAX JIT 为 22.43/15.97/19.07 µs，目标值及梯度最大绝对差为 2.84e-14。

Rust 与 PyO3 自定义节点已接入树规格、变换和参数更新。解决回调持有自身规格、pullback 和线性化产生的跨语言引用环，六种快照回收均有测试。Rust 332 项、Debug Python 2242 项通过，零跳过，Clippy 和 Ruff 通过。03.3 尚需进一步统一参数选择、辅助输出和空树。

### 03.3 · 统一变换接口

自定义节点提交为 `d00e051 feat(core): register custom parameter trees`。多参数选择现在可以定位显式关键字和仅限关键字的值，保留重排与嵌套签名。补充[辅助输出](auxiliary.md)和空树路径。Rust 339 项、Release Python 2272 项通过，Clippy 和 Ruff 通过，零跳过。相同 64×128 变换基准的未追踪、建图、一阶、二阶和混合中位耗时依次为 46.13、45.75、108.55、186.14、198.64 µs。M1 仍需统一原语体系、能力矩阵和更广的规则审计。

### 02.1、04、06 · 可变换的数组程序

结构化变换提交为 `e74d6ff feat(core): align structured transform interfaces`。Rust 与 PyO3 新增 23 个带形状推断的原语、表达式、程序检查及解释执行、程序级 JVP/VJP/grad/vmap、部分求值、残差提取及死代码和公共子表达式消除。见[用法](legacy-ir.md)和[基准](parity.md)。已验证 1,000,000×2048 广播的抽象形状、零批次、多层映射、加权平方差的三阶混合收缩及常量特化。尚未统一全部即时入口、状态记录、编译和分片。

限定 Rust 目标 361 项通过，Clippy 与关闭 feature 检查通过。Release Python 自动微分 2311 项通过，补充纯追踪随机数保护及残差检查后 Debug 2313 项通过，均零跳过。下游 tests/tensor/ 通过 291 项，safetensors 使用参考环境补测。Release 同机常规变换依次为 45.95/46.17/108.98/187.02/198.31 µs。公开的 Program.vmap 路径已按 1/32/1024 验证，原有普通回调路径仍逐样本执行。
