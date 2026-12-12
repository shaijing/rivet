# rivet-core 自动微分路线图：达到 JAX 的微分框架级别

基线为 `d4606f9`。本清单承接[现有算子清单](autograd/inventory.md)和[验证记录](autograd/validation.md)。任务编号独立于上一轮 A–I。以下复选框表示待交付或待重新验收的工作。

## 完成定义

最终用户应能把一个函数求导后，继续对结果求导、批量化、编译或重计算。新增一个原语后，框架应能通过通用变换组合出高阶导数，无需逐阶添加特例。用同一批函数在 Rivet Rust、Rivet Python 和固定版本的 JAX 上验证这一目标。

| 里程碑 | 交付条件 |
| --- | --- |
| M1 高阶内核 | 01–03。去除固定两层上限，打通混合模式、可微规则和结构化输入输出。仅完成 M1 不能宣称达到 JAX 级别。 |
| M2 变换体系 | 04–06。算子级批量化、用户自定义规则、可追踪程序表示、控制流、重计算与编译组合通过验收。 |
| M3 框架验收 | 07–09。补齐数学、精度与设备能力，通过第 10 节的独立对照和实际应用。公布范围、例外和性能数据后才能评估是否达标。 |
| 扩展 | 11。PyTorch 兼容和研究型能力独立跟踪，不能抵扣 M1–M3 缺口。 |

优先级表示实施顺序。P0 先解决正确性和架构，P1 完成通用组合，P2 完成后端、规模化和发布验收。第 10 节从第一天同步执行。各阶段以可执行结果为准，不能只凭 API 同名或示例运行成功勾选。

**最终判定**以固定版本 JAX 的公开自动微分能力为基准。至少纳入 grad、value_and_grad、jvp、vjp、linearize、linear_transpose、jacfwd、jacrev、jacobian、hessian、stop_gradient、custom_jvp、custom_vjp、checkpoint 及与 PyTree、vmap、jit、控制流、分片的组合。允许 API 拼写不同，要求给出等价调用与可执行证据。对 JAX 支持的必验项，Rust 和 Python 均须通过，缺失、部分支持、跳过和未验证均计入未完成。对 JAX 自身拒绝的组合，记录原因并测试 Rivet 的明确报错或额外支持。不得通过缩减对照范围消除失败项。

## 初始状态（29a38b4）

- 已有 CPU F32/F64 正反向、两层变换、JVP/VJP、linearize、Jacobian、标量 Hessian/HVP、树结构、分块批量 VJP、自定义导数、checkpoint、图检查、梯度检查、混合精度、缩放与并行反传。见 [Rust 导出](../crates/rivet-core/src/autograd/mod.rs)和 [PyO3 入口](../crates/rivet-python/src/autograd.rs)。
- 基线实测 `f(x)=x**4`、F64、`x=2`，一阶 32、二阶 48，`grad³(f)` 和 `grad(hessian(f))` 报 `HigherOrderUnsupported`。对 HVP 继续求导也受限。向量输出传给 `hessian` 报 `SeedMismatch`。
- [追踪层](../crates/rivet-core/src/autograd/mode.rs)拒绝第三层，[图投影](../crates/rivet-core/src/autograd/graph.rs)清空更外层历史，[能力查询](../crates/rivet-core/src/device.rs)只接受 1、2 阶。三处需要联动修改。
- [前向模式](autograd/forward.md)部分路径逐输出基方向收缩，[vmap](autograd/vmap.md)逐样本调用函数。[已有图查询](autograd/gradients.md)返回去图结果。保留这些现状的基准用作对照。

## 01 · P0 追踪层与图生命周期

- [x] 01.1 先固定失败样例。盘点所有层数检查、投影、detach、保存值、种子和临时缓冲区，区分数学限制与防止非法重入、跨层逃逸的安全检查。
- [x] 01.2 用可追溯任意祖先的变换上下文替换固定父层表示。区分调用身份、嵌套顺序和变换类型，支持同类变换多次嵌套及跨线程传递。普通 Tensor 保留轻量路径。
- [x] 01.3 实现多层依赖传播，保留闭包捕获、重复参数、共享子图、视图、常量、种子和方向的真实依赖。按需共享投影，避免复制完整历史。
- [x] 01.4 区分合法的嵌套求导与非法反向重入。覆盖并行任务、异常、panic、回调失败、提前返回、逃逸 tracer 和过期 pullback。失败后可重试且不污染持久梯度槽。
- [x] 01.5 复核缓存计划、梯度累加、workspace、原地写入、checkpoint 和 hook。仅在无需继续求导时使用破坏历史的优化。用弱引用、分配计数和深链测试验证释放。

验收用 `x**4` 在 2 处依次得到 32、48、48、24、0、0。再用 exp、sin 验证 3–8 阶及至少一个超过 8 阶的非零结果。多项式的零高阶导数必须可以继续求导。

## 02 · P0 原语、线性化与转置

依赖 01。以 [rules](../crates/rivet-core/src/autograd/rules/mod.rs)、[forward](../crates/rivet-core/src/autograd/transform/forward.rs) 和 [算子清单](../crates/rivet-core/tests/fixtures/autograd_inventory.txt) 为入口。

- [ ] 02.1 统一原语契约，登记前向实现、抽象形状与 dtype、JVP、线性转置或 VJP、批量规则、残差、设备和限制。复合算子可由原语分解。缺失规则给出算子名、变换栈与原因。
- [x] 02.2 实现零切向量、无切空间输入和未使用输入的独立语义。明确整数、布尔、索引、静态参数、stop_gradient 与 JAX float0 的映射，避免分配巨大零张量。
- [ ] 02.3 支持对线性化程序做转置，公开等价于 linear_transpose 的能力。验证 pullback 与 pushforward 在同一点复用、多输出共享残差、外层参数变化和多方向并发。
- [ ] 02.4 按算子族审计可微反向公式。先算术、广播、归约、视图和矩阵乘，再归一化、极值、索引、散射、卷积、池化、插值、网格、FFT/STFT。保留普通训练的专用内核和稳定舍入。
- [x] 02.5 给主要算子补直接 JVP，优先大输出算子。记录局部转置和逐基回退次数。单方向 JVP、VJP、HVP 不物化稠密 Jacobian 或 Hessian。
- [ ] 02.6 按算子、dtype、设备、方向、阶数和变换组合生成能力矩阵。区分通用可组合规则、有限阶规则、依赖参数的限制和明确拒绝。Rust/Python 查询与实际执行双向核验。

验收新增一个带广播和归约的原语或分解，使用通用机制通过三阶混合导数与批量测试。不能通过仅放宽 order 检查交付。

## 03 · P0 函数变换、PyTree 与高阶接口

- [x] 03.1 全面组合 grad、value_and_grad、jvp、vjp、linearize、jacfwd、jacrev、hessian、hvp。覆盖前套前、反套反、前套反、反套前和三层以上混合路径。
- [x] 03.2 扩展 [Jacobian/Hessian](../crates/rivet-core/src/autograd/jacobian.rs) 到向量及树输出。Hessian 块轴顺序为输出轴、第一输入轴、第二输入轴。保留标量 grad/HVP 契约、chunk_size 和内存上限。
- [x] 03.3 统一多参数 argnums、has_aux、关键字参数、静态元数据、空树、重复叶子、嵌套容器和自定义 PyTree 注册。检查展平顺序、树还原、辅助输出及错误路径。
- [x] 03.4 提供矩阵自由的 Jacobian、Hessian 线性算子及高阶方向收缩。验证对 HVP、线性化和 pullback 本身再求导，包括对方向和种子的求导。
- [x] 03.5 实现可微参数更新和无副作用的多步优化示例。内层更新保持历史，外层对初值、学习率和其他超参数求导。

验收用非方形向量函数、双参数混合偏导、嵌套参数树和空轴对照 JAX 的每个叶子、轴顺序、dtype 与数值。标量目标另验证 HVP 等于显式 Hessian 乘方向。

## 04 · P1 算子级 vmap 和批量微分

依赖 02 的原语契约，可与 03 并行。

- [ ] 04.1 引入逻辑批轴与物理轴映射。支持嵌套批轴、非零轴、负轴、未映射参数、树形 in_axes/out_axes、空批次和批长不一致诊断。
- [ ] 04.2 为逐元素、广播、归约、视图、矩阵、卷积、索引、散射、随机数和控制流实现 batching rule。保留现有随机策略，增加显式可拆分随机状态并验证重放。
- [ ] 04.3 让 batched JVP/VJP、Jacobian 和 Hessian 复用批量规则及分块计划。可查询回退原因，热点路径消除逐样本 Python 调用和逐种子图遍历。
- [ ] 04.4 验证嵌套 vmap、vmap(grad)、grad(sum(vmap))、vmap(hessian) 与批量自定义规则。逐样本梯度求和仅在相同目标与归约下比较。

验收以显式循环和 JAX 为双基准。记录批长 1、32、1024 时用户回调次数、算子调用次数、耗时和峰值内存。支持批量规则的纯函数回调次数应独立于批长。

## 05 · P1 自定义微分与可扩展性

- [ ] 05.1 扩展已有 custom_jvp、custom_vjp，支持树形残差、不可微参数、符号零、外层捕获和多阶嵌套。明确仅有 VJP 时前向模式的支持条件和与 JAX 的语义差异。
- [ ] 05.2 提供自定义批量规则和原语扩展示例。检查方向或种子线性、转置一致性、错误形状、非法 detach 和缺失规则。
- [ ] 05.3 验证用户规则与 vmap、checkpoint、编译和并行执行的组合。测试回调生命周期、异常恢复、跨语言引用环和释放。
- [ ] 05.4 支持隐式微分，提供等价于 custom_linear_solve 和 custom_root 的接口。用可解析线性系统及非线性定点验证正向、转置求解、参数梯度与不收敛诊断。

## 06 · P1 可追踪程序、控制流和编译组合

与 01–02 共同设计。先交付可解释执行的中间表示，再接编译后端。评估独立 crate 的边界，公开功能仍通过 Rust 和 PyO3 同步提供。

- [ ] 06.1 实现抽象求值、形状与类型推断、常量和闭包处理、部分求值、残差提取、程序检查与解释执行。提供 eval_shape、make_ir 等价接口。
- [ ] 06.2 对程序实现 JVP、线性转置、批量化和重计算变换。记录副作用和随机状态，对依赖动态值的 Python 分支、动态形状或逃逸值明确报错。
- [ ] 06.3 支持 cond、switch、scan、静态与动态 fori_loop、while_loop。逐项标记正反向支持，动态循环的反向边界按 JAX 同条件验证。可支持额外的有界重放策略。
- [ ] 06.4 扩展 checkpoint/remat，验证嵌套重算、循环残差、随机重放、自定义规则及高阶梯度。量化保存字节和重算成本。
- [ ] 06.5 实现 jit、静态参数、缓存特化、形状多态适用范围、AOT 导出。验证 jit(grad)、grad(jit)、jit(vmap(grad)) 和通过 scan 的高阶反传。
- [ ] 06.6 实现常量折叠、公共子表达式消除、死代码消除、算子融合和内存规划。优化前后对照值与梯度，区分首次编译、缓存命中和稳态执行。

## 07 · P1 数学算子与数值契约

- [ ] 07.1 从现有 inventory 自动生成差距表。补 atan2、hypot、nan_to_num、nan 系归约、meshgrid、cartesian_grid、浮点转换和相关标量/反向运算符。复核 matrix_copy 和对称秩更新。
- [ ] 07.2 为 fmod、remainder、floor_divide、ceil、floor、round、sign、trunc、并列极值、重复索引和边界点制定分段导数或拒绝约定。离散、量化、统计计数和独占写操作单独分类。
- [ ] 07.3 在已有三角求解基础上补 solve、inverse、det、slogdet、Cholesky 及求解。验证矩阵与向量右端、转置、批量和广播。
- [ ] 07.4 扩展 QR、LU、lstsq、SVD、svdvals、pinv、eigh、eigvalsh、eig、matrix_exp、matrix_power 和稀疏求解。单列奇异、病态、重根、符号或相位不唯一的限制。
- [ ] 07.5 复核已有 erf 的高阶路径，补 erfc、erfinv、gamma、lgamma、digamma、polygamma、beta、不完全 beta、Bessel、zeta、log_ndtr。按可微依赖链验收。
- [ ] 07.6 针对极值、溢出、下溢、NaN/Inf、零、空轴、非连续布局和混合精度建立回归集。区分数学未定义、参考实现差异与 Rivet 缺陷。

## 08 · P1 精度与复数

- [ ] 08.1 增加 complex64/complex128 存储、类型提升、real/imag/conj、Hermitian 转置、复数矩阵运算及 FFT。定义实损失、复输出和全纯函数的求导接口。
- [ ] 08.2 明确复数切向、余切向和共轭约定。以实部虚部分解验证 JVP/VJP、高阶导数及伴随恒等式。对照 JAX 与 PyTorch 时显式转换不同约定。
- [ ] 08.3 在已有 autocast、master parameter 和 LossScaler 基础上扩展 F16/BF16 可微输入。定义计算、累加、返回梯度和高阶导数 dtype，验证舍入、非有限跳步和 F64 保真。

## 09 · P2 设备与规模化

- [ ] 09.1 分离设备无关求导规则与专用数值内核。增加 GPU 存储、分配器、异步流、事件、同步和跨设备拷贝求导，接入矩阵、卷积与 FFT 后端。
- [ ] 09.2 验收 GPU 正反向、批量化、重计算、编译和高阶求导。检查隐式 CPU 回退、主机传输、异步生命周期和峰值显存。
- [ ] 09.3 支持设备网格、分片、跨设备映射和集合通信的求导与转置。验证多设备梯度归约、分片结果还原及与单设备数学等价性。缺少实机时保留未验证状态。

## 10 · 全程验收与发布

- [ ] 10.1 固定 JAX、jaxlib、PyTorch、Rust、Python、硬件与编译配置。建立共享输入和可复现随机种子。对照 JAX 的公开变换及原语清单，逐条登记等价、部分支持、缺失、超出与参考本身不支持。冻结对照范围并记录版本变化。
- [ ] 10.2 将能力矩阵接入 CI。每个原语覆盖正向值、JVP、VJP、批量、二阶、代表性更高阶及拒绝路径。每种变换做两两嵌套，关键路径覆盖三层及以上。禁止静默跳过、静默断图或以回退掩盖未实现的规则。
- [ ] 10.3 组合解析解、F64 双步长方向差分、JVP/VJP 内积、混合偏导对称、HVP 对照及 JAX x64。按 dtype、阶数、条件数设置误差预算，报告最坏误差和失败输入。高阶以解析解和独立参考为主。
- [ ] 10.4 每项公开功能同一改动交付 Rust 实现与 API、PyO3 委托、Python 导出和类型声明，两端共享用例及文档。Python 不另写求导引擎。验证关闭 autograd 时原有功能和开销。
- [ ] 10.5 建立以下端到端验收集。每例比较原始结果、目标梯度和执行成本，保存可运行脚本。

| 用例 | 必验结果 |
| --- | --- |
| PINN | 二阶空间导数构成损失，再对参数求导，验证三阶混合偏导 |
| 曲率正则化 | 对 HVP 和 Hessian 范数求参数梯度，验证方向依赖及内存 |
| 元学习 | 多次可微更新后对初值和学习率求导，比较展开与 scan |
| 批量模型 | 参数树逐样本梯度、嵌套批轴和编译后结果一致 |
| 线性系统与定点 | 隐式梯度与解析解或收敛展开对照 |
| 长序列 | scan 与 checkpoint 组合，验证随机重放、梯度和内存 |
| 扩展原语 | 用户定义规则经高阶、批量和编译后可复用 |

- [ ] 10.6 同机 Release 对照基线与 JAX。固定线程、dtype、形状、批长和方向数，预热并同步设备。记录冷启动、中位耗时、分配、峰值内存、残差、回退及随阶数和批长的增长。复测无追踪、一阶训练、深链和小图开销。
- [ ] 10.7 发布逐项证据，包含提交、测试命令、结果、跳过原因、性能差距和限制。尚有未解决的核心变换缺口、未验证的目标平台或重大数值错误时，只标注已通过的里程碑。分别报告微分能力、算子覆盖和执行性能。

从仓库根目录按阶段选用以下命令，新增测试也要加入对应目标。

```bash
cargo check -j 12 -p rivet-core --lib
cargo test -j 12 -p rivet-core --features autograd --test autograd_higher --test autograd_forward --test autograd_jacobian --test autograd_vmap
maturin develop -j 12
.venv/bin/python -m pytest tests/test_autograd_*.py
maturin develop --release -j 12
.venv/bin/python bench/check_autograd.py --runs 3
```

性能专项复用 [linearize](../bench/autograd_linearize.py)、[Jacobian](../bench/autograd_jacobian.py)、[vmap](../bench/autograd_vmap.py) 和 [checkpoint](../bench/autograd_checkpoint.py)。涉及 Tensor 构造或视觉变换时按仓库要求跑 Release decoded CIFAR 对照，涉及 worker 调度、批处理或转换位置时加跑 worker sweep。

## 11 · 独立扩展

- [ ] 11.1 PyTorch 风格已有图求导。为 gradients 增加 create_graph，区分梯度图构建与原图保留。评估 retain_graph 与现有所有权的关系，保持默认叶子槽去图，检查引用环。
- [ ] 11.2 Taylor-mode。参考 JAX experimental.jet，定义阶乘归一化和截断阶数，用高阶方向导数对照嵌套 JVP 与解析 Taylor 系数。
- [ ] 11.3 矩阵自由的 Gauss–Newton、Fisher 向量积及稀疏 Jacobian/Hessian。以小规模稠密结果和大规模内存曲线验收。
- [ ] 11.4 可微 ODE、隐式优化层与科学计算示例。比较离散展开、伴随法以及误差容限对导数的影响。

## 上游源码入口

以下路径均相对于各自仓库根目录。进行对照时记录使用的提交版本。

- JAX 的变换入口在 `jax/_src/api.py`。追踪、微分与批量化见 `jax/_src/core.py` 和 `jax/_src/interpreters/{ad,batching,partial_eval}.py`。扩展规则和重计算见 `jax/_src/custom_derivatives.py`、`jax/_src/ad_checkpoint.py`、`jax/_src/lax/control_flow/` 和 `jax/experimental/jet.py`。
- PyTorch 的反向引擎见 `torch/csrc/autograd/engine.cpp`。导数定义和变换见 `tools/autograd/derivatives.yaml`、`torch/csrc/autograd/FunctionsManual.cpp` 和 `torch/_functorch/eager_transforms.py`。
