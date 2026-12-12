# Rivet 可微分计算与自动微分路线图

[设计目录](autograd/README.md) · [数学模型](autograd/design.md) · [架构](autograd/architecture.md) · [双端契约](autograd/contract.md)

目标是让同一段计算在 eager 训练、函数变换和编译执行中共享直接线性化和转置。按新架构独立验收，初始状态下所有任务均待验收。旧版测试结果、API 同名和已有实现均不自动计入进度。

| 顺序 | 先交付什么 | 通过条件 |
| --- | --- | --- |
| M1 · P0 | CPU F64 最小闭环 | 广播平方和从主值走到 JVP、VJP 和 backward，双端数值及错误一致 |
| M2 · P0 | 通用原语与运行时 | 两种执行入口共享规则，支持多输出、所有权与失败恢复 |
| M3 · P0 | 高阶和结构化变换 | 残差、方向和种子可继续求导，嵌套无固定阶数上限 |
| M4 · P1 | 批量化、扩展与编译 | 组合变换经过验证、解释与编译对照 |
| M5 · P1/P2 | 数学、设备和规模化 | 按公开矩阵发布覆盖、限制、误差和性能证据 |

每个阶段同时执行[全程验收](#validation)。每项公开功能在同一改动完成 Rust 实现、公开 Rust API、PyO3 委托、Python 导出与类型声明、双端测试和文档。内部验证状态和可变 builder 保持封装。完成一项时附提交、复现命令和结果，缺失、跳过及未验证项保持开放。

### 2026-12-12 复验进度

[逐项提交与复现命令](autograd/acceptance.md#release-recheck) · [CPU 算子实测](autograd/operator_matrix.md) · [JAX 组合与拒绝条件](autograd/jax_inventory.md#有序组合) · [执行成本](autograd/scaling.md)

本轮验收 26 项。09.3 仍需[至少两张物理卡](autograd/cuda_program.md#多卡验收)。现有机器的双流测试只覆盖单卡。原生 JIT 仍拒绝动态 cond，算子表中的空白也没有执行证据，因此不宣称 M4、M5 全面达到 JAX 覆盖范围。

<a id="m1"></a>
## M1 · P0 最小闭环

按下列顺序实现，先用[共享样例](autograd/contract.md)固定期望值。范围限于实数、纯操作、静态规格和单基本块，无需等待 JIT。

- [x] 1.1 建立双端 fixture，覆盖广播平方和、重复操作数、未使用输入、错误种子和旧梯度槽。独立写出解析结果。
- [x] 1.2 定义值规格、独立 ID、一般 SSA、残差签名及[受限线性指令](autograd/ir.md)。实现受检构造、验证态和解释器。用 Rust 编译失败用例验证普通程序不能转置，运行时拒绝跨 arena 引用、非法广播、方向乘方向和仿射偏移。
- [x] 1.3 为 add、broadcast、mul、sum 实现主值、抽象求值与直接线性化。Eager Tape 增量发出指令，一般 SSA 用同一规则生成主值与残差程序及线性程序。检查平方只保存一份系数。
- [x] 1.4 实现逆序转置、符号零、贡献相加及转置后复验。公开 linearize、linear_transpose、jvp、vjp、grad 和 value_and_grad，验证重复应用无需重跑前向。
- [x] 1.5 公开可记录叶子、backward、梯度读取和清空。验证函数式调用不写槽，命令式只在全部成功后提交。按叶子身份合并贡献。

M1 证据见 [共享样例](../crates/rivet-core/tests/fixtures/direct_ad.json) 和 [复现记录](autograd/acceptance.md)。

退出检查要求两端得到主值 30、方向导数 22、内积两侧均为 44。对比 eager 和 SSA 两条入口的残差签名和数值，检查双转置、错误恢复及连续两轮训练。若需分别维护 eager 反向公式和程序反向公式，则本阶段尚未完成。

## M2 · P0 原语协议与资源管理

依赖 M1。按[原语协议](autograd/architecture.md)和[执行策略](autograd/execution.md)扩展。

- [x] 2.1 建立内建枚举与扩展注册表。区分 NoTangent、符号零、未使用输入和缺失规则。按原语、设备、dtype、变换及限制生成双端能力查询，并以实际执行核对。
- [x] 2.2 覆盖 CPU F32/F64、非线性函数、视图、矩阵两侧乘法、索引、重复散射、多结果和共享子表达式。新增一个复合算子，只写分解或直接线性化规则，验证两端正反向。
- [x] 2.3 实现作用域、TraceId、RAII 恢复、闭包捕获、记录开关和 stop_gradient。验证未记录路径的分配，拒绝 tracer 逃逸和非法重入。
- [x] 2.4 交付 apply、apply_once、独立工作区和只读残差。覆盖 Python 句柄别名、并发种子、别名写入、异常、panic、引用环、深链释放和失败后重试。
- [x] 2.5 验证多叶提交、并行归约及 hook 错误。测试同一叶子的不同使用位置、两个输出共享前缀、重复反传及零梯度清空。记录残差字节与峰值内存。

M2 的[复现记录](autograd/acceptance.md#m2)包含提交、测试命令、分配计数和峰值内存。

退出检查用不同输入复用同一程序，交替调用新旧句柄。数值应各自对应原求值点，释放全部句柄后无残差滞留。

## M3 · P0 可组合的函数变换

- [x] 3.1 外层解释器追踪残差构造、线性指令与转置累加。覆盖前套前、反套反、前套反、反套前、三层以上混合和对种子、方向求导。
- [x] 3.2 统一 argnums、has_aux、静态参数、关键字参数、PyTree 注册和叶子顺序。覆盖空树、重复句柄、多输入输出、不可微索引和树路径诊断。
- [x] 3.3 提供 jacfwd、jacrev、jacobian、hessian、hvp、分块和矩阵自由接口。Hessian 块轴按输出、第一输入、第二输入排列。单方向 JVP、VJP、HVP 不物化稠密导数。
- [x] 3.4 用可微参数更新验证对初值、学习率和闭包捕获求导。用非方形映射、混合偏导和参数树逐叶对照独立参考。

M3 的[复现记录](autograd/acceptance.md#m3)包含混合阶数、块轴和可微更新对照。

退出检查用 `x⁴` 在 2 处得到 32、48、48、24、0、0，零结果可继续求导。用 exp 或 sin 验证超过八阶的非零结果，用[三次函数](autograd/design.md)分别检查残差和种子依赖。

## M4 · P1 变换组合、扩展与编译

以下三组任务共享 M2 的原语协议。可并行开发，组合验收依赖 M3。
已通过项目的提交和命令见[阶段验收记录](autograd/acceptance.md#m4--已验收范围)，使用边界见[控制流与隐式求解](autograd/control.md)。

### 04 · P1 算子级 vmap 和批量微分

- [x] 04.1 引入逻辑批轴与物理轴映射。支持嵌套批轴、非零轴、负轴、未映射参数、树形 in_axes/out_axes、空批次和批长不一致诊断。
- [x] 04.2 为逐元素、广播、归约、视图、矩阵、卷积、索引、散射、随机数和控制流实现 batching rule。定义随机策略，使用显式可拆分随机状态并验证重放。
- [x] 04.3 让 batched JVP/VJP、Jacobian 和 Hessian 复用批量规则及分块计划。可查询回退原因，热点路径消除逐样本 Python 调用和逐种子图遍历。
- [x] 04.4 验证嵌套 vmap、vmap(grad)、grad(sum(vmap))、vmap(hessian) 与批量自定义规则。逐样本梯度求和仅在相同目标与归约下比较。

验收以显式循环和 JAX 为双基准。记录批长 1、32、1024 时用户回调次数、算子调用次数、耗时和峰值内存。支持批量规则的纯函数回调次数应独立于批长。

### 05 · P1 自定义微分与可扩展性

- [x] 05.1 实现 custom_jvp、custom_vjp，支持树形残差、不可微参数、符号零、外层捕获和多阶嵌套。明确仅有 VJP 时前向模式的支持条件和与 JAX 的语义差异。
- [x] 05.2 提供自定义批量规则和原语扩展示例。检查方向或种子线性、转置一致性、错误形状、非法 detach 和缺失规则。
- [x] 05.3 验证用户规则与 vmap、checkpoint、编译和并行执行的组合。测试回调生命周期、异常恢复、跨语言引用环和释放。
- [x] 05.4 支持隐式微分，提供等价于 custom_linear_solve 和 custom_root 的接口。用可解析线性系统及非线性定点验证正向、转置求解、参数梯度与不收敛诊断。

### 06 · P1 可追踪程序、控制流和编译组合

沿用 M1 的 SSA、验证器和解释器。编译后端消费已验证的程序，显式编译请求失败时提供诊断。

- [x] 06.1 扩展抽象求值、形状与类型推断、常量和闭包处理、部分求值、残差提取、程序检查与解释执行。提供 eval_shape、make_ir 等价接口。
- [x] 06.2 组合 JVP、线性转置、批量化和重计算，每轮改写后重新验证。记录副作用和随机状态，对依赖动态值的 Python 分支、动态形状或逃逸值明确报错。
- [x] 06.3 支持 cond、switch、scan、静态与动态 fori_loop、while_loop。逐项标记正反向支持，动态循环的反向边界按 JAX 同条件验证。可支持额外的有界重放策略。
- [x] 06.4 扩展 checkpoint/remat，验证嵌套重算、循环残差、随机重放、自定义规则及高阶梯度。量化保存字节和重算成本。
- [x] 06.5 实现 jit、静态参数、缓存特化、形状多态适用范围、AOT 导出。验证 jit(grad)、grad(jit)、jit(vmap(grad)) 和通过 scan 的高阶反传。
- [x] 06.6 实现常量折叠、公共子表达式消除、死代码消除、算子融合和内存规划。优化前后对照值与梯度，区分首次编译、缓存命中和稳态执行。
- [x] 06.7 实现显式 buffer donation，覆盖别名、存活残差、视图、异步事件及无法复用时的新分配。验证缓存不持有动态残差，改变输入、规则版本、设备或静态参数时正确重绑定或重新特化。

退出检查用同一原语通过三阶混合导数、批量和编译组合，比较解释执行与编译的主值、JVP、VJP 和错误语义。

## M5 · P1/P2 算子覆盖与规模化

### 07 · P1 数学算子与数值契约

[CPU 算子差距表](autograd/operator_matrix.md) · [数值与拒绝路径验证](autograd/acceptance.md#m5--071-和-072)

- [x] 07.1 从原语注册表自动生成差距表。覆盖 atan2、hypot、nan_to_num、nan 系归约、meshgrid、cartesian_grid、浮点转换和相关标量/反向运算符。复核 matrix_copy 和对称秩更新。
- [x] 07.2 为 fmod、remainder、floor_divide、ceil、floor、round、sign、trunc、并列极值、重复索引和边界点制定分段导数或拒绝约定。离散、量化、统计计数和独占写操作单独分类。
- [x] 07.3 覆盖三角求解、 solve、inverse、det、slogdet、Cholesky 及求解。验证矩阵与向量右端、转置、批量和广播。
- [x] 07.4 扩展 QR、LU、lstsq、SVD、svdvals、pinv、eigh、eigvalsh、eig、matrix_exp、matrix_power 和稀疏求解。单列奇异、病态、重根、符号或相位不唯一的限制。
- [x] 07.5 覆盖 erf 的高阶路径及 erfc、erfinv、gamma、lgamma、digamma、polygamma、beta、不完全 beta、Bessel、zeta、log_ndtr。按可微依赖链验收。
- [x] 07.6 针对极值、溢出、下溢、NaN/Inf、零、空轴、非连续布局和混合精度建立回归集。区分数学未定义、参考实现差异与 Rivet 缺陷。

### 08 · P1 精度与复数

- [x] 08.1 增加 complex64/complex128 存储、类型提升、real/imag/conj、Hermitian 转置、复数矩阵运算及 FFT。定义实损失、复输出和全纯函数的求导接口。
- [x] 08.2 明确复数切向、余切向和共轭约定。以实部虚部分解验证 JVP/VJP、高阶导数及伴随恒等式。对照 JAX 与 PyTorch 时显式转换不同约定。
- [x] 08.3 支持 autocast、master parameter、LossScaler 及 F16/BF16 可微输入。定义计算、累加、返回梯度和高阶导数 dtype，验证舍入、非有限跳步和 F64 保真。

### 09 · P2 设备与规模化

- [x] 09.1 分离设备无关求导规则与专用数值内核。增加 GPU 存储、分配器、异步流、事件、同步和跨设备拷贝求导，接入矩阵、卷积与 FFT 后端。
- [x] 09.2 验收 GPU 正反向、批量化、重计算、编译和高阶求导。检查隐式 CPU 回退、主机传输、异步生命周期和峰值显存。
- [ ] 09.3 支持设备网格、分片、跨设备映射和集合通信的求导与转置。验证多设备梯度归约、分片结果还原及与单设备数学等价性。缺少实机时保留未验证状态。

<a id="validation"></a>
## 10 · 全程验收与发布

从 M1 开始按阶段扩充证据。JAX 作为函数变换的数值与组合参考，PyTorch 作为命令式训练的行为参考。单独报告设计约定不同、参考拒绝和 Rivet 尚未支持的情况。

- [x] 10.1 固定 JAX、jaxlib、PyTorch、Rust、Python、硬件与编译配置。建立共享输入和可复现随机种子。对照 JAX 的公开变换及原语清单，逐条登记等价、部分支持、缺失、超出与参考本身不支持。冻结对照范围并记录版本变化。
- [x] 10.2 将能力矩阵接入 CI。每个原语覆盖正向值、JVP、VJP、批量、二阶、代表性更高阶及拒绝路径。每种变换做两两嵌套，关键路径覆盖三层及以上。禁止静默跳过、静默断图或以回退掩盖未实现的规则。
- [x] 10.3 组合解析解、F64 双步长方向差分、JVP/VJP 内积、混合偏导对称、HVP 对照及 JAX x64。按 dtype、阶数、条件数设置误差预算，报告最坏误差和失败输入。高阶以解析解和独立参考为主。
- [x] 10.4 每项公开功能同一改动交付 Rust 实现与 API、PyO3 委托、Python 导出和类型声明，两端共享用例及文档。Python 不另写求导引擎。验证关闭 autograd 时原有功能和开销。
- [x] 10.5 建立以下端到端验收集。每例比较原始结果、目标梯度和执行成本，保存可运行脚本。

| 用例 | 必验结果 |
| --- | --- |
| PINN | 二阶空间导数构成损失，再对参数求导，验证三阶混合偏导 |
| 曲率正则化 | 对 HVP 和 Hessian 范数求参数梯度，验证方向依赖及内存 |
| 元学习 | 多次可微更新后对初值和学习率求导，比较展开与 scan |
| 批量模型 | 参数树逐样本梯度、嵌套批轴和编译后结果一致 |
| 线性系统与定点 | 隐式梯度与解析解或收敛展开对照 |
| 长序列 | scan 与 checkpoint 组合，验证随机重放、梯度和内存 |
| 扩展原语 | 用户定义规则经高阶、批量和编译后可复用 |

- [x] 10.6 同机 Release 对照基线与 JAX。固定线程、dtype、形状、批长和方向数，预热并同步设备。记录冷启动、中位耗时、分配、峰值内存、残差、回退及随阶数和批长的增长。复测无追踪、一阶训练、深链和小图开销。
- [x] 10.7 发布逐项证据，包含提交、测试命令、结果、跳过原因、性能差距和限制。尚有未解决的核心变换缺口、未验证的目标平台或重大数值错误时，只标注已通过的里程碑。分别报告微分能力、算子覆盖和执行性能。

以下命令示范如何限定构建范围。按阶段替换为新测试目标，旧脚本需适配新契约后再用于验收。

```bash
cargo check -j 12 -p rivet-core --lib
cargo test -j 12 -p rivet-core --features autograd --test autograd_higher --test autograd_forward --test autograd_jacobian --test autograd_vmap
maturin develop -j 12
.venv/bin/python -m pytest tests/autograd/
maturin develop --release -j 12
.venv/bin/python bench/autograd/check_autograd.py --runs 3
```

性能专项复用 [linearize](../bench/autograd/autograd_linearize.py)、[Jacobian](../bench/autograd/autograd_jacobian.py)、[vmap](../bench/autograd/autograd_vmap.py) 和 [checkpoint](../bench/autograd/autograd_checkpoint.py)。涉及 Tensor 构造或视觉变换时按仓库要求跑 Release decoded CIFAR 对照，涉及 worker 调度、批处理或转换位置时加跑 worker sweep。

## 11 · 独立扩展

- [x] 11.1 评估命令式梯度查询的可微返回值和显式记录复用。分别验证外层依赖、消费语义和引用环，保持默认叶子槽脱离记录。
- [x] 11.2 Taylor-mode。参考 JAX experimental.jet，定义阶乘归一化和截断阶数，用高阶方向导数对照嵌套 JVP 与解析 Taylor 系数。
- [x] 11.3 矩阵自由的 Gauss–Newton、Fisher 向量积及稀疏 Jacobian/Hessian。以小规模稠密结果和大规模内存曲线验收。
- [x] 11.4 可微 ODE、隐式优化层与科学计算示例。比较离散展开、伴随法以及误差容限对导数的影响。

## 上游源码入口

以下路径均相对于各自仓库根目录。进行对照时记录使用的提交版本。

- JAX 的变换入口在 `jax/_src/api.py`。追踪、微分与批量化见 `jax/_src/core.py` 和 `jax/_src/interpreters/{ad,batching,partial_eval}.py`。扩展规则和重计算见 `jax/_src/custom_derivatives.py`、`jax/_src/ad_checkpoint.py`、`jax/_src/lax/control_flow/` 和 `jax/experimental/jet.py`。
- PyTorch 的反向引擎见 `torch/csrc/autograd/engine.cpp`。导数定义和变换见 `tools/autograd/derivatives.yaml`、`torch/csrc/autograd/FunctionsManual.cpp` 和 `torch/_functorch/eager_transforms.py`。
