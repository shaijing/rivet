# Rivet 算子体系待办

本页跟踪 `rivet_core::ops` 及其 Rust、IR、PyO3 消费端尚未完成的工作。已支持的算子和变换以[算子能力矩阵](autograd/operation-catalog.md)和 [Primitive 规则表](autograd/primitive-rules.md)为准，查询接口见[注册表文档](autograd/primitives.md)。

整理时共有 350 个规范算子：50 个 Primitive、39 个 Composite、24 个 IrOnly、237 个 RuntimeOnly。RuntimeOnly 表示尚无已注册的 IR 路径，不代表 Eager 不可用，也不要求为每个算子新增 Primitive。

## P0：正确性与契约核对

### 1. 条件选择和非有限值求导

- [ ] 在 `tests/autograd/validation/test_catalog_selection.py` 增加 `where_cond` 的 JVP/VJP 回归用例。让未选分支的方向或余切包含 NaN、±Inf，覆盖标量、广播、重复输入和全真/全假掩码。
- [ ] 核对 `crates/rivet-core/src/ir/linear/{build,nonlinear}.rs` 中的掩码系数与 `Action::Scale`。乘零不能屏蔽 NaN/Inf；若复现污染，改为真正的条件选择，并同步线性 IR 验证、转置、冻结和执行路径。
- [ ] 对 `masked_softmax`、`softmax`、`log_softmax`、`log_sum_exp` 补充反向数值对照：并列无限最大值、全负无穷、全掩码、被屏蔽的 NaN、有效位置的 NaN 和空维度。区分前向已验证与梯度已验证。
- [ ] 对 `normalize`、`vector_norm`、`cosine_similarity` 补充零向量、极小/极大幅值、`eps=0`、非整数 p 和无穷范数的梯度对照。

**验收**：未选分支不污染有效结果，广播梯度正确归约，掩码不传递切向量；Eager、解释器、冻结和编译路径遵循同一约定。对不可导点明确记录所采用的约定。

### 2. 全量签名审计

- [ ] 对照 `crates/rivet-core/src/ops/{device,catalog}.rs`、`crates/rivet-core/src/tensor/` 及实际 IR trace，逐项核对所有 `Variadic`、`Range`、多输出及可选 Tensor 参数。优先检查 `chunk`、`split*`、`nonzero`、`iter_dim`、`pad_sequence`、`histogram`、`einsum` 和线性代数分解。
- [ ] 逐个核对 Device 入口与别名，区分设备 Tensor 参数、IR SSA 输入和静态属性。若同一 `OpKind` 的不同入口签名不同，在调用形式层声明覆盖，不在 `BackendOp` 新增特判。
- [ ] 检查除 `meshgrid`、`copy_many_to` 外是否还有输入输出数量关联。只有存在真实用例时才扩展 `ArityRelation`；依赖形状或属性的约束交给具体 verifier。
- [ ] 为每个修正添加真实调用和错误签名测试，覆盖空输入、上下界、越界及可选参数组合，避免只用目录自身验证目录。

**验收**：每个高风险签名都有实现依据和边界测试；Rust、Python 及 `PrimitiveDefinition::decomposition` 对结构合法性的判断一致。

## P1：补全静态语义与分解能力

### 3. 属性、类型、形状及运行时原因

- [ ] 补齐 350 个算子的属性清单，明确区分“无属性”和“尚未登记”。区分语义属性、Device 参数及 IR 编码字段，记录必选性、默认值、枚举范围和互斥约束。
- [ ] 扩展编译期检查：属性默认值与类型一致、共享 Kernel 目标和依赖相容、分解必需项无重复。为非法声明增加编译失败测试。
- [ ] 审计 RuntimeOnly、IrOnly 的 `ShapeRule`、`TypeRule` 和 `MemoryBehavior`。对 Primitive 与 Composite 已登记的规则增加真实推导对照，不以“非 Unknown”代替正确性验证。
- [ ] 细化 `RuntimeReason::Unspecified`，区分暂未接入、设备专用、外部库、动态输出和宿主操作。按实际需求选择下一批可组合算子，不强求 RuntimeOnly 清零。

**验收**：能从 Rust 和 `rv.ops` 查询已知契约及未覆盖项；非法属性在构造或验证阶段被拒绝，不静默套用错误默认值。

### 4. Effects、内存行为与数学性质

- [ ] 将计算效果与 `OpStructure`、`MemoryBehavior` 完全分离，保留旧 `Effects` 查询兼容性。为 Call、分支、循环、Checkpoint 和自定义导数明确嵌套效果传播规则。
- [ ] 根据真实存储契约核对 View、Fresh、MayAlias、Identity 和 Unknown，覆盖非连续输入、零尺寸、同设备复制及不改变 dtype 的 Cast。
- [ ] 完善可查询的算子性质：逐元素、广播、只改变形状、交换性、条件性结合律等。区分整数、严格 IEEE 浮点与 fast-math，不把数学恒等式直接当成可重排许可。
- [ ] 在 CSE、DCE、常量折叠、View 传播和内存复用中逐步消费这些信息；对随机数、Guard、Transfer、未知效果和别名冲突加入反例测试。

**验收**：未知语义默认保守；优化前后结果、效果顺序及可观察的存储行为一致。

### 5. 多路径 Composite 分解

- [ ] 在 `DecompositionSchema` 现有必需/可选依赖之上支持多条具名路线，描述适用条件、版本和回退顺序。路线声明留在 `rivet_core::ops`，选择和执行留在 `rivet-core` / `rivet_core::ir::portable`。
- [ ] 区分目录层的保守能力与具体签名选中路线的能力。报告阻塞的叶算子、缺失规则和限制原因；未选路径不应否决可执行的特化。
- [ ] 增加实际 trace 分支覆盖：Conv2d 有无 bias、分组、布局、空批次；单/多坐标网格；整数和浮点标量；归一化可选权重与偏置。
- [ ] 验证优化前的必需依赖及允许的叶节点；冻结、CSE 和常量折叠后允许节点消失。另做数值和梯度对照，不能以依赖集合相同推断数学等价。

**验收**：同一算子能按签名选择不同合法路线，选择可复现、可解释；无可用路线时返回具体错误。

## P2：维护性与性能

### 6. 声明 DSL 和目录组织

- [ ] 将长位置参数逐步迁移到具名字段的 Rust 宏声明，优先迁移签名、编码、共享 Kernel 和分解依赖。保留 Pliron derive 所需的字面量和现有宏消费端兼容性。
- [ ] 沿用 `catalog.rs` 的领域分片方式拆分 `device.rs`，由统一入口生成设备目录。先固定 `BackendOp::ALL` 顺序、别名、规范名称和方言映射快照，再拆分文件。
- [ ] 清理跨 crate 重复规则；将仍使用布尔索引选择器的调用迁移到 `IndexMode` / `IndexDirection`。持久化仅使用规范名称，不使用枚举数值。

**验收**：纯重构不改变名称解析、设备入口顺序、IR 往返结果或生成的能力矩阵。

### 7. 元数据专项基准

- [ ] 为 `from_name`、`schema_ref`、`query`、`leaf_kinds`、`dependents`、`operation_catalog` 建立 Release 基准，区分首次初始化、缓存命中、单算子查询和全目录扫描。
- [ ] 对比改动前后耗时、分配次数、常驻内存和编译成本，记录提交、工具链、硬件、样本量与波动范围。不要把元数据查询收益表述为 Tensor 内核加速。
- [ ] 仅在基准确认瓶颈后增加反向依赖或别名索引，并验证缓存不影响动态注册表隔离、遍历顺序及并发安全。

**验收**：提供同机可复现的对照数据和回归阈值；未测量的优化不标注加速比例。

## 发布前验证

- [ ] **GPU 实机**：目前仅完成 `nvidia-cuda` Feature 编译检查。使用可用 GPU 实测新增 Primitive 和 Composite 的 F32/F64 前向、JVP、VJP、vmap、Jet 与 CUDA 编译执行；记录 GPU、驱动、工具链、误差及跳过原因。
- [ ] 覆盖 CPU Native 和 CUDA 的广播、非连续布局、空维度、整数边界、NaN、±Inf、正负零、并列极值和多轴归约；确认不支持的签名给出正确限制。
- [ ] 每项新能力同时提供公开 Rust API、委托 Rust 的 PyO3 接口、Python 类型声明、测试和文档。变更目录后重新生成并校验能力矩阵。

### 常用回归命令

```bash
cargo test -j 12 -p rivet-core --test operation_contracts
cargo test -j 12 -p rivet-core --lib --test operation_catalog
cargo test -j 12 -p rivet-core --lib ir::portable
cargo check -j 12 -p rivet-core --lib --features nvidia-cuda

maturin develop -j 12
.venv/bin/python -m pytest -q tests/autograd/validation/test_{operation_catalog,primitive_rules,catalog_composites,catalog_selection}.py
.venv/bin/python -m pytest -q tests/autograd
.venv/bin/python bench/validation/check_primitive_rules.py --check
```

若目录变更符合预期，先运行不带 `--check` 的生成脚本并审阅文档差异，再执行校验。性能基准使用 `maturin develop --release -j 12`，不要使用 Debug 构建。
