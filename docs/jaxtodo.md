# Rivet 算子与 IR 改进路线图（对照 JAX）

本页记录 2026-12-15 对 Rivet `4de66ad` 和本地 JAX `907b63dcc5` 的源码审查。范围覆盖算子定义、抽象求值、SSA 构建、自动微分、批处理、部分求值、优化和执行。文中的 JAX 路径相对于 `/home/lingyu/ws/gitWS/jax`，源码链接固定到该版本。相关文档见[算子待办](opstodo.md)、[IR 待办](irtodo.md)和[自动微分设计](autograd/README.md)。

**先修复跨执行路径的语义差异，再扩大程序变换的覆盖范围。** 本次在 Rivet CPU 上复现了三类正确性问题和一处可观察行为描述差异。优先保留复现用例，再推进共享分析、区域变换和多结果指令。

- [实施顺序](#实施顺序)
- [架构对照](#架构对照)
- [已复现的问题](#已复现的问题)
- [算子定义与能力查询](#算子定义与能力查询)
- [抽象值与符号形状](#抽象值与符号形状)
- [多结果指令与共享分析](#多结果指令与共享分析)
- [批处理与控制流](#批处理与控制流)
- [部分求值与残差策略](#部分求值与残差策略)
- [副作用与变换约束](#副作用与变换约束)
- [自动微分与线性程序](#自动微分与线性程序)
- [优化与后端](#优化与后端)
- [诊断与公开接口](#诊断与公开接口)
- [测试矩阵与验证记录](#测试矩阵与验证记录)

## 实施顺序

表中工作量是相对估计。复选框跟踪实现和验收，文中的新类型、接口及输出均为设计建议。新增功能在 Rust 层完整实现并公开，同一变更通过 PyO3 委托给 Rust，验证 Python 与 Rust 的能力、错误和边界行为一致。

| 完成 | 优先级 | 工作项 | 价值 | 工作量 |
|---|---|---|---|---|
| [x] | P0 | 修复 Factor、FactorJvp、FactorVjp 抽象推导 | 极高 | 小至中 |
| [x] | P0 | 修复 Pow 极小非零底数的梯度 | 极高 | 小至中 |
| [x] | P0 | 建立抽象与具体推导一致性测试 | 极高 | 中 |
| [x] | P0 | 修复分支结果的批维推导 | 高 | 中 |
| [ ] | P0 | 统一运行时检查与可观察行为描述 | 高 | 小至中 |
| [ ] | P1 | 共享具体和符号形状规则 | 极高 | 中至大 |
| [ ] | P1 | 向量化 vmap(scan) 的循环体 | 极高 | 大 |
| [ ] | P1 | 支持区域内部的部分求值 | 高 | 大 |
| [ ] | P1 | 支持区域内部的死代码消除（DCE） | 高 | 中 |
| [ ] | P1 | 抽取共享 IR 分析 | 极高 | 中 |
| [ ] | P1 | 扩展符号维度、规范化与约束求解 | 高 | 中 |
| [ ] | P2 | 引入原生多结果指令 | 极高 | 大 |
| [ ] | P2 | 联合规划分支线性化和残差 | 高 | 大 |
| [ ] | P2 | 按内存预算选择保存或重算残差 | 高 | 中至大 |
| [ ] | P2 | 布局传播、融合和缓冲区规划 | 极高 | 大 |
| [ ] | P2 | 结构化公共子表达式消除（CSE） | 中至高 | 中 |
| [ ] | P3 | 向量化动态 while | 高 | 大 |
| [ ] | P3 | 扩展副作用分类和变换约束 | 高 | 大 |
| [ ] | P3 | 编译过程解释、来源追踪和调试工具 | 高 | 中 |

若只推进五项，先统一抽象求值并补齐全算子测试，随后处理批维分析和 `vmap(scan)`，抽取依赖、活跃性和副作用分析，让部分求值、DCE 与 AD 进入嵌套区域，最后将现有分组表示迁移为原生多结果指令。前几项可在现有 IR 上实施，避免让正确性修复等待结构迁移。

## 架构对照

| 能力 | Rivet | JAX 对照 | 建议 |
|---|---|---|---|
| 算子身份与元数据 | `ops/catalog/`、`ops/semantics.rs` | `jax/_src/lax/` | 保留集中目录，减少重复语义 |
| Primitive 定义 | [definitions.rs](../crates/rivet-core/src/ops/definitions.rs) | [Primitive](https://github.com/jax-ml/jax/blob/907b63dcc5/jax/_src/core.py#L641) | 继续使用 Rust 静态分派 |
| 类型与推导 | `ir/primitive.rs`、`ir/portable/abstract_value.rs` | AbstractValue、ShapedArray、abstract_eval | 共用形状和类型契约 |
| 符号形状 | `ir/symbolic.rs` | `jax/_src/export/shape_poly.py` | 增加表达式和约束求解 |
| SSA 与追踪 | `ir/mod.rs`、`ir/staging/` | Jaxpr、ClosedJaxpr | 完善多结果和来源信息 |
| 自动微分 | `ir/ad.rs`、`ir/linear/` | `interpreters/ad.py` | 保留独立 Linear IR |
| 批处理 | `ir/batch.rs` | `interpreters/batching.py` | 逐结果推导批维 |
| Taylor 展开 | `ir/jet.rs` | `jax/experimental/jet.py` | 记录阶数和控制流支持边界 |
| 部分求值 | `ir/partial.rs` | `interpreters/partial_eval.py` | 深入分支、循环和重算边界 |
| 副作用 | `ir/effects.rs` | `jax/_src/effects.py` | 统一变换约束 |
| 控制流 | `ir/branch.rs`、`ir/loops.rs` | `lax/control_flow/` | 支持联合分析与循环体变换 |
| 优化 | `ir/optimize.rs` | Jaxpr 变换及 XLA | 分阶段验证和优化 |
| 编译 | `ir/native.rs`、`ir/cuda/` | `interpreters/mlir.py` | 区分通用语义与后端降级 |
| 扩展注册 | `ir/registry.rs` | `jax.extend`、解释器注册表 | 区分声明能力与具体请求验证 |

### 建议保留的基础

1. **静态 PrimitiveRule**。JAX 分别注册 abstract eval、JVP、batching 和 lowering。Rivet 的 catalog 提供规则族，`PrimitiveDef` 集中声明 abstract_eval、jvp、batching、jet、partial_eval、effects。利用枚举穷举、编译期检查和单态化，避免在执行热路径引入大量动态注册与分派。
2. **独立 Linear IR**。`LinearizedProgram`、`LinearOp`、残差、转置、重算、自定义导数和 portable linear dialect 已有明确表示，可继续用于稀疏方向、高阶导数和残差优化。
3. **不可变 FrozenProgram**。[frozen.rs](../crates/rivet-core/src/ir/staging/frozen.rs) 已有常量池、执行计划、指纹、SSA 值信息、槽位复用和 portable IR 恢复。将这些能力复用于编译、缓存、导出和变换前后验证。

## 已复现的问题

### P0-1 矩阵函数的抽象推导与具体推导分歧

[Primitive::infer](../crates/rivet-core/src/ir/primitive.rs#L148) 对 Factor 调用 [MatrixFunction::output](../crates/rivet-core/src/ir/dense.rs#L73)，并检查 JVP/VJP 方向形状。[infer_symbolic](../crates/rivet-core/src/ir/symbolic.rs#L67) 修复前缺少对应的 Factor 家族规则，默认分支 `_ => a.clone()` 会沿用首个输入的形状。

修复前复现时为 `Primitive::Factor(k)` 分别调用 `abstract_eval(&[m.value_type()])` 和 `infer(&[&m])`，其中 `m` 是 CPU 上的 `F64[2, 3]`。即使没有动态维度，结果也不同。

| k | 抽象求值实测 | 具体推导实测 | 应满足的契约 |
|---|---|---|---|
| Pinv | [2, 3] | [3, 2] | 交换矩阵末两维 |
| Svd | [2, 3] | [12] | 当前内部打包长度为 4 + 2 + 6 |
| Det | [2, 3] | 拒绝非方阵 | 两条路径均拒绝 |

JAX 为 [QR](https://github.com/jax-ml/jax/blob/907b63dcc5/jax/_src/lax/linalg.py#L2096) 和 [SVD](https://github.com/jax-ml/jax/blob/907b63dcc5/jax/_src/lax/linalg.py#L2345) 显式推导输出。Rivet 应保持自己的打包约定，待多结果迁移后再更新表示。

- [x] 补齐 [Factor](../crates/rivet-core/src/ops/linalg/factor.rs)、FactorJvp、FactorVjp。JVP 方向与原输入同形，VJP 方向与原输出同形，分别验证返回形状。
- [x] 仅允许显式声明 Preserve 的规则直接返回输入形状。暂不支持的符号维度给出明确错误。
- [x] 遍历 MatrixFunction，覆盖方阵、长矩阵、宽矩阵、批量前缀、错误方向和非法秩。
- [x] 对 Factor 家族验证抽象求值的 dtype、shape 与 infer 相同，语义非法输入两边均拒绝。
- [x] [一致性测试](../crates/rivet-core/tests/autograd_inference.rs) 按操作种类与参数个数覆盖注册表，验证静态输入的约束、具体化结果和非法输入。单独检查设备不匹配与存储字节数溢出。

静态 reshape 现会立即拒绝元素数不相等的形状（例如 `[2, 3] → [5]`）。仍依赖符号维度的等式在绑定后检查。[Python 测试](../tests/autograd/compiler/test_autograd_ir_primitives.py) 同时对照抽象求值、具体推导和执行结果。

### P0-2 极小底数的 Pow 梯度

修复后，非零底数在零指数处使用 `(y / x) * x^0`，零底数使用安全除数 1。下述用例在 eager、线性化转置、IR 和 native 路径均返回 `dx = 0`。

复现函数为 `f(x, y) = x.pow(y)`，输入为 CPU F64 标量 `x = 1e-310`、`y = 0`，VJP 种子为 1。

| 路径 | 修复前实测 dx |
|---|---|
| Eager vjp_many | 0 |
| Program::grad 后解释执行 | NaN |
| Program::grad 后编译执行 | NaN |
| 固定零指数时的数学期望 | 0 |

[Pow 的系数规则](../crates/rivet-core/src/ops/arithmetic/pow.rs) 修复前对 `x == 0 && y == 0` 调整指数。极小非零 x 仍会计算 `x^(y-1)`，倒数溢出为无穷后与 0 相乘得到 NaN。对照 [eager 算术规则](../crates/rivet-core/src/autograd/rules/arithmetic.rs)、[native 代码生成](../crates/rivet-core/src/ir/codegen.rs)和 [JAX 的左右操作数 JVP](https://github.com/jax-ml/jax/blob/907b63dcc5/jax/_src/lax/lax.py#L6305)。JAX 区分整数与浮点指数，并未由此证明浮点路径能解决该案例。

- [x] 在危险中间值产生前处理零指数，同时保留正底数处的混合偏导。对有限正 x，y 为 0 时先对 x 再对 y 求导应为 `1/x`，不能简单把整条导数路径替换为常量零。
- [x] 沿用 Rivet 对 ±0、零指数、负底数、NaN 和无穷的既有约定，分别检查 dx 和 dy。用可表示的普通正数验证混合偏导，用次正规数验证一阶稳定性。
- [x] 扩展 [autograd_boundaries.rs](../crates/rivet-core/tests/autograd_boundaries.rs)，覆盖 eager、线性化后转置、IR grad、native，以及共享指数广播。

### P0-3 共享选择器导致无关输出被提升为批量结果

修复后，共享选择器按各臂结果决定是否新增批维。嵌套映射保留内层选择器的前导轴，使转置后的梯度也满足分支签名。

以下是临时 Rust 测试的等价伪代码。

```python
def f(pred, x, y):
    return cond(pred, lambda x, y: y * y, lambda x, y: y * y, x, y)

vmap(f, in_axes=(None, 0, None), out_axes=None)
```

修复前实测 batch size 2 时返回 `out_axes=None requires an unmapped result`。选择器和 y 共享，两臂都不依赖 x，结果应可保持共享。

修复前 [batch.rs](../crates/rivet-core/src/ir/batch.rs#L236) 按任一输入带批维推导 mapped，[Branch::batched](../crates/rivet-core/src/ir/branch.rs#L115) 又要求各臂输出带前导批维。JAX 的[共享选择器规则](https://github.com/jax-ml/jax/blob/907b63dcc5/jax/_src/lax/control_flow/conditionals.py#L521) 先分析各臂，再按结果合并。另见 [JAX 分支转发测试](https://github.com/jax-ml/jax/blob/907b63dcc5/tests/lax_control_flow_test.py#L3358)。

- [x] 分离自然批维推导和外部 out_axes 对齐。共享选择器下，各臂对应输出取批维需求的并集，只对必要的臂补广播。
- [x] 保留真正依赖 mapped 输入时对 `out_axes=None` 的拒绝。覆盖仅一臂依赖、两臂均不依赖、选择器本身带批维和原样转发共享输入。
- [x] 扩展 [autograd_branches.rs](../crates/rivet-core/tests/autograd_branches.rs)，检查嵌套 vmap、零长度批和反向传播。

### P0-4 Switch 的运行时检查在公开 effects 中不可见

构造一个执行 `switch(index, [square, square], x)` 后丢弃结果、只返回 index 的程序。输入 `index = 0.5` 时，实测 `program.effects() == []`，而 `program.pruned().run(...)` 仍然报错。

[choose](../crates/rivet-core/src/ir/branch.rs#L29) 要求 switch 索引有限且为整数。[observable](../crates/rivet-core/src/ir/effects.rs#L113) 保留 switch，[collect_effects](../crates/rivet-core/src/ir/effects.rs#L39) 只遍历分支内部。保留非法索引检查有意义，公开查询应能解释该行为。

- [ ] 明确 effects 是否包含运行时检查。纳入 RuntimeCheck 或提供单独的可观察性查询，并使优化器和公开查询共享规则。
- [ ] 验证原程序、pruned、optimized、冻结恢复后对小数、NaN、无穷和越界整数行为一致。越界整数沿用当前截断到分支范围的约定。

## 算子定义与能力查询

### 收敛算子语义

内置原语的模块注册已合并到 catalog。当前新增算子可能同时改动 catalog、semantics、算子模块，以及 IR 的 primitive、symbolic、batch、jet、optimize、codegen 和 portable。矩阵函数遗漏说明了重复维护的风险。

| 责任 | 建议归属 |
|---|---|
| 身份、名称、版本、签名、属性约束 | `ops/catalog/`、`ops/schema.rs` |
| 规则入口、通用构造 | `ops/definitions.rs`、`ops/trace.rs` |
| SVD 输出、Pow 导数、Reduce 批轴等数学语义 | `ops/linalg/`、`ops/arithmetic/`、`ops/reduction/` 等算子模块 |
| Primitive 调用、SSA 遍历、抽象求值框架和变换调度 | `ir/primitive.rs`、拟建的 `ir/abstract_eval/`、`ir/transforms/` |
| 活跃性、依赖、优化和残差规划 | `ir/analysis/`、`ir/passes/`、`ir/linear/` |
| 追踪、序列化和后端降级 | `ir/staging/`、`ir/portable/`、`ir/backend/`、`ir/cuda/` |

- [ ] 按算子逐步迁移，沿用已有 `DiagonalRule::partial`、`DiagonalRule::coefficient<T: Trace>` 和 `FragmentRule::fragment` 的局部实现模式。
- [x] 通过 `BatchRule`、`BilinearRule` 和 `DiagonalRule` 将批轴调整、双线性乘积及特殊 Jet 递推放入算子模块。
- [ ] 为特殊算子提供 abstract_eval 和 simplify 钩子。简单算子继续使用 Preserve、Binary、Matrix 等通用规则，按需要补充 Reduce、Reshape、Custom。
- [ ] 由声明生成或校验分派，缺失特殊规则在构建或契约测试时暴露。保留后端独立选择 kernel 的能力。

### 代数属性与浮点约束

[semantics.rs](../crates/rivet-core/src/ops/semantics.rs) 已描述形状、类型、内存行为、结构、kernel 选择和分解。建议增加逐元素性、交换性、结合性、幂等性、线性操作数集合和保零性，并按 dtype、属性和数学模式限定。

- [ ] 默认 Strict。若增加 Relaxed、Fast，公开每种模式允许的重写，并把影响语义的选项纳入编译缓存键。
- [ ] 严格模式下检查身份和别名约束后再消除同形 reshape 或互逆排列。禁止无条件应用 `x+0`、`x*0`、`x/x`、`log(exp(x))` 和浮点重新结合，覆盖 signed zero、非有限值、舍入和溢出。

### 能力查询

[PrimitiveTransform::check](../crates/rivet-core/src/ir/registry.rs#L119) 会实际构建变换。当前 vmap 探测使用大小 2、轴 0 和随机策略 Error，Jet 探测二阶，部分求值使用交替 known mask 和两种策略。Native 经过冻结、恢复、内联、优化和后端检查。一次成功只说明该探测配置成立。

- [ ] 区分规则声明、代表性探测和针对具体请求的验证。建议状态为 Supported、Conditional、Unsupported、Unknown。
- [ ] 请求携带变换、输入 ValueType、属性、后端和变换参数，覆盖负轴、共享输入、嵌套 vmap、随机策略、Jet 阶数和 known mask。
- [ ] Rust 和 Python 暴露相同的结构化原因及失败位置，例如 `primitive.capability("vmap", ...)`。能力矩阵注明探测条件，避免将某个样例外推到全部调用。

## 抽象值与符号形状

### 共享具体和符号规则

- [ ] 为 usize 和 DimExpr 提供共同的维度运算接口，包括常量、加法、乘法、最小值和广播。可用 `matrix_output<D: Dimension>(op, shape)` 作为首个迁移点。
- [ ] 具体求值直接检查条件，符号求值生成 ShapeConstraint。设备、实际分配上限和布局限制继续由具体层检查。
- [ ] 保留 weak_type、dtype、切向量类型和形状守卫。对 [symbolic.rs](../crates/rivet-core/src/ir/symbolic.rs#L135) 中用空绑定还原具体规格的区域与索引操作，明确支持范围并逐项补全。

### 扩展 DimExpr 与 ShapeEnv

[当前 DimExpr](../crates/rivet-core/src/ir/portable/abstract_value.rs#L66) 支持 Static、Symbol、Add、Mul 和 Broadcast。参考 [JAX _DimExpr](https://github.com/jax-ml/jax/blob/907b63dcc5/jax/_src/export/shape_poly.py#L421)。

| 待补表达式 | 场景 |
|---|---|
| Min、Max | QR、SVD、LU、padding 和拼接 |
| Sub | 切片、solve |
| FloorDiv、CeilDiv | 池化、卷积、分块和补齐 |
| Mod | 整除条件与余数 |

- [ ] 为新增表达式同步实现具体求值、序列化、诊断和约束检查，处理非负维度、除零、溢出和整除要求。
- [ ] ShapeEnv 统一管理符号、表达式和约束，提供 normalize、prove_equal、prove_divisible、prove_nonnegative、bind。
- [ ] 规范化 `n+0`、`n*1`、`n*0`、`n+n`、`(n*4)/4`。必须保留原始表达式的非法维度、未绑定和溢出检查。

### 反解维度

[bind_shapes](../crates/rivet-core/src/ir/portable/abstract_value.rs#L188) 先收集直接出现的 Symbol，再求值所有模式。模式 `[2*n, 128]` 对输入 `[64, 128]`，若 n 未在其他位置单独出现，无法据此绑定为 32。

- [ ] 先求解单变量 `a*n+b=c`，校验结果为非负整数，再处理多个输入的线性关系。参考 [solve_dim_vars](https://github.com/jax-ml/jax/blob/907b63dcc5/jax/_src/export/shape_poly.py#L2007) 和 [_solve_dim_equations](https://github.com/jax-ml/jax/blob/907b63dcc5/jax/_src/export/shape_poly.py#L2100)。
- [ ] 区分解不唯一、无整数解、约束冲突、溢出和未绑定，报告输入位置。无法静态证明但可运行时检查的条件保留为 guard。先实现仿射求解，暂不引入完整 SMT 系统。

## 多结果指令与共享分析

### 从结果分组迁移到多结果指令

[JAX 的 JaxprEqn](https://github.com/jax-ml/jax/blob/907b63dcc5/jax/_src/core.py#L412) 关联输入、多个输出、primitive、参数、副作用和来源。Rivet 的 Program 已支持多输出，已有 OperationInfo、groups、push_group 和部分多结果循环。单个 Primitive 的 infer 和 execute 仍返回单个 TensorSpec 或 Tensor，[Branch::new](../crates/rivet-core/src/ir/branch.rs#L65) 限制每臂只有一个结果。[specialize](../crates/rivet-core/src/ir/optimize.rs#L178) 遇到多结果组会直接复制，跳过后面的通用 CSE 和折叠逻辑。

建议以现有组为兼容层，逐步建立如下数据模型。以下仅示意字段关系。

```rust
struct Equation {
    op: Primitive,
    operands: SmallVec<[ValueId; 3]>,
    results: SmallVec<[ValueId; 2]>,
    effects: EffectSet,
    source: SourceId,
}

struct Value {
    ty: ValueType,
    definition: Definition,
}

enum Definition {
    Input(usize),
    Constant(usize),
    Result { equation: EquationId, index: usize },
}
```

- [ ] 增加 bind_many、infer_many、execute_many，保留 bind_one、infer_one 等单结果快捷入口。验证结果顺序、类型和所属指令。
- [ ] QR、SVD、LU 逐步摆脱打包后 slice/reshape 的内部约定，支持后端按需计算结果。迁移期间验证旧表示和新表示数值一致、冻结及恢复兼容。
- [ ] cond、switch 支持 tuple 输出，scan 支持不同形状和 dtype 的多项 carry。每个结果独立追踪批维、活跃性和残差。
- [ ] DCE 按结果分析，删除未用结果时保留必要的其他结果和副作用。只有后端支持时才跳过部分分解计算。

### 抽取共享分析

建议以现有分析为基础，在 `ir/analysis/` 逐项抽取。先提供逐结果的输入依赖集合和 effect 集合，再扩展到区域摘要。

| 建议模块 | 负责的问题 | 消费方 |
|---|---|---|
| def_use | 谁定义和使用一个值 | DCE、CSE、重写 |
| liveness | 值何时不再使用 | 槽位复用、DCE |
| dependency | 输出依赖哪些输入 | vmap、部分求值、循环不变量 |
| activity | 哪些切向量或余切可能非零 | JVP、VJP、grad |
| effects | 操作是否可删除、复制或重排 | DCE、CSE、重算 |
| cost | 运算、存储和传输代价 | checkpoint、融合 |
| alias | 视图和存储共享 | 缓冲区规划、拷贝消除 |
| shape | 形状关系和守卫 | 符号特化、布局 |
| regions | 嵌套区域的输入输出关系 | cond、scan、while |

- [ ] 在同一个包含共享输入、未用分支参数和循环不变量的程序上，验证 vmap、部分求值、AD 和循环外提使用一致的依赖事实。值依赖与可微性需分开，例如 stop_gradient 保留值依赖但阻断导数。
- [ ] 明确哪些改写会使分析失效。重写后重新验证 SSA、区域签名、结果编号和副作用路径。

## 批处理与控制流

### 保留实际批轴

[Value::input](../crates/rivet-core/src/ir/batch.rs#L65) 使用 `mapped: bool`，把非零批轴 permute 到最前。排列可能只改变布局，但后续 kernel 有时需要物化。对照 [JAX batching](https://github.com/jax-ml/jax/blob/907b63dcc5/jax/_src/interpreters/batching.py#L678)。

- [ ] 以 `BatchedValue { expr, batch_dim: Option<usize> }` 表达实际批轴。区域变换返回程序及逐结果 BatchDim，由 batch_program 推导自然批轴，再由 match_output_axes 处理外部约束。
- [ ] 按算子需求保留或对齐输入批轴，正确移动 reduction 轴、matmul 批维和广播维。只在需要时调整结果布局。
- [ ] 对映射选择器区分逐 lane 选择与标量惰性分支。对照 [JAX 的分支输入保护和副作用限制](https://github.com/jax-ml/jax/blob/907b63dcc5/jax/_src/lax/control_flow/conditionals.py#L473)，验证未选中奇异分支不会污染反向结果。
- [ ] 覆盖负轴、嵌套 vmap、共享特征维恰好等于批大小、空批、标量广播和不同输出轴，比较物化次数与峰值内存。

### P1 向量化 vmap(scan)

[Loop::run](../crates/rivet-core/src/ir/loops.rs#L240) 在 batch_rank 大于零时，逐 lane 执行 get、递归 run，再 stack 输出与 history。对 B=128、T=100 的固定长度扫描，当前路径可能执行 12,800 次单 lane 循环体，目标为 100 次批量循环体。这里估算的是调度次数，算术工作量和实测加速比需另行测量。

对照 [JAX _scan_batching_rule](https://github.com/jax-ml/jax/blob/907b63dcc5/jax/_src/lax/control_flow/loops.py#L1167) 及 [testScanVmapFixpoint](https://github.com/jax-ml/jax/blob/907b63dcc5/tests/lax_control_flow_test.py#L2181)。例如 `carry_out = carry + x`，初始 carry 共享而 x 带批维，下一步 carry 必须带批维。多个 carry 之间可能继续传播这一需求。

```text
carry_batch = init_batch
repeat:
    body = batch_body(const_axes, carry_batch, xs_axes)
    next = union(carry_batch, body.carry_outputs)
    if next == carry_batch: break
    carry_batch = next
return scan(body, align(init, carry_batch), align_sequence(xs))
```

- [ ] 从初始 carry 出发单调提升，每轮至少增加一项批量 carry 或结束。布尔状态最多需要 carry 数量加一次分析。区分时间轴和批轴，保留共享常量。
- [ ] 保留逐 lane 回退处理不支持的循环体、副作用、动态退出或随机流语义。校验 Same、Different、Error 与嵌套流编号，覆盖零批、零步、反向扫描、history 和转置。
- [ ] 同机同配置对比逐 lane 与批量体，分别记录编译时间、稳态耗时、循环体调度次数、kernel 调用和峰值内存。先校验输出、JVP、VJP，再报告性能。

### P3 动态 while

参考 [JAX _while_loop_batching_rule](https://github.com/jax-ml/jax/blob/907b63dcc5/jax/_src/lax/control_flow/loops.py#L1821)。各 lane 退出时间不同，可维护活动掩码。

```text
active = condition(state)
while any(active):
    candidate = body(state)
    state = select(active, candidate, state)
    active = active & condition(state)
```

- [ ] 已退出 lane 保持状态不变。仅在推测执行安全时使用上面的改写，防止未选中非法运算污染梯度或触发额外检查。
- [ ] 保持随机流推进、运行时 guard、副作用顺序和最大迭代限制。覆盖初始即退出、不同步退出、全部退出和超限。无法证明等价时回退。

## 部分求值与残差策略

[known_values](../crates/rivet-core/src/ir/partial.rs#L74) 仅在规则为 Fold 且全部参数已知时把结果标为已知。当前保留闭合区域以便后续 AD 和 vmap 看到原有规则。扩展时继续保留这些边界，按区域语义拆分已知和运行时子程序。

- [ ] 将 Fold、Runtime 扩展为可分派的 Branch、Loop、Checkpoint、Custom 规则。验证输出顺序、ForwardedInput、重复输出、残差去重与副作用执行次数。
- [ ] 对 `cond(pred, sin(w)*x, cos(w)*x)`，若 pred 和 w 已知、x 未知，只在已知阶段计算所选系数。若 pred 未知，分别分析两臂的残差，避免提前执行未选臂的危险运算。参考 [cond 部分求值](https://github.com/jax-ml/jax/blob/907b63dcc5/jax/_src/lax/control_flow/conditionals.py#L623)和[自定义保存策略](https://github.com/jax-ml/jax/blob/907b63dcc5/jax/_src/lax/control_flow/conditionals.py#L691)。
- [ ] 对 `carry + matmul(x, normalize(weight))`，在 weight 不变且外提安全时只计算一次 normalize。分析 carry 依赖的固定点，保持零次循环、错误和副作用语义。参考 [scan 部分求值](https://github.com/jax-ml/jax/blob/907b63dcc5/jax/_src/lax/control_flow/loops.py#L886)和[自定义策略](https://github.com/jax-ml/jax/blob/907b63dcc5/jax/_src/lax/control_flow/loops.py#L1285)。
- [ ] 在 Save、Recompute 之外增加可选的 `Auto { memory_budget }`，与 Linear IR 的 remat 共用 ResidualSchema 和成本模型。禁止重算不可复制的操作。

| 操作 | 初始成本假设 |
|---|---|
| Scalar、Reshape、Broadcast、Add | 优先考虑重算，检查是否导致额外物化 |
| Exp | 结合设备、规模和复用次数选择 |
| Matmul、SVD | 优先考虑保存，检查占用和复用 |
| 大型激活 | 按预算、生命周期和重算时间选择 |

验收时比较 Save、Recompute、Auto 的数值、残差字节数、峰值内存和运行时间。预算无法满足时报告原因，避免静默改变程序语义。

## 副作用与变换约束

[ProgramEffect](../crates/rivet-core/src/ir/effects.rs) 已记录 path、op、key、batch_rank。参考 [JAX 的 Effect 和 EffectTypeSet](https://github.com/jax-ml/jax/blob/907b63dcc5/jax/_src/effects.py#L61)，将操作性质和变换许可分开表达。

- [ ] 统一 observable、has_random、collect_effects 的递归分析。区分 Random、RuntimeCheck、DeviceTransfer，并为将来的 Mutation、HostCallback、Synchronization 留出表达空间。
- [ ] 独立描述 checkpoint 的变换边界。用 removable、duplicable、reorderable、foldable、rematerializable 表达约束，供优化、AD、vmap 和部分求值共同查询。
- [ ] 验证嵌套区域路径、顺序、显式随机 key 和 batch_rank 在重写后仍可解释。区分静态可能发生的 effect 与运行时实际执行的分支。

| 操作 | DCE | CSE | 重算 |
|---|---|---|---|
| 纯 Add | 允许 | 允许 | 允许 |
| 显式 key 随机操作 | 依随机契约 | 受限 | 受限 |
| RuntimeCheck | 通常保留 | 受限 | 受限 |
| DeviceCopy | 依设备和可观察性 | 受限 | 受限 |
| Checkpoint | 保留策略边界 | 受限 | 依策略 |
| HostCallback（预留） | 保留 | 禁止 | 禁止 |

## 自动微分与线性程序

### 零方向与不可微类型

对照 JAX 的 Zero、SymbolicZero、float0、UndefinedPrimal。这些概念分别处理零方向、平凡切空间和转置时缺失的原值。Rivet 已有 TangentType、活跃性和方向选择，可在变换内部进一步区分以下三种状态。

| 建议表示 | 含义 |
|---|---|
| NoTangent | 无需表示普通数值切向量，例如离散输入 |
| Zero(ValueType) | 可微空间内已知为零，保留类型和形状 |
| Value(V) | 实际切向量 |

- [ ] 贯通 JVP、线性化、转置和高阶 AD。避免过早分配零 Tensor 或计算无效的奇异偏导，保持离散输入与普通零方向的区别。
- [ ] 验证不活跃方向不会引入 `0*NaN`，只为活跃输入构建线性项。与实际需要的非有限传播分开测试。

### 分支联合线性化

[linear/branch.rs](../crates/rivet-core/src/ir/linear/branch.rs#L105) 按活跃输入逐臂线性化。标量选择器为残差分别构造分支，避免求值未选中的奇异路径；映射选择器保留完整残差，防止共享特征与批轴混淆。复杂分支可能重复提取残差和执行前向计算。

- [ ] 参考 [JAX _cond_linearize](https://github.com/jax-ml/jax/blob/907b63dcc5/jax/_src/lax/control_flow/conditionals.py#L538)，每臂联合分析全部活跃方向。用 BranchLinearization 组织 primal_branches、linear_branches、residual_layout 和 active_outputs。
- [ ] 合并各臂的残差布局，配合多结果指令减少重复分支。比较重写前后的分支数、指令数、残差字节和前向调用次数。
- [ ] 保持标量选择的惰性、映射选择的逐 lane 梯度、共享残差和自定义导数边界。验证二次转置及高阶组合。

## 优化与后端

[optimize.rs](../crates/rivet-core/src/ir/optimize.rs) 已提供 DCE、常量折叠、CSE、特化和同形 reshape 消除。建议逐步引入带 name 和 run(program, context) 的编译期 Pass 接口，记录每阶段的统计与分析失效情况。

建议的初始顺序如下，具体顺序通过语义测试和性能对比调整。

```text
Verify → Canonicalize → ConstantFold → CSE → DCE
       → RegionSimplify → LoopInvariantCodeMotion
       → ShapeSimplify → LayoutPropagation → Fusion
       → BufferPlanning → Lowering → Verify
```

### 优先实施的改写

- [ ] 合并连续 reshape，先证明中间形状合法、布局与别名语义不变，并保留追踪期间隔离参数出现位置所需的身份操作。
- [ ] 合成连续 permute，消除互逆排列。覆盖非连续输入和负轴规范化。
- [ ] 合并合法的连续 broadcast，检查秩、单例维度、零长度维度和原有错误行为。
- [ ] 预计算只依赖静态形状的元数据，外提安全的循环不变量。
- [ ] 递归进入分支和循环执行 DCE。按活跃输出回推各臂输入及循环 carry，保持外部输入位置和必要检查。参考 [dce_jaxpr](https://github.com/jax-ml/jax/blob/907b63dcc5/jax/_src/interpreters/partial_eval.py#L1241)、[cond DCE](https://github.com/jax-ml/jax/blob/907b63dcc5/jax/_src/lax/control_flow/conditionals.py#L882) 和 [scan DCE](https://github.com/jax-ml/jax/blob/907b63dcc5/jax/_src/lax/control_flow/loops.py#L1235)。
- [ ] 将布局传播、融合和缓冲区规划与后端能力关联。验证实际分配、拷贝、峰值内存和执行时间，避免仅根据指令数判断收益。

### 结构化 CSE

当前 Attribute 对 Remat 和 Loop 等区域使用 Arc 地址，分别构建但结构相同的区域通常无法共享。可以复用 FrozenProgram 的指纹机制，先覆盖纯且无捕获或捕获已规范化的区域。

- [ ] 结构键包括 OpKind、版本、规范化属性、操作数和区域指纹。哈希命中后校验结构相等，避免碰撞误合并。
- [ ] 保留常量精确位模式、捕获值、自定义导数身份和设备语义。禁止合并受随机、错误、独立分配或其他可观察行为约束的操作。
- [ ] 分别构造结构相同和仅一个属性不同的区域，验证共享与拒绝共享。测试 ±0、不同 NaN 位模式、不同 key、Copy 和 ForceContiguous。

## 诊断与公开接口

对照 JAX 的 make_jaxpr、eval_shape 和 jit(...).lower(...)，在已有 make_ir、eval_shape、FrozenProgram、pliron_ir 上扩展。以下调用为目标接口示意。

- [ ] `program.explain("vmap")` 逐值显示类型、批维和推导原因，例如共享权重与带批维输入做 matmul 后，输出为何保留该批维。
- [ ] `optimized, report = program.optimize_with_report()` 逐阶段报告指令数、常量数、DCE 删除数、CSE 命中、消除的 reshape 和预计峰值存活字节。估计值与实测值分别标注。
- [ ] 可选 SourceInfo 记录文件、行、列和作用域，沿原始算子、线性化、转置、后端降级保留来源链。编译失败时指向构图位置。
- [ ] `program.verify()`、`verify_after("grad")`、`verify_after("vmap")`、`verify_backend("cuda")` 统一检查 SSA、维度、输出类型、区域签名、副作用和变换限制。参考 [JAX check_jaxpr](https://github.com/jax-ml/jax/blob/907b63dcc5/jax/_src/core.py#L3730)。
- [ ] Rust 先返回结构化结果，PyO3 复用同一实现。对错误位置、能力原因和优化统计分别做双端断言。

## 测试矩阵与验证记录

### 系统化算子测试

在 [operation_contracts](../crates/rivet-core/tests/operation_contracts.rs)、[autograd_ir_migration](../crates/rivet-core/tests/autograd_ir_migration.rs)、[autograd_ir_batch](../crates/rivet-core/tests/autograd_ir_batch.rs) 和边界、分支测试基础上，建立统一 OpTestCase。每项记录 OpKind、输入规格、样本、适用变换与容差。按算子域生成合法和非法输入，记录不适用原因。

| 测试 | 比较内容 |
|---|---|
| 抽象推导 | abstract_eval 具体化与 infer 的形状、dtype 和错误 |
| 执行 | eager 与 IR |
| 冻结 | freeze 前后及恢复后 |
| 优化 | 优化前后结果、别名和可观察行为 |
| 编译 | native 与解释器，支持时加入 CUDA |
| JVP | 光滑点的方向有限差分，奇异点用明确约定 |
| VJP | 伴随恒等式与重复输入梯度累积 |
| 批处理 | vmap 与逐 lane 参考执行，包含共享和空批 |
| 符号特化 | 绑定后执行与具体输入重新追踪 |
| 序列化 | portable 往返后的值、签名与区域 |
| 错误 | 非法输入在相同语义条件下被拒绝 |

- [ ] 输入覆盖标量、秩 1/2/高秩、空维、单例维、广播、非连续布局、重复操作数和别名输出。数值覆盖 ±0、次正规数、NaN 和 ±Inf。
- [ ] 组合覆盖 `grad(grad(f))`、`jvp(grad(f))`、`vmap(grad(f))`、`grad(sum(vmap(f)))`、`jit(grad(f))`、`grad(jit(f))`、`vmap(jvp(f))` 和 `grad(checkpoint(f))`。仅对满足输入输出约束的函数比较等价结果。
- [ ] 验证 `transpose(transpose(L))` 与 L 作用相同，以及实数空间的 `⟨Jv,w⟩ = ⟨v,Jᵀw⟩`。对复杂区域组合进一步覆盖 remat、未用残差和已知常量转发。
- [ ] 对照 JAX 的 [Pow 二阶导数](https://github.com/jax-ml/jax/blob/907b63dcc5/tests/lax_autodiff_test.py#L632)、[cond 与 vmap/grad](https://github.com/jax-ml/jax/blob/907b63dcc5/tests/lax_control_flow_test.py#L1662)、[scan 常量转发](https://github.com/jax-ml/jax/blob/907b63dcc5/tests/lax_control_flow_test.py#L2850)和 [cond 重算残差 DCE](https://github.com/jax-ml/jax/blob/907b63dcc5/tests/lax_control_flow_test.py#L3754) 设计回归用例。数值边界以 Rivet 明确的契约为准。

### 本次审查的验证范围

在 Rivet `4de66ad` 上运行过以下定向测试。命令仅列出仓库中保留的测试目标。

```bash
cargo test -j 12 -p rivet-core \
  --test autograd_boundaries \
  --test autograd_branches

cargo test -j 12 -p rivet-core \
  --test operation_contracts \
  --test autograd_ir_migration
```

| 测试目标 | 结果 |
|---|---:|
| autograd_boundaries | 3/3 |
| autograd_branches | 4/4 |
| operation_contracts | 2/2 |
| autograd_ir_migration | 3/3 |
| 合计 | 12/12 |

四组额外观察来自临时 Rust 探测，文件已清理，未计入上述 12 项。现有测试通过仍未覆盖这些问题，需按 P0 条目补入永久回归测试。本次 JAX 对照限于本地源码和测试设计，未运行 JAX 数值对照、CUDA 测试或性能基准。循环调度、内存和编译收益均为待验证的推断。
