对照本地 JAX 源码 `/home/lingyu/ws/gitWS/jax`（`907b63dcc5`）和当前 Rivet（`8b51489`），我认为 **M7 已经解决了 IR 基础设施统一的问题，下一阶段应该重点完善程序变换能力、IR 表达能力和编译优化体系。**

目前 Pliron 的选择可以继续保持。JAX 最值得借鉴的是围绕 Jaxpr 建立的 tracing、partial evaluation、自动微分、批处理和控制流变换机制。

我还通过实际运行 Rivet 复现了两个具体问题，分别涉及 `vmap` 分支语义和编译缓存。

---

# 一、当前 Rivet 与 JAX 的架构对比

| 能力 | JAX | 当前 Rivet | 完善优先级 |
|---|---|---|---|
| IR 基础设施 | Jaxpr | Pliron SSA | 已完成 |
| 高层张量 IR | Jaxpr Primitive | Tensor Dialect | 持续完善 |
| 类型系统 | AbstractValue、ShapedArray | TensorSpec、TensorType | P0 |
| 自动微分 | Direct Linearization | Pliron Linear Dialect | 已具备 |
| 转置 | Transpose Rules | Pliron Transpose | 已具备 |
| 高阶求导 | 可组合程序变换 | 已支持 | P1 |
| 符号零 | Zero、SymbolicZero | 部分支持 | P1 |
| Partial Evaluation | 完整程序切分 | 常量特化为主 | **P0** |
| Activity Analysis | 输入输出活动性传播 | 已有基础实现 | P1 |
| Batching | Primitive Batching Rules | 集中式匹配 | P0 |
| 控制流 | 原生 scan、while、cond | 部分区域化、循环展开 | **P0** |
| 多结果操作 | 原生支持 | 主要为单结果操作 | **P0** |
| Effect System | 显式效果分类 | ProgramEffect | P0 |
| Rematerialization | 可配置保存策略 | checkpoint | P1 |
| Shape Polymorphism | 符号形状及导出支持 | 静态 Shape | P1 |
| 编译缓存 | Tracing、Transform、Executable 等 | JIT、Executable | P0 |
| 编译优化 | Jaxpr Pass + XLA | 基础 CSE、DCE、常量折叠 | P1 |
| 分布式语义 | Sharding、Mesh、Collectives | CUDA Mesh 基础支持 | P2 |
| 外部编译后端 | StableHLO、PJRT | Native、CUDA | P1 |
| 动态执行 | 多层 Trace | Eager Tape + Pliron | 已具备 |

当前最明显的差距集中在五个方面：

1. Partial Evaluation。
2. 结构化控制流。
3. 多结果操作与抽象类型系统。
4. Primitive 变换规则组织。
5. 编译缓存与程序优化。

---

# 二、首先修复目前已经存在的问题

## 2.1 `vmap` 的控制流语义存在问题

**已修复。** 共享标量选择器保留惰性分支，示例返回 `[1., 4.]`。映射选择器仍执行各分支并按批次选择结果。回归测试覆盖循环异常、状态提交与回滚、随机策略、NaN、奇异导数和嵌套映射。以下为修复前的复现记录与设计建议。

**优先级：P0**

相关实现：

- [batch.rs](crates/rivet-core/src/ir/batch.rs)
- [branch.rs](crates/rivet-core/src/ir/branch.rs)
- JAX `jax/_src/lax/control_flow/conditionals.py:473`

当前 Rivet 在分支的任意操作数被映射时，会将选择器和其他操作数一起扩展到批量维度。

这会导致共享标量选择器变成批量选择器，进而执行所有分支。

我实际运行了以下程序：

```python
from rivet import Tensor
from rivet.autograd import make_ir, cond, while_loop

def f(pred, x):
    return cond(
        pred,
        lambda y: y.square(),
        lambda y: while_loop(
            lambda z: z.lt_scalar(8),
            lambda z: z * 2,
            y,
            max_steps=1,
        ),
        x,
    )

t = Tensor(1.0, dtype="float64")
p = make_ir(f, t, t)

print(p(t, t).item())

batched = p.vmap(2, (None, 0))
print(batched(t, Tensor([1., 2.], dtype="float64")))
```

实际结果：

```text
1.0
ValueError: loop: loop exceeded max_steps
```

按共享选择器的语义，正确结果应当是：

```text
[1., 4.]
```

未选中的分支触发了循环检查。

### JAX 的做法

JAX 的 `_cond_batching_rule` 明确区分两种情况。

| 选择器 | 数据 | 处理方式 |
|---|---|---|
| 未映射 | 已映射 | 保留 cond，只执行选中的批量分支 |
| 已映射 | 已映射 | 转换为批量选择 |
| 已映射 | 未映射 | 按需广播操作数 |
| 未映射 | 未映射 | 保留原操作 |

建议 Rivet 将分支批处理接口改为类似：

```rust
pub struct BatchedValue {
    pub value: ValueId,
    pub axis: Option<usize>,
}

pub struct BranchBatching {
    pub selector_axis: Option<usize>,
    pub operand_axes: Vec<Option<usize>>,
    pub result_axes: Vec<Option<usize>>,
}
```

同时增加显式的批量分支效果检查，尤其是：

- 未选中分支中的异常。
- 随机操作。
- 状态更新。
- 未选中分支产生的 NaN。
- 未选中分支的奇异导数。

这是一个应该在继续扩展 IR 之前修复的正确性问题。

---

## 2.2 编译缓存包含了不必要的来源信息

**已修复。** `FrozenProgram.fingerprint` 和后端注册表使用相同的语义键，递归比较各区域的计算定义，排除来源编号和槽位分配信息。下例经过 CSE 后仍可查看各自的来源编号，两个程序共享一个 Native 缓存条目。以下为修复前的复现记录与设计建议。

**优先级：P0**

相关文件：

- [rivet-core/src/ir/portable/plan.rs](../crates/rivet-core/src/ir/portable/plan.rs)
- [backend.rs](crates/rivet-core/src/ir/backend.rs)
- [frozen.rs](crates/rivet-core/src/ir/staging/frozen.rs)
- JAX `jax/_src/cache_key.py:258`

当前 `Step` 直接派生 `Hash` 和 `Eq`。

```rust
pub struct Step {
    pub op: Op,
    pub args: Vec<usize>,
    pub result: TensorType,
    pub source: usize,
    pub destination: Option<usize>,
    pub release: Vec<usize>,
}
```

其中 `source` 属于诊断信息。

我实际验证了下面两个程序：

```python
def a(x):
    return x.square().sin()

def b(x):
    y = x.square()
    z = x.square()
    return z.sin()
```

经过 CSE 后，二者具有相同的计算结构。

实际结果：

| 项目 | 程序 a | 程序 b |
|---|---:|---:|
| 来源编号 | `[0, 1]` | `[0, 2]` |
| 计算结果 | 0.84147098 | 0.84147098 |
| fingerprint | 8547064135772545252 | 7792890330561790691 |

注册表最终产生了两个 Native 缓存条目。

### JAX 的做法

JAX 的 `cache_key.py` 支持在计算摘要前规范化 IR，并根据配置排除调试元数据。

建议为 Rivet 独立定义规范化语义摘要。

```rust
pub struct SemanticKey {
    pub version: u32,
    pub inputs: Vec<ValueType>,
    pub outputs: Vec<ValueType>,
    pub operations: Vec<CanonicalOp>,
    pub constants: Vec<ConstantDigest>,
}
```

以下信息不应参与普通计算语义摘要：

- Pliron Arena 地址。
- SSA 原始编号。
- SourceIndex。
- 调试名称。
- 执行槽编号。
- 临时内存释放位置。
- Python 参数名称。

以下信息必须保留：

- 操作类型和参数。
- dtype、shape。
- 常量位模式。
- 计算依赖。
- 输出顺序与重复输出。
- 随机 key。
- 效果顺序。
- 自定义规则版本。

建议区分：

```text
SemanticHash
    ↓
TransformationKey
    ↓
CompilationKey
    ↓
ExecutableKey
```

---

# 三、实现真正的 Partial Evaluation

**已实现当前 SSA 块的程序切分。** Rust 和 Python 的 `partial_eval` 支持保存与重算、残差转发、重复输出及输入直通。常量特化复用已知值分析，DCE 复用依赖分析，直接线性化复用残差签名校验。分支和 checkpoint 等区域整体留在运行阶段。参见[双端使用示例](autograd/partial-eval.md)。

参考 JAX：

```text
jax/_src/interpreters/partial_eval.py
    partial_eval_jaxpr_nounits
    partial_eval_jaxpr_custom
    partial_eval_jaxpr_stateful
    dce_jaxpr
    trace_to_jaxpr_dynamic

jax/_src/interpreters/ad.py
    linearize_jaxpr
    _linearize_jaxpr
```

当前 Rivet 已经具有：

- [optimize.rs](crates/rivet-core/src/ir/optimize.rs) 中的 `specialize`。
- 常量折叠。
- 活动性分析。
- 残差提取。
- 死代码消除。

这些能力可以进一步统一成通用程序切分机制。

## 3.1 JAX 的核心思想

假设：

```python
def f(x, w):
    a = sin(x)
    b = exp(w)
    return a * b
```

当 `w` 已知、`x` 未知时，可以切分为两个程序：

```text
Known Program

    b = exp(w)
    return b
```

```text
Unknown Program

    a = sin(x)
    y = a * b
    return y
```

其中 `b` 是两个程序之间的 residual。

这个过程可以推广到：

- 自动微分。
- 常量特化。
- checkpoint。
- 循环优化。
- 编译训练步骤。
- 模型参数预处理。
- 自定义求导规则。

## 3.2 建议新增的数据结构

```rust
pub enum PartialValue {
    Known(ValueId),
    Unknown(ValueType),
}

pub struct PartialEvalResult {
    pub known: FrozenProgram,
    pub unknown: FrozenProgram,
    pub residuals: ResidualSchema,
    pub output_mapping: Vec<OutputMapping>,
}

pub enum OutputMapping {
    Known(usize),
    Unknown(usize),
    ForwardedInput(usize),
}
```

增加统一入口：

```rust
pub fn partial_eval(
    program: &VerifiedFunction,
    known_inputs: &[bool],
    policy: &PartialEvalPolicy,
) -> Result<PartialEvalResult>;
```

这里的已知输入可以只是另一阶段的 SSA 值，无需提前持有实际 Tensor。

## 3.3 统一现有变换

```text
                Verified Tensor IR
                        │
                Partial Evaluation
               ┌────────┴────────┐
               │                 │
         Known Program     Unknown Program
               │                 │
               └── Residuals ────┘
```

| 功能 | 使用的切分策略 |
|---|---|
| specialize | 静态输入与动态输入 |
| linearize | primal 与 tangent |
| vjp | 前向程序与反向程序 |
| remat | 保存与重新计算 |
| jit | 编译期与执行期 |
| scan | 循环不变量与循环内部变量 |

建议保留当前 Direct Linearization，使用 Partial Evaluation 统一其外围的程序切分、残差和优化机制。

---

# 四、将循环提升为真正的 IR Operation

**已实现 CPU 结构化循环。** Rust 和 Python 的追踪路径使用 `rivet.while`、`rivet.for`、`rivet.scan` 和 `rivet.yield`。扫描的两个结果共享一个循环体。JVP 沿实际路径传播切向量，VJP 重算并记录单步残差，反向遍历时累积余切。CPU 原生后端编译各区域，由 Rust 控制迭代。无界 while 使用动态残差栈，调用者须保证终止。Rust 静态区间使用 `Expr::fori_loop` 获取符号索引，原有接收 `isize` 的接口保留展开语义。CUDA 和动态循环的高阶 IR 微分尚未支持。参见[控制流接口](autograd/control.md#循环)和[回归测试](../tests/autograd/compiler/test_autograd_loop_regions.py)。

按 4.1 的示例复测，`max_steps` 为 1、4、16、64 和 1,000,000 时，主程序均为 1 条指令，梯度程序均为 3 条指令。以下保留改动前的测量与设计背景。

**优先级：P0**

相关实现：

- [loops.rs](../crates/rivet-core/src/ir/loops.rs)
- [scan.rs](../crates/rivet-core/src/autograd/scan.rs)
- [regions.rs](../crates/rivet-core/src/ir/portable/regions.rs)

改动前，`while_loop` 和 `dynamic_fori_loop` 会根据 `max_steps` 展开多个条件区域。

例如：

```rust
for _ in 0..max_steps {
    let pred = condition.replay(args)?;
    carry = pred.cond(body, &identity, args)?;
}
```

## 4.1 实际测量

我使用当前 Rivet 对下面的循环进行追踪：

```python
def f(x):
    return while_loop(
        lambda a: a.lt_scalar(8),
        lambda a: 2 * a,
        x,
        max_steps=n,
    )
```

测量结果：

| max_steps | 主值指令数 | 梯度指令数 | IR 文本大小 |
|---:|---:|---:|---:|
| 1 | 6 | 9 | 1,856 B |
| 4 | 15 | 24 | 5,299 B |
| 16 | 51 | 84 | 19,145 B |
| 64 | 195 | 324 | 75,238 B |

图规模随循环上限线性增长。

这会直接影响：

- IR 构造时间。
- 自动微分时间。
- 编译时间。
- 编译器内存占用。
- 缓存大小。
- 长序列模型训练。

改动前，Native 和 CUDA 会拒绝部分动态控制流操作。

## 4.2 JAX 的做法

参考：

```text
jax/_src/lax/control_flow/loops.py

_scan_linearize
_scan_partial_eval
_scan_transpose_fancy
_scan_batching_rule
_while_loop_batching_rule

scan_p
while_p
```

JAX 将循环体作为独立 Jaxpr，保留在循环原语内部。

建议 Rivet 增加：

```text
rivet.scan
rivet.while
rivet.for
rivet.yield
```

示意 IR：

```mlir
%carry, %ys = rivet.scan %init, %xs {
    ^body(%carry, %x):
        %next = rivet.add %carry, %x
        %y = rivet.sin %next
        rivet.yield %next, %y
} {
    length = 1024,
    reverse = false,
    unroll = 1
}
```

这样即使循环长度为 1024，也只需要保存一份循环体。

## 4.3 循环自动微分

对于 scan：

```text
Forward Scan
    保存必要 residuals
        ↓
Reverse Scan
    反向遍历 residuals
    累积 carry cotangent
```

对于动态 while，应当区分：

| 循环类型 | JVP | VJP |
|---|---|---|
| 静态 for | 支持 | 支持 |
| scan | 支持 | 支持 |
| 有界 while | 支持 | 可保存或重算 |
| 无界动态 while | 支持 | 需要动态 Tape 或显式策略 |

JAX 自身对一般动态 `while_loop` 的反向微分也有限制。

Rivet 当前已经具备有界循环反向传播能力，这项能力值得保留，并通过结构化循环消除展开成本。

---

# 五、支持真正的多结果 Operation

**已实现多结果与零结果冻结契约。** `FrozenOp` 记录操作数和全部结果 ID，`ValueInfo` 记录类型和生产者，物理槽位单独分配。`scan` 直接创建双结果操作，`rivet.call` 支持任意数量的结果，包括只执行效果的零结果调用。Rust 与 Python 均提供 `FrozenBuilder`、`operations` 和 `values`。参见[接口与示例](autograd/ir.md#多结果操作)、[Rust 回归测试](../crates/rivet-core/tests/autograd_multi_result.rs)及 [Python 回归测试](../tests/autograd/compiler/test_multi_result.py)。下表列举应用场景，具体算子的实现范围以各自接口为准。

以下保留改动前的设计背景。

当前 Tensor Dialect 大量使用：

```rust
OneResultInterface
```

当前程序可以返回多个 Tensor，但单个操作主要产生一个结果。

JAX 的 `JaxprEqn` 原生具有：

```python
invars
outvars
primitive
params
effects
source_info
```

其中 `outvars` 可以包含多个变量。

## 5.1 为什么深度学习框架需要多结果操作

| Operation | 结果 |
|---|---|
| max | values、indices |
| topk | values、indices |
| batch_norm | output、mean、variance |
| dropout | output、mask |
| svd | U、S、V |
| qr | Q、R |
| scan | carry、outputs |
| attention | output、logsumexp |
| convolution_backward | dx、dw、db |

以 BatchNorm 为例：

```mlir
%y, %mean, %rstd = rivet.batch_norm %x, %weight, %bias
```

一次计算可以产生多个结果，供前向和反向程序共同使用。

## 5.2 建议修改冻结契约

当前：

```rust
pub struct Step {
    pub op: Op,
    pub args: Vec<usize>,
    pub result: TensorType,
}
```

建议逐步改成：

```rust
pub struct FrozenOp {
    pub op: Op,
    pub operands: SmallVec<[ValueId; 4]>,
    pub results: SmallVec<[ValueId; 2]>,
}
```

```rust
pub struct ValueInfo {
    pub ty: ValueType,
    pub producer: Producer,
}

pub enum Producer {
    Argument(usize),
    Operation {
        operation: OpId,
        result: usize,
    },
}
```

这里的 ValueId 用于冻结后的不可变引用，构造和改写仍交由 Pliron 管理。

同时支持零结果操作，为 Effect Dialect 做准备。

---

# 六、完善抽象类型系统

**已实现抽象值、独立切空间和符号形状特化。** 冻结值表使用 `ValueType`，Pliron 支持 12 种元素类型，CPU 解释器对齐 `Tensor` 的 9 种存储类型。布尔及复数保留为抽象类型。紧凑 JVP/VJP 省略 Float0 张量位置。符号程序可检查形状约束、推断广播、规划槽容量并特化为具体程序。详见[双端示例与限制](autograd/abstract-types.md)、[Rust 测试](../crates/rivet-core/tests/autograd_abstract_types.rs)和 [Python 测试](../tests/autograd/compiler/test_abstract_types.py)。

以下保留改动前的设计背景。

**优先级：P0**

当前 [rivet-core/src/ir/portable/mod.rs](../crates/rivet-core/src/ir/portable/mod.rs) 的基础类型为：

```rust
pub enum Element {
    F32,
    F64,
}

pub struct TensorType {
    pub element: Element,
    pub dims: Vec<usize>,
}
```

这个设计足以支持当前原型，但对于完整神经网络编译还不够。

## 6.1 对照 JAX AbstractValue

参考 `jax/_src/core.py`：

```text
AbstractValue
ShapedArray
Primitive.abstract_eval
```

建议 Rivet 增加统一抽象值类型：

```rust
pub enum ValueType {
    Tensor(TensorType),
    Token(EffectType),
    RandomKey(RandomKeyType),
    Index,
}
```

```rust
pub struct TensorType {
    pub dtype: ElementType,
    pub shape: ShapeExpr,
    pub weak_type: bool,
}
```

第一阶段至少支持：

```rust
pub enum ElementType {
    Bool,

    U8,
    U32,
    I32,
    I64,

    F16,
    BF16,
    F32,
    F64,

    C64,
    C128,
}
```

具体实现要与现有 Tensor dtype 支持范围对齐。

## 6.2 独立的切空间类型

JAX 中一个很重要的设计是，原始值类型与微分类型可以不同。

例如：

```text
Tensor<F32>  → Tensor<F32>
Tensor<I32>  → Float0
Tensor<Bool> → Float0
RandomKey    → NoTangent
```

建议：

```rust
pub enum TangentType {
    Tensor(TensorType),
    Float0(ShapeExpr),
    NoTangent,
}
```

这样可以自然处理：

- 整数索引。
- 分类标签。
- 布尔条件。
- 随机 key。
- 动态循环计数器。
- 混合精度训练。

当前循环计数器使用浮点数表示，还需要额外检查整数精确表示范围。这一问题可以通过引入原生整数类型解决。

## 6.3 动态 Shape

建议后续增加：

```rust
pub enum DimExpr {
    Static(usize),
    Symbol(SymbolId),
    Add(Box<DimExpr>, Box<DimExpr>),
    Mul(Box<DimExpr>, Box<DimExpr>),
}
```

支持例如：

```text
tensor<B x 3 x 32 x 32 x f32>
tensor<B x 1000 x f32>
```

其中 `B` 为符号 Batch Size。

动态形状还需要配套：

- Shape constraints。
- Shape guards。
- 符号广播推断。
- 运行时规格检查。
- 动态内存规划。

建议先实现静态多 dtype，再引入符号 Shape。

---

# 七、完善 Primitive Rule Registry

**已实现统一注册。** 内置操作通过静态规则表分发，扩展通过受检的版本化程序注册。Rust 与 Python 使用 `PrimitiveDefinition` 统一解析、执行和查询，`BackendRegistry` 可独立注册特定定义的后端实现。CI 对照[自动生成的能力矩阵](autograd/primitive-rules.md)检查每种名称和参数个数的代表性签名。详见[注册示例与限制](autograd/primitives.md#统一注册与能力查询)。

以下保留改动前的设计背景。

**优先级：P0**

当前 Rivet 已经有 [registry.rs](../crates/rivet-core/src/ir/registry.rs)，但内置算子的规则仍分散在多个文件中：

```text
primitive.rs
batch.rs
jet.rs
linear/build.rs
linear/fragment.rs
linear/nonlinear.rs
staging.rs
staging/frozen.rs
codegen.rs
cuda/emit.rs
```

新增一个算子通常需要修改多个位置。

JAX 通过不同规则表组织变换能力：

```python
primitive_jvps
primitive_transposes
primitive_linearizations
primitive_batchers
```

以及：

```python
primitive.def_impl(...)
primitive.def_abstract_eval(...)
```

## 7.1 建议按能力定义接口

```rust
pub trait AbstractEval {
    fn infer(
        &self,
        inputs: &[AbstractValue],
    ) -> Result<Vec<AbstractValue>>;
}

pub trait LinearizeRule {
    fn linearize(
        &self,
        ctx: &mut LinearizeContext,
    ) -> Result<LinearizedResults>;
}

pub trait BatchingRule {
    fn batch(
        &self,
        ctx: &mut BatchContext,
    ) -> Result<BatchedResults>;
}

pub trait PartialEvalRule {
    fn partial_eval(
        &self,
        ctx: &mut PartialEvalContext,
    ) -> Result<PartialEvalResults>;
}
```

整合成：

```rust
pub struct PrimitiveDefinition {
    pub id: PrimitiveId,
    pub name: &'static str,
    pub version: u32,

    pub abstract_eval: AbstractEvalFn,
    pub linearize: Option<LinearizeFn>,
    pub batching: Option<BatchingFn>,
    pub partial_eval: Option<PartialEvalFn>,
    pub effects: EffectFn,
}
```

后端 lowering 规则由各自后端独立注册。

```rust
registry.register_primitive(Matmul);

native.register_lowering(Matmul, native_matmul);
cuda.register_lowering(Matmul, cuda_matmul);
stablehlo.register_lowering(Matmul, hlo_dot_general);
```

Rust 内置算子仍可使用静态分发和宏生成规则表，避免在 Tensor 热路径引入额外动态分发。

## 7.2 建立算子能力矩阵

建议自动生成：

| Primitive | Infer | JVP | VJP | vmap | jet | Native | CUDA |
|---|---|---|---|---|---|---|---|
| add | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| matmul | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| scan | 待完善 | 待完善 | 待完善 | 待完善 | — | — | — |
| conv | 待建立原生 IR | | | | | | |

每增加一个 Primitive，CI 自动验证其规则覆盖情况和明确声明的限制。

---

# 八、完善线性化与残差优化

**已实现。** 线性化与部分求值公开残差来源、使用位置和字节数。线性映射支持符号零与活动方向特化。Rust 和 Python 可选择五种自动重算策略，CPU 与 CUDA 使用相同的系数规划。预算按额外保留的激活计算，成本为静态估算。参见[接口、示例与限制](autograd/residuals.md)、[Rust 测试](../crates/rivet-core/tests/autograd_residuals.rs)和 [Python 测试](../tests/autograd/compiler/test_residuals.py)。

以下保留原设计背景。相关模块包括：

- [Direct Linearization](../crates/rivet-core/src/ir/linear/build.rs)
- [Linear Dialect](../crates/rivet-core/src/ir/portable/linear/mod.rs)
- [FrozenLinear](../crates/rivet-core/src/ir/portable/linear/frozen.rs)
- [Transpose](../crates/rivet-core/src/ir/portable/linear/transform.rs)

这个架构方向可以保留。

下一步重点是减少线性化和反向程序的计算及存储成本。

## 8.1 引入 ResidualSchema

建议明确表达残差来源：

```rust
pub enum ResidualSource {
    Input(usize),
    Output(usize),
    Intermediate(ValueId),
    Constant(ConstantId),
    Recomputed(RegionId),
}
```

```rust
pub struct ResidualInfo {
    pub source: ResidualSource,
    pub ty: ValueType,
    pub bytes: usize,
    pub consumers: Vec<OpId>,
}
```

例如：

```python
def f(x):
    a = x * x
    b = exp(a)
    return b
```

反向所需系数包括 `x` 和 `b`。

其中：

- `x` 可以引用输入。
- `b` 可以引用输出。
- `a` 可以在不需要时释放。

这里可以借鉴 JAX `linearize_jaxpr` 中的输入非零标记和 residual forwarding。

## 8.2 保留符号零直到最终执行

参考：

```text
jax/_src/ad_util.py
    Zero
    SymbolicZero
```

当前 Rivet 已经使用 `Option<TangentId>` 表达部分无活动方向。

建议进一步统一：

```rust
pub enum Tangent<V> {
    NoTangent,
    Zero(TangentType),
    Value(V),
}
```

尤其需要避免：

```text
zeros_like(large_tensor)
    ↓
matmul
    ↓
zero_output
```

在证明线性映射的输入为符号零时，可以直接传播零结果。这里需要明确处理 NaN、Inf 和浮点语义。

## 8.3 增加自动重算策略

参考 JAX `jax/_src/ad_checkpoint.py`：

```text
everything_saveable
nothing_saveable
dots_saveable
dots_with_no_batch_dims_saveable
```

建议 Rivet 增加：

```rust
pub enum RematPolicy {
    SaveAll,
    RecomputeAll,
    SaveMatmul,
    SaveExpensiveOps,
    MemoryBudget(usize),
}
```

长期可以支持：

```rust
pub struct RematCost {
    pub compute_flops: u64,
    pub saved_bytes: usize,
    pub transfer_bytes: usize,
}
```

让编译器在保存激活与重新计算之间进行成本选择。

这对于后续 ResNet、Transformer 训练显存优化非常有价值。

---

# 九、建立真正的 Effect System

**优先级：P0**

当前 [effects.rs](crates/rivet-core/src/ir/effects.rs) 已经具备：

- 效果路径。
- RandomKey。
- batch_rank。
- checkpoint 标记。
- 循环检查。

目前仍以效果枚举和遍历为主。

JAX 参考：

```text
jax/_src/effects.py
    Effect
    EffectTypeSet
    ordered_effects
    remat_allowed_effects
```

建议将效果分为：

```rust
pub enum Effect {
    Random,
    Check,
    StateRead(ResourceId),
    StateWrite(ResourceId),
    HostCallback,
    Communication,
}
```

同时声明变换合法性。

| 效果 | 可消除 | 可重排 | 可重算 | 可 vmap |
|---|---|---|---|---|
| Pure | 是 | 是 | 是 | 是 |
| 显式 key 随机 | 按语义 | 有条件 | 是 | 按随机策略 |
| Runtime Check | 否 | 有条件 | 有条件 | 需要规则 |
| StateWrite | 否 | 否 | 否 | 需要规则 |
| HostCallback | 默认否 | 默认否 | 默认否 | 需要规则 |
| Collective | 有条件 | 有条件 | 有条件 | 需要规则 |

对于显式 key 的函数式随机操作，还应区分其确定性计算语义与 `vmap` 随机策略要求。

进一步引入 Token：

```mlir
%token1 = effect.write %token0, %state, %value
%token2 = effect.check %token1, %predicate
```

这样 CSE、DCE、remat 和 batching 可以统一查询效果合法性。

---

# 十、完善编译 Pass Pipeline

当前 Rivet 已使用 Pliron Pass 基础设施完成部分 CSE，其他优化仍主要由 core 中的程序遍历实现。

建议建立完整的 Pipeline。

```text
Trace
  ↓
Verify
  ↓
Abstract Evaluation
  ↓
Functionalization
  ↓
Effect Analysis
  ↓
Partial Evaluation
  ↓
Canonicalization
  ↓
CSE / DCE
  ↓
用户选择的 AD / vmap / remat
  ↓
Residual Optimization
  ↓
Canonicalization
  ↓
CSE / DCE
  ↓
Backend Legalization
  ↓
Fusion
  ↓
Memory Planning
  ↓
Code Generation
```

需要保持用户程序变换的组合顺序。

## 10.1 建议增加的 Pass

| Pass | 优先级 | 作用 |
|---|---|---|
| VerifyPass | P0 | 统一结构与类型验证 |
| ShapeInferencePass | P0 | 抽象规格传播 |
| EffectAnalysisPass | P0 | 效果合法性 |
| PartialEvaluationPass | P0 | 程序切分 |
| ActivityAnalysisPass | P0 | 微分活动性 |
| ResidualPruningPass | P0 | 清理无用残差 |
| CanonicalizationPass | P1 | 规范化 |
| CommonSubexpressionPass | P1 | 扩展纯操作去重 |
| DeadCodeEliminationPass | P1 | 区域及多结果裁剪 |
| LoopInvariantCodeMotion | P1 | 循环不变量提取 |
| AlgebraicSimplification | P1 | 代数化简 |
| LayoutPropagation | P1 | 布局传播 |
| FusionPass | P1 | 算子融合 |
| MemoryPlanningPass | P1 | 内存复用 |
| BufferDonationPass | P1 | 输入缓冲区复用 |

同时建立分析缓存：

```rust
pub enum AnalysisKind {
    Shape,
    Effects,
    Activity,
    Liveness,
    Alias,
    Cost,
    Layout,
    Residual,
}
```

避免每个 Pass 重复遍历整个程序。

---

# 十一、减少 IR 构造、冻结和恢复的成本

这是我检查 M7 实现后发现的另一个重要优化方向。

当前存在多次：

```text
Pliron Function
    ↓
definitions()
    ↓
FrozenBlock
    ↓
freeze()
    ↓
ExecutionPlan
    ↓
thaw()
    ↓
Pliron Function
```

例如：

- [plan.rs](../crates/rivet-core/src/ir/portable/plan.rs) 中的 `Function::bind`。
- [staging/frozen.rs](crates/rivet-core/src/ir/staging/frozen.rs) 中的 `lower`。
- [linear/transpose.rs](crates/rivet-core/src/ir/linear/transpose.rs) 中的线性程序恢复。
- [linear/frozen.rs](../crates/rivet-core/src/ir/portable/linear/frozen.rs) 中的 `thaw`。

目前 `FrozenProgram::lower` 会分别读取 definitions、执行绑定并生成槽位计划，其中存在重复遍历。

建议在一次冻结过程中生成共享结果：

```rust
pub struct FrozenModule {
    pub signature: ProgramSignature,
    pub definitions: Arc<[FrozenOp]>,
    pub values: Arc<[ValueInfo]>,
    pub constants: Arc<ConstantPool>,
    pub effects: EffectSummary,
    pub semantic_hash: SemanticHash,
}
```

执行计划独立派生：

```rust
pub struct ExecutionPlan {
    pub schedule: Arc<[ScheduledOp]>,
    pub slots: SlotLayout,
    pub memory: MemoryPlan,
}
```

目标是：

- 一次遍历生成冻结定义与使用信息。
- 同一 Context 内连续运行多个 Pass。
- 仅在跨线程、缓存和执行边界冻结。
- 减少重复的 `thaw → transform → freeze`。
- 避免大常量和嵌套区域的重复复制。

M7 已有的 11 ns 冻结基准主要衡量无捕获快照复用。还需要补充冷构造、完整冻结、线性化和转置的性能基准。

---

# 十二、增加高层神经网络 Primitive

从 Rivet 最初的 ResNet 训练目标来看，这项工作的实际价值非常高。

JAX 在高层 IR 保留了大量可供后端识别的计算语义。

建议 Rivet 优先增加：

| 高层 Primitive | 目标后端 |
|---|---|
| dot_general | BLAS、cuBLAS、StableHLO |
| conv_general | CPU 卷积、cuDNN |
| reduce_window | Pooling |
| batch_norm_training | cuDNN、融合 Kernel |
| batch_norm_inference | CPU、CUDA |
| layer_norm | 融合 Kernel |
| softmax | 融合 Kernel |
| log_softmax | 融合 Kernel |
| cross_entropy | 融合 Kernel |
| gather | CPU、CUDA |
| scatter | CPU、CUDA |
| scaled_dot_product_attention | Flash Attention、其他实现 |

尤其应该增加：

```text
rivet.conv
rivet.conv_backward_input
rivet.conv_backward_weight
```

当前已有的卷积、矩阵和神经网络实现可以作为执行基础。需要进一步保留高层操作身份，让后端可以直接识别并选择优化内核。

例如：

```mlir
%y = rivet.conv %x, %w {
    stride = [1, 1],
    padding = [1, 1],
    dilation = [1, 1],
    groups = 1
}
```

经过 AD 后：

```mlir
%dx = rivet.conv_backward_input %dy, %w
%dw = rivet.conv_backward_weight %dy, %x
```

最终可以由 CUDA 后端选择 cuDNN。

这比过早将卷积展开为大量基础张量操作更有利于后续优化。

---

# 十三、建议进一步调整模块组织

在现有 workspace 基础上，我建议先完善以下结构：

```text
crates/
├── rivet-core/src/ir/
│   └── portable/
│       ├── dialect/
│       │   ├── tensor/
│       │   ├── linear/
│       │   ├── shape/
│       │   ├── control_flow/
│       │   └── effect/
│       ├── types/
│       ├── analysis/
│       ├── passes/
│       ├── transform/
│       │   ├── ad/
│       │   ├── batching/
│       │   ├── partial_eval/
│       │   └── remat/
│       └── frozen/
│
├── rivet-core/
│   └── src/
│       ├── tensor/
│       ├── autograd/
│       └── ir/
│           ├── staging/
│           ├── bindings/
│           └── interpreter/
│
├── rivet-compiler/
│   └── src/
│       ├── backend/
│       ├── cache/
│       ├── pipeline/
│       ├── legalization/
│       └── memory/
│
├── rivet-backend-native/
├── rivet-backend-cuda/
└── rivet-backend-stablehlo/
```

### 职责划分

| Crate | 职责 |
|---|---|
| `rivet_core::ir::portable` | 类型、方言、SSA、程序分析和变换 |
| `rivet-core` | Tensor、Eager、Tracing、运行时绑定 |
| `rivet-compiler` | 编译调度、缓存、优化 Pipeline |
| `rivet-backend-native` | Native CPU 代码生成 |
| `rivet-backend-cuda` | CUDA 代码生成 |
| `rivet-backend-stablehlo` | StableHLO 导出 |

当前仍有不少程序变换依赖 `rivet-core::TensorSpec`、`Primitive` 和运行时对象。建议先逐步将纯计算语义下沉到 `rivet_core::ir::portable`，接口稳定后再拆分编译器及后端 crate。

---

# 十四、建议 M7 之后的实际开发路线

我建议将原来的 M8 外部后端计划进一步细分。

| 阶段 | 优先级 | 工作内容 |
|---|---|---|
| **M8 语义正确性** | P0 | 修复 vmap 分支、效果传播、规范化摘要、缓存身份 |
| **M9 IR 类型系统** | P0 | 多结果操作、Bool、整数、F16、BF16、切空间类型 |
| **M10 Primitive 体系** | P0 | AbstractEval、变换规则注册、能力矩阵 |
| **M11 Partial Evaluation** | P0 | Known/Unknown 切分、残差转发、活动性分析 |
| **M12 结构化控制流** | P0 | scan、while、for、原生循环微分与批处理 |
| **M13 Effect System** | P0 | Effect Token、随机、状态、检查与重放契约 |
| **M14 AD 优化** | P1 | 符号零、残差消除、自动 remat、变换缓存 |
| **M15 Compiler Pipeline** | P1 | Pass Manager、Analysis Manager、规范化及内存规划 |
| **M16 高层 NN IR** | P1 | Conv、BatchNorm、Pooling、Attention 等 |
| **M17 编译器拆分** | P1 | 独立 compiler、Native、CUDA 后端 |
| **M18 StableHLO** | P1 | StableHLO Exporter、OpenXLA/PJRT |
| **M19 动态 Shape** | P1 | 符号维度、约束求解、动态特化 |
| **M20 分布式计算** | P2 | Sharding、Mesh、Collective、SPMD |

---

# 十五、重点参考的 JAX 源码

基于本地 `/home/lingyu/ws/gitWS/jax/jax/_src/`：

| JAX 文件 | 建议重点研究 |
|---|---|
| `core.py` | Jaxpr、Primitive、AbstractValue、IR 验证 |
| `interpreters/ad.py` | Direct Linearization、Transpose |
| `interpreters/partial_eval.py` | **程序切分、残差分析、DCE** |
| `interpreters/batching.py` | vmap 和批处理规则 |
| `interpreters/mlir.py` | MLIR Lowering |
| `lax/control_flow/loops.py` | scan、while、循环微分 |
| `lax/control_flow/conditionals.py` | cond、switch、批处理 |
| `ad_checkpoint.py` | 自动重算和保存策略 |
| `ad_util.py` | 符号零 |
| `effects.py` | Effect System |
| `cache_key.py` | 编译缓存摘要 |
| `compiler.py` | 编译调度和缓存 |

本次分析以 JAX 源码为依据，实际运行验证的是 Rivet，未进行 JAX 与 Rivet 的同机性能横向测试。

---

# 最终建议

当前 Rivet 已经具备了比较完整的可微分编译器基础。

接下来我最建议优先完成四件事：

1. **修复当前 `vmap` 分支语义和缓存身份问题。**
2. **实现多结果 Operation 和完整的抽象类型系统。**
3. **实现 JAX 风格的 Partial Evaluation。**
4. **将 scan、while、for 提升为原生结构化 IR。**

其中 Partial Evaluation 是整个下一阶段的核心。它会直接影响自动微分、残差管理、重算、JIT 特化、循环优化以及后续模型训练编译。

完成这些基础工作后，再接入 StableHLO 和 OpenXLA，后端就可以获得语义完整、可优化、已经完成程序变换的张量 IR。
