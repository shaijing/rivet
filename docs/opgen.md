# Rivet 算子统一注册与自动生成：Rust 宏方案

**状态：部分实现。** Core 已使用 `macro_rules!` 实现每个原语独立定义、显式清单与静态规则表。下文的过程宏和导出工具仍是设计提案。 本文替代原有的 YAML 主导方案。以 Rust DSL 为内置算子的唯一事实来源，过程宏负责解析、验证和生成，声明式回调宏负责跨 crate 传递声明，元数据导出工具只负责非 Rust 产物。

现有能力见[算子矩阵](autograd/operation-catalog.md)、[规则矩阵](autograd/primitive-rules.md)和[注册表文档](autograd/primitives.md)。现有算子的数值正确性、签名审计、性能及 GPU 验证见 [opstodo.md](opstodo.md)。

## 1. 基线与目标

以 `a331075` 为迁移基线：350 个规范算子，包括 50 个 Primitive、39 个 Composite、24 个 IrOnly、237 个 RuntimeOnly。当前已经统一算子身份，但新增 Primitive 仍可能需要修改二十多个位置。

| 现有入口 | 当前职责 | 目标 |
|---|---|---|
| `rivet-core/src/ops/catalog.rs` | `staged_operations!`、方言和分解 | 领域声明分片 |
| `rivet-core/src/ops/device.rs` | `device_operations!`、设备入口及别名 | 从调用形式生成，保持设备顺序 |
| `rivet-core/src/ops/semantics.rs` | 属性、形状、类型和内存语义 | 数据归入 DSL，查询算法保留在 Rust |
| `rivet-core/src/ops/definitions.rs` | `PrimitiveRule`、`PrimitiveDef`、`define_primitives!`、`BUILTINS` | 从规则模板和覆盖项生成 |
| `rivet-core/src/ir/registry/rules.rs` | 方言绑定和规则族映射 | 保留编译期完整性检查 |
| `rivet-core/src/ir/primitive.rs` | 枚举、推导和执行 | 生成结构与分发，保留算法 |
| `rivet-core/src/ir/portable/dialect.rs` | Pliron 操作与属性编解码 | 生成普通表示，特殊表示引用 Codec |
| `rivet-python/src/autograd/ir/` | PyO3 参数解析和调用 | 从公开签名生成常规模板 |
| `src/rivet/autograd.pyi` | Python 类型声明 | 从公开元数据导出 |

目标是**同一个事实只声明一次**。新增标准算子时只增加规范、缺失的手写算法及独立数值测试。编译 Rust 不需要预先执行生成脚本，不读取 YAML，不在运行时扫描或注册内置算子。保留现有公开 API、动态扩展、Linear IR、专用 Kernel 和静态分发。

非目标：照搬整个 PyTorch Dispatcher、用宏实现所有数学算法、为所有调用强制增加 inplace/out 变体，或把所有 RuntimeOnly 操作变成 Primitive。

## 2. 参考与选型

### PyTorch：借鉴统一规范，不复制文件格式

本地参考 `/home/lingyu/ws/gitWS/pytorch`：

- `aten/src/ATen/native/native_functions.yaml`：`add.Tensor` 与 `add_.Tensor` 区分签名、变体、别名、写入关系和设备分发。
- `aten/src/ATen/native/tags.yaml`：集中定义标签。
- `tools/autograd/derivatives.yaml`、`tools/autograd/gen_autograd.py`：求导声明与实现分离。
- `torchgen/gen.py`、`torchgen/model.py`、`torchgen/api/`、`torchgen/dest/`：统一模型经解析、规范化和校验后生成不同消费者的接口。

Rivet 复用这个流程，但直接解析 Rust Token，避免 YAML 与 Rust 两套标识符、额外构建步骤和大批生成源码同步。YAML、JSON 只作为可选导出格式。

### JAX：Primitive 身份和解释规则分离

本地参考 `/home/lingyu/ws/gitWS/jax/jax/_src`：`core.py`、`lax/utils.py`、`lax/lax.py` 和 `interpreters/{ad,batching,mlir,partial_eval}.py`。例如 `add_p` 分别绑定 JVP、transpose 和 lowering。

Rivet 用静态规则表表达这种分离，不用运行时 Python 字典。普通算子通过一次线性化得到 JVP，再转置已验证的线性程序得到 VJP，不重复维护两套导数公式。

### 为什么组合使用两类宏

| 技术 | 适用范围 | 限制 |
|---|---|---|
| `macro_rules!` | 分片聚合、回调、重复生成方法和匹配分支 | 复杂具名字段、继承、依赖图和诊断难以维护 |
| 函数式过程宏 | DSL 解析、规范化、全局校验、标识符与代码生成 | 只能在调用位置展开，不能直接向其他 crate 注入代码 |
| 独立属性宏 | 单个 Handler 或 Kernel 的局部包装 | 不能可靠收集其他独立宏调用的声明 |
| `inventory` / `linkme` | 未来可选插件 | 不适合生成穷尽枚举、稳定顺序和全局编译期 DAG |
| 独立导出工具 | `.pyi`、Markdown、JSON、YAML 和覆盖率 | 不参与 Rust 注册和编译 |

不通过过程宏内部的全局 `Mutex<Vec<_>>` 收集 `#[op]`。宏展开顺序、增量编译、不同编译进程及 rust-analyzer 均不能提供可靠的全局注册协议。也不通过 `build.rs` 跨 crate 修改源码。

## 3. 架构与依赖边界

```text
领域分片 macro_rules! → 显式聚合 → operations! 过程宏
                                      │
                     解析 / 模板展开 / 引用解析 / 验证
                                      │
                 ┌────────────────────┴────────────────────┐
                 │                                         │
         Core 算子契约                            导出的回调宏
                 │                         ┌───────────────┼──────────────┐
                 │                      Core ops       IR portable     rivet-python
                 │                      规则与执行       方言与验证      PyO3
                 └───────────────────────公开 Rust 元数据─────────────────┘
                                             │
                                       xtask / Exporter
                                      .pyi / 文档 / JSON
```

建议按需创建以下模块，不在第一阶段预建空文件：

```text
crates/rivet-ops-macros/
  Cargo.toml                         # [lib] proc-macro = true
  src/lib.rs                         # 过程宏入口
  src/{parser,model,resolve,validate,diagnostics}.rs
  src/ast/{operation,signature,attribute,rule,derivative,backend}.rs
  src/expand/{kind,schema,registry,callback,autodiff,tests}.rs
crates/rivet-core/src/ops/
  {mod,schema,signature,attribute,effects,traits,semantics}.rs
  {decomposition,registry,query}.rs
  catalog/{mod,arithmetic,comparison,elementwise,reduction}.rs
  catalog/{indexing,shape,creation,random,special,nn,linalg}.rs
  catalog/{spatial,signal,quantization,control_flow,structural}.rs
  rules/{mod,templates,derivative,lowering}.rs
crates/rivet-core/tests/{operation_contracts,validation}.rs
crates/rivet-ops-export/              # 可选，优先复用现有 xtask 设施
```

- `rivet-ops-macros` 使用 `syn`、`quote`、`proc-macro2`，只在宿主编译阶段运行。按实际语法开启 `syn` 特性。不要反向依赖 `rivet_core::ops`，避免依赖环。
- `rivet_core::ops` 依赖过程宏，但不新增运行时第三方依赖。不得依赖 Tensor、Device、AD、Pliron、CUDA 或 Python。
- 消费者在各自 crate 内生成涉及本地类型的代码。`rivet-core` 拥有数学算法和执行规则，`rivet_core::ir::portable` 拥有方言与验证，`rivet-python` 只做参数适配、错误转换和 Rust 调用。
- 导出工具使用公开 Rust 元数据，不能成为构建上述 crate 的前置条件。Rust 源码不从导出的 JSON/YAML 反向生成。

## 4. 身份与执行路线

| 身份 | 语义 | 设计约束 |
|---|---|---|
| `OpKind` | 数学操作 | 持久化使用规范名，不使用枚举序号 |
| `BackendOp` / API form | 用户调用形式 | 保留现有拼写、适配器和 `BackendOp::ALL` 顺序 |
| `PrimitiveKind` / `RuleFamily` | IR 原子操作及规则族 | 优先演进现有 `RuleFamily`，避免重复枚举 |
| `KernelId` / `KernelSelector` | 实现选择 | 区分分类、共享身份和后端可用性，不从依赖顺序猜测 |

`sum_all`、`sum_keepdim`、`sum_dims` 共享 `Sum`，但归一化参数的方式不同。`AddScalar` 保留独立语义，可共享 Add Kernel。多个语义可以共用 packed 方言，同一个语义也可以按 arity 选择不同表示。

现有 `Implementation` 作为兼容摘要，详细路线独立建模：

```rust
pub struct ImplementationSet {
    pub eager: Option<EagerRoute>,
    pub staged: Option<StagedRoute>,
    pub decompositions: &'static [DecompositionSchema],
    pub lowerings: &'static [LoweringSchema],
}
// EagerRoute: Kernel / Composite / Custom
// StagedRoute: Primitive / Composite / Structural
// BackendRoute: NativeKernel / Generated / Decompose / Inline / Host / Unsupported
```

同一个 Softmax 可以在 Eager 使用融合 Kernel，在 IR 使用分解，在特定 CUDA 输入上选择专用实现。可用性由路线推导，不重复登记布尔值。目录保守能力与具体签名的特化能力分别查询。

## 5. Rust DSL 草案

下列示例是交给同一个 `operations!` 聚合入口的声明片段。语法在试点阶段冻结。字段按名称解析；隐式命名、简写和模板均先展开为完整模型。声明中的 Handler 是待解析标识符，不是可执行字符串。

### 5.1 完整声明：Add

```rust
operations! {
    op Add {
        name: "add",
        category: Elementwise,
        kernel: Binary,
        signature: (lhs: Tensor, rhs: Tensor) -> Tensor,
        semantics: {
            shape: Broadcast,
            dtype: SameType,
            effects: Pure,
            traits: [Elementwise, Broadcastable, Commutative],
        },
        implementation: Primitive,
        ir: {
            dialect: "rivet.add",
            operation: AddOp,
            representation: Plain,
        },
        rules: {
            abstract_eval: Binary,
            linearize: Direct,
            batching: Binary,
            jet: Sum,
            partial_eval: Fold,
        },
        api: {
            tensor: custom(add),
            expr: binary(add),
            python: { method: add, operators: [__add__, __radd__] },
            aliases: [BroadcastAdd { name: "broadcast_add", adapter: BroadcastBinary }],
        },
    }
}
```

生成语义身份、设备入口、Primitive、方言映射、规则、Expr、PyO3 和公开签名。即使共享数学身份，设备 `add` 和 `broadcast_add` 的输入要求也不能丢失。未明确承诺的内存行为默认 `Unknown`。

### 5.2 模板与简写

```rust
template UnaryDifferentiable {
    category: Elementwise,
    kernel: Elementwise,
    signature: (x: Tensor) -> Tensor,
    semantics: { shape: Preserve, dtype: Preserve, effects: Pure },
    implementation: Primitive,
    ir: { representation: Plain },
    rules: {
        abstract_eval: Preserve, linearize: Diagonal,
        batching: Unary, jet: Chain, partial_eval: Fold,
    },
    api: { expr: Unary, python: Unary },
}

template BinaryArithmetic {
    category: Elementwise,
    kernel: Binary,
    signature: (lhs: Tensor, rhs: Tensor) -> Tensor,
    semantics: { shape: Broadcast, dtype: SameType, effects: Pure },
    implementation: Primitive,
    rules: { abstract_eval: Binary, batching: Binary, partial_eval: Fold },
}

template Comparison {
    category: Comparison,
    kernel: Comparison,
    signature: (lhs: Tensor, rhs: Tensor) -> Tensor,
    semantics: { shape: Broadcast, dtype: Comparison, effects: Pure },
    implementation: Primitive,
    rules: {
        abstract_eval: Binary, linearize: Zero,
        batching: Binary, jet: Zero, partial_eval: Fold,
    },
}

op Sin: UnaryDifferentiable { derivative: cos(x) }
op Cos: UnaryDifferentiable { derivative: neg(sin(x)) }
op Exp: UnaryDifferentiable { derivative: output }
op Log: UnaryDifferentiable { derivative: div(1.0, x) }
op Sqrt: UnaryDifferentiable { derivative: div(0.5, output) }
op Sigmoid: UnaryDifferentiable { derivative: custom(sigmoid) }

op Mul: BinaryArithmetic {
    rules: { linearize: Direct, jet: Product },
    semantics: { traits: [Commutative] },
}
op Eq: Comparison {}
op Ne: Comparison {}
op Less: Comparison { name: "lt" }
```

默认由 `Sin` 推导 `sin`、`SinOp`、`rivet.sin` 和公开方法名，支持显式覆盖与历史兼容。模板按“内建默认值 → 单个模板 → 算子显式字段”合并。嵌套记录按字段合并，列表整体替换；同层重复字段报错。第一版不支持多重继承。`explain` 必须展示展开后的值和来源。

### 5.3 归约、静态属性和 API 适配

```rust
op Sum: Reduction {
    signature: (input: Tensor; axes: Axes, keepdim: Bool = false) -> Tensor,
    payload: ReductionAxes,
    rules: { linearize: Direct, jet: Linear },
    api: {
        aliases: [
            SumAll { name: "sum_all", adapter: AllAxes },
            SumKeepdim { name: "sum_keepdim", adapter: KeepDim },
            SumDims { name: "sum_dims", adapter: SignedAxes },
        ],
    },
}
```

分号前为 SSA 输入，之后为静态属性。`ReductionAxes` 定义 `Vec<usize>`、`bool` 与 Pliron `Axes` 的映射，由 Sum、Mean、Min、Max 共用。生成构造、编码、解码、CSE Key、Frozen 参数和 Python 默认值。区分 `dim=None`、空轴列表、负轴与显式 keepdim。区分“无属性”和“尚未登记”。

### 5.4 可选输入、组合分解、多输出及变长关系

```rust
op Conv2d {
    category: NeuralNetwork,
    kernel: Convolution,
    signature: (
        input: Tensor, weight: Tensor, bias: Option<Tensor>;
        stride: Shape, padding: Shape, dilation: Shape,
        groups: UInt = 1, layout: Layout,
    ) -> Tensor,
    implementation: Composite {
        handler: conv2d,
        required: [Reshape],
        optional: [Permute, IndexSelect, IndexAdd, Matmul, Add, Scalar, Broadcast],
    },
}

op Svd {
    category: LinearAlgebra,
    signature: (input: Tensor) -> (u: Tensor, s: Tensor, vh: Tensor),
    implementation: RuntimeOnly { reason: NotYetStaged },
}

op Meshgrid {
    signature: (inputs: Variadic<Tensor, 1>; indexing: GridIndexing)
        -> SameCount<Tensor, inputs>,
    implementation: Composite { handler: meshgrid, required: [Reshape, Broadcast] },
}
```

推导 Conv2d 的 `Range(2, 3)`、Svd 的三个输出、Meshgrid 的 `SameAsInputs`。形状或属性决定的结果数交给专用 verifier。RuntimeOnly 仍有完整签名，原因需要核实，不能仅按名字猜测。

分解数学实现保留在 Rust。多路线增加名称、版本、约束、优先级和回退；禁止循环回退。优化前核对必需项及允许依赖，冻结/CSE 后允许节点消失。依赖集合不表示执行顺序，也不能证明数学等价。

### 5.5 设备和 IR 签名不同

```rust
op IndexAdd {
    signature: (
        base: Option<Tensor>, source: Tensor;
        shape: Shape, indexes: IndexMap, dim: Axis, zero_base: Bool = false,
    ) -> Tensor,
    device: {
        signature: (base: Tensor, indexes: Tensor, source: Tensor; dim: Axis) -> Tensor,
    },
    ir: {
        representation: Packed,
        codec: IndexAction,
        forms: [
            { operands: 1, dialect: "rivet.index", operation: IndexOp },
            { operands: 2, dialect: "rivet.indexed_add", operation: IndexedAddOp },
        ],
    },
}
```

生成 `Signature`、`device_signature()`、`DialectForm`、构造约束和属性校验。额外验证 `zero_base` 与 base 是否存在相容。Special、Index、Random 的 packed 表示必须有明确语义判别字段。Scan、While、Call、Return、Yield 等保留 Region、效果传播和结果约束的专用验证。IrOnly 不自动生成设备入口。

## 6. 分片聚合和跨 crate 生成

过程宏只能处理显式传入的 Token。多个独立的 `operations!` 调用不会自动合并。采用分片宏传递累积 Token，最后只调用一次全局过程宏。以下是两片串接的示意：

```rust
macro_rules! arithmetic_ops {
    ($next:ident, { $($acc:tt)* }) => {
        $next! { $($acc)* op Add: BinaryArithmetic { rules: { linearize: Direct, jet: Sum } } }
    };
}
macro_rules! append_comparison {
    ($($acc:tt)*) => {
        rivet_ops_macros::operations! { $($acc)* op Eq: Comparison {} }
    };
}
arithmetic_ops!(append_comparison, {});
```

真实入口先聚合模板，再按显式清单纳入领域分片。分片按文件组织，不依赖目录扫描或过程宏隐式文件读取。用分组聚合控制递归深度和 Token 拷贝成本；设备迭代顺序用独立显式顺序约束维护，不能随文件拆分改变。

过程宏输出静态元数据及按用途裁剪的 `#[macro_export]` 回调宏，例如：

```rust
#[macro_export]
macro_rules! for_each_unary {
    ($callback:ident) => {
        $callback! { sin => Sin; cos => Cos; exp => Exp; }
    };
}
```

在消费者中展开整个合法 Rust Item，而非试图将宏直接放在 enum 变体或 match arm 位置：

```rust
// rivet-core
macro_rules! define_unary_expr {
    ($($method:ident => $kind:ident;)*) => {
        impl Expr {
            $(pub fn $method(&self) -> Result<Self> {
                self.bind(Primitive::$kind, &[self])
            })*
        }
    };
}
rivet_core::ops::for_each_unary!(define_unary_expr);

// rivet-python
macro_rules! define_python_unary {
    ($($method:ident => $kind:ident;)*) => {
        #[pymethods]
        impl PyExpr {
            $(fn $method(&self) -> PyResult<Self> {
                Self::wrap(self.inner.$method())
            })*
        }
    };
}
rivet_core::ops::for_each_unary!(define_python_unary);
```

若两端公开集合不同，则分别使用 `for_each_expr_unary!` 和 `for_each_python_unary!`，不得因共享模板误暴露内部方法。`rivet-python` 已启用 PyO3 的 `multiple-pymethods`。通过 `rivet-core` 重新导出所需宏或显式声明直接依赖，不假定间接依赖在消费者中可见。

其他回调包括 `for_each_operation!`、`for_each_device_op!`、`for_each_primitive!`、`for_each_composite!`、`for_each_binary!`、`for_each_reduction!`、`for_each_dialect_op!`、`for_each_python_method!`。方言回调传递字面量以满足 Pliron derive；Primitive 回调传递 payload 与规则族。定义端类型使用 `$crate` 路径，消费者类型及 Handler 由调用侧解析。先生成兼容 `staged_operations!`、`device_operations!` 的 Token，逐个迁移消费者。

## 7. 过程宏内部模型与诊断

```text
TokenStream → RawCatalog → NormalizedCatalog → ResolvedCatalog
            → ValidatedCatalog → 静态 Item + 回调宏
```

```rust
#[proc_macro]
pub fn operations(input: TokenStream) -> TokenStream {
    let raw = syn::parse_macro_input!(input as RawCatalog);
    match normalize(raw).and_then(resolve).and_then(validate) {
        Ok(catalog) => expand(catalog).into(),
        Err(error) => error.into_compile_error().into(),
    }
}
```

- **解析**：使用 `syn::Parse` 保留 `Ident`、字面量和字段 Span。模型包含模板、算子、签名、属性、调用形式、规则、执行路线和来源。
- **规范化**：推导默认名称、展开模板、计算输入输出范围和参数适配，保留覆盖来源。
- **解析引用**：建立内部强类型 OpId、RuleId、TemplateId、KernelId、DecompositionId。仅供编译期分析，不作为序列化协议。
- **验证**：用 `syn::Error::new` 和 `combine` 聚合独立错误。过程宏验证已声明的结构，Rust 编译器验证 Handler 的可见性、路径和类型。只允许已验证模型进入 emitter。
- **生成**：使用 `quote!`、`quote_spanned!` 和显式路径。避免宏展开依赖网络、时间戳、本机绝对路径、全局状态或 HashMap 遍历顺序。

必须检查：

- [ ] 规范名称、别名、Rust 变体、Python 方法、设备顺序唯一且合法；别名无环。
- [ ] 模板存在、字段无重复、默认值类型正确、必选和可选参数合法、arity 关系有解。
- [ ] 共享 Kernel 类型兼容，无循环引用；分解 DAG 无环，必需和可选依赖无重复，不能依赖 RuntimeOnly 叶节点。
- [ ] 方言形式完整且无歧义；packed 判别、Codec、CSE Key 覆盖所有语义属性。
- [ ] 所有 Primitive 具备 AD、batching、Jet、partial eval 和目标后端路线，或明确给出拒绝原因。
- [ ] 导数引用、残差位置、不可导输入、公开签名和版本决策合法。
- [ ] 使用 `trybuild` 或等价 compile-fail fixture 覆盖错误路径，保证定位到声明而非展开后的内部代码。

示例诊断：`catalog/nn.rs:28:9: unknown dependency Matmull; did you mean Matmul?`。循环依赖报告完整链 `A → B → A`。数学正确性不能仅凭宏结构推断。

## 8. Primitive、规则与自动微分

复用 `AbstractEvalRule`、`LinearizeRule`、`BatchingRule`、`JetRule`、`PartialEvalRule`、`EffectRule`。从统一模型生成 `Primitive`、`RuleFamily`、`BUILTINS`、`kind()`、`name()`、`arity()` 与规则选择。ShapeRule 是分类，AbstractEvalRule 选择实际算法，不能混为一谈。

| JAX 机制 | Rivet 对应实现 |
|---|---|
| `def_impl` | Eager / Execute Handler |
| `def_abstract_eval` | AbstractEvalRule、ShapeRule、TypeRule |
| `primitive_jvps` | LinearizeRule |
| `primitive_transposes` | Linear IR 转置及特殊规则 |
| `primitive_batchers` | BatchingRule |
| `register_lowering` | BackendRoute / LoweringRule |
| 部分求值、Taylor Jet、效果 | PartialEvalRule、JetRule、EffectRule |

### 受限导数表达式

```rust
op Cos: UnaryDifferentiable { derivative: neg(sin(x)) }
op Mul: BinaryArithmetic { derivatives: { lhs: rhs, rhs: lhs } }
op Pow: BinaryArithmetic { derivative: custom(power) }
op Hypot: BinaryArithmetic { derivative: custom(polar) }
op Maximum: BinaryArithmetic { derivative: custom(pair_extrema) }
op Max: Reduction { derivative: custom(reduction_extrema) }
```

这些是独立示例，不与前面的同名声明重复注册。只解析受限 AST：`Input`、`Output`、`Scalar`、`Call`、`Neg`、`StopGradient`。校验操作、参数位置、元数、dtype 和广播条件，禁止插入任意 Rust 表达式。示例 `neg(sin(x))` 对接 `ir/linear/nonlinear.rs` 中的系数构造：

```rust
let x = read(Source::Input(0))?;
let sin = bind(Primitive::Sin, &[&x])?;
bind(Primitive::Neg, &[&sin])
```

已有高效 `Direct` 线性化优先复用。矩阵、控制流、复杂函数、特殊值处理和自定义导数保留手写 Handler。不能从一阶表达式自动承诺高阶支持。

### Residual 读取需求

| 操作 | 需要读取的内容 |
|---|---|
| Add、Sub | 无 Tensor 值 |
| Mul | 对侧输入；只对 lhs 求导时只读取 rhs |
| Sin、Log | 输入 |
| Exp、Sqrt | 输出 |
| Reshape、Sum | 原始形状 |
| Permute | 逆排列所需属性 |

按求导位置生成读取需求和导数依赖，区分数学依赖、实际保存值和可重计算值。由现有 Residual Planner 结合活跃方向、检查点和内存预算决定保存策略。验证重复输入、符号零、单方向导数和高阶转置。

## 9. 静态索引与动态扩展

聚合后构建依赖图，检查循环，按声明顺序递归展开、去重并生成静态切片。例如 `Rsqrt → [Sqrt, Recip]`、`Recip → [Scalar, Div]` 得到 `[Sqrt, Scalar, Div]`。保留 `leaves()` 的兼容返回值，`leaf_kinds()` 可直接借用切片。

预计算名称、别名、设备入口、方言形式、共享 Kernel、直接依赖与反向索引。先对比现有 `OnceLock` 的首次开销、常驻内存、查询时间、编译时间和二进制大小，再决定是否生成完整传递闭包。避免热路径引入字符串查找、锁或动态分发。

内置表和运行时 `PrimitiveRegistry` 分开。统一查询可使用 `OperationId::Builtin(OpKind) | Custom(PrimitiveId)`。保持动态注册表隔离、版本、命名空间、冲突检测、原子替换、Lowering Bundle 与缓存失效。失败不能破坏旧版本。外部插件确有需求时再评估 `inventory` 或 `linkme`。

## 10. Backend、IR 和多语言生成边界

```rust
op Expm1: UnaryDifferentiable {
    derivative: exp(x),
    lowering: { native: Math(Expm1), cuda: Math(Expm1) },
}
```

后端选择包括专用 Kernel、生成表达式、分解、内联、宿主执行和带原因的拒绝。普通算术使用类型化 `Binary(Add)`、`Math(Exp)` 等描述，各 emitter 独立生成实现，不进行字符串替换。整数溢出、舍入、F32/F64、NaN、符号零和广播寻址由各后端明确处理。支持矩阵与分发使用同一记录，仍须实际执行验证。

| 位置 | 自动生成 | 手写保留 |
|---|---|---|
| `rivet_core::ops` | OpKind、ALL、Schema、别名、属性、Traits、静态索引 | 公共类型、查询算法 |
| `rivet-core` | BackendOp、Primitive、规则表、普通分发、Expr API | Tensor 算法、特化推导、复杂分解 |
| `rivet_core::ir::portable` | 常规 Pliron 操作、属性 Codec、签名检查 | Region、特殊 packed 及 verifier |
| staging / frozen | Payload、Opcode、CSE Key、IR 往返映射 | 特殊执行、生命周期和调度 |
| AD / batch / Jet | 规则选择、简单导数、残差描述 | Linear IR、转置和复杂规则 |
| Native / CUDA | 能力表、常规逐元素表达式 | SIMD、卷积、矩阵乘、归约、索引、FFT 和专用 Kernel |
| PyO3 | 常规方法、运算符、Primitive 参数解析 | 特殊参数适配、对象转换和错误映射 |
| 导出工具 | `.pyi`、参考文档、JSON、可选 YAML、覆盖率 | 自定义说明、独立数学参考和性能测试 |

Binary 模板保留弱标量提升和反向运算符顺序。`custom` 绑定只生成公开签名和存在性检查，不重复生成手写方法。宏不直接写外部文件。

## 11. 元数据导出、查询与 OpCheck

保留 `OpKind::query`、`schema_ref()`、`rv.ops.get()`、`rv.ops.list()`。扩展 Rust 和 PyO3 的规则、后端、分解、`explain`、`coverage`、`validate`、`check` 查询。`explain` 展示规范名、调用适配、展开后的模板、属性、路线和限制原因。

```bash
# 计划中的导出及校验命令，不是 Rust 构建前置步骤
just ops-export-json
just ops-export-yaml
just ops-export-docs
just ops-export-stubs
just ops-explain conv2d
just ops-coverage
just ops-check
```

导出文件使用稳定排序和相对来源标记，不含时间戳；混合手写文件仅更新受控区块。先在临时目录生成并检查，成功后只更新变化文件。`ops-check` 只读比较，检测过期、缺失和漂移。避免重复维护一套独立的文档注册表，优先复用现有矩阵生成接口。

```python
# 目标 Python 接口，实际检查由 Rust registry.opcheck 实现
rv.ops.explain('conv2d')
rv.ops.get('softmax').rules
rv.ops.check('add', inputs=(x, y))
rv.ops.coverage()
```

OpCheck 逐项报告 Schema、构造、Eager、Abstract Eval、IR 往返、Frozen、Native、CUDA、JVP、VJP、vmap、Jet 与分解结果。区分 PASS、FAIL、SKIPPED、UNSUPPORTED，记录设备、dtype、误差和复现输入。不能把构图成功当作数值通过。

声明可包含代表性输入，用于生成结构测试；数学预期必须来自独立参考。验证有限差分、伴随关系 `⟨Jv,u⟩ = ⟨v,Jᵀu⟩`、Eager 与分解一致性，以及解释器、冻结、编译结果。专项覆盖别名、非连续布局、广播、空维度、变长输入、多输出、特殊浮点值、整数边界、重复输入和高阶导数。

## 12. 分阶段实施计划

先等价迁移，再新增行为。每阶段独立提交和验收，切换后删除同一字段的旧来源，不长期双写。CI 与性能基线从第一阶段开始。

### Phase 1 · P0：统一目录入口（`macro_rules!`）

- [ ] 固化 350 个规范名、别名、设备顺序、签名、方言、依赖及能力矩阵快照。
- [ ] 以 Add、Sin、Sum、IndexAdd、WhereCond、Softmax、Conv2d、Svd、Scan 试点，覆盖 plain、typed、packed、composite、runtime、region 和多结果。
- [ ] 建立显式分片聚合入口，先兼容 `staged_operations!` 和 `device_operations!`，逐步合并 `semantics.rs` 中的重复数据。

验收：试点与现有契约逐字段一致；拆分文件不改变 `BackendOp::ALL` 顺序。

### Phase 2 · P0：规则注册统一（Callback Macro）

- [x] 使用各原语模块的 `DEF` 和 `define_primitives!` 生成规则族和 `BUILTINS`，关联方言绑定与规则选择。
- [ ] 区分语义、调用形式、规则族、共享 Kernel，支持同一语义的多种 arity。

验收：标准算子无需维护多套注册表，所有变换有规则或拒绝原因，动态注册测试不回退。

### Phase 3 · P0：具名 Rust DSL（过程宏）

- [ ] 创建 `rivet-ops-macros`，实现解析模型、默认命名、模板展开、引用解析和 Span 诊断。
- [ ] 生成兼容回调，按领域迁移全部算子并删除旧位置参数声明。不要同时重写全部消费者。

验收：干净构建和增量构建无需运行外部生成器；同一事实只有一个来源；`rivet_core::ops` 无新增运行时第三方依赖。

### Phase 4 · P0：静态验证与索引

- [ ] 加入名称、签名、属性、依赖、Kernel、方言和 Handler 一致性验证，保留必要的 `const fn` 防线。
- [ ] 生成叶节点和反向表，加入 compile-fail 用例，测量展开成本及缓存替换收益。

验收：错误定位到声明；结果确定、叶节点顺序不变；对静态体积和编译时间有对照数据。

### Phase 5 · P1：Primitive、Expr 与 Dialect

- [ ] 生成 Primitive 枚举、常规推导和执行分发、Unary/Binary/Reduction Expr API。
- [ ] 统一 Payload、Pliron Codec、Frozen Opcode、CSE Key 及双向转换。保留复杂表示的专用处理。

验收：文本与冻结往返保持身份、属性、结果和效果；不同语义属性不会被错误合并。

### Phase 6 · P1：PyO3 接口生成

- [ ] 生成常规 Expr 和 Tensor 绑定、Primitive 参数校验、运算符和公开签名清单。
- [ ] 为复杂 API 保留手写适配，检查未公开方法、名称冲突及 Rust/Python 入口对应关系。

验收：参数名、默认值、关键字限制、负轴、弱标量、错误类型和反向运算符不回退。

### Phase 7 · P1：AD 与 Residual

- [ ] 实现受限导数 AST 和系数生成，先迁移 Sin、Cos、Exp、Log。
- [ ] 按输入位置推导读取需求；保留 Direct 及自定义复杂规则。

验收：一阶、高阶、伴随一致性、符号零和残差规划通过独立对照，不增加无用保存。

### Phase 8 · P2：Backend 分发与多路径分解

- [ ] 生成 CPU、Interpreter、Native 和 CUDA 的路线、拒绝原因及简单逐元素表达式。
- [ ] 增加具名分解、约束、优先级、回退及具体签名探测；完成 GPU 实机验证。

验收：已声明支持的签名在对应设备可执行；未支持路线给出准确原因，不用 Feature 编译代替 GPU 数值测试。

### Phase 9 · P1：元数据导出

- [ ] 建立 Rust Exporter，导出 `.pyi`、Markdown、JSON 和可选 YAML，复用能力矩阵。
- [ ] 实现确定性、受控区块、只读检查和过期文件检测。

验收：连续导出两次无差异；删除导出物不影响 Rust 注册；CI 能检测 Stub 或文档漂移。

### Phase 10 · P1：OpCheck、性能与 CI

- [ ] 完成公开 Rust / Python 查询和逐项 OpCheck，接入契约、负例、跨层及数学测试。
- [ ] 对比干净和增量编译、rust-analyzer 响应、宏展开体积、二进制大小、元数据分配和实际算子吞吐。
- [ ] CI 检查规则缺失、循环依赖、Schema 不兼容、导出漂移和跨语言接口不一致。

验收：同机同配置可复现实验结果；错误注入能准确失败；跳过设备和未支持变换单独报告。

## 13. 回归命令与最终验收

以下是当前可用的定向检查。创建过程宏 crate 后再加入其单元、展开和 compile-fail 测试，以及 `just ops-check`。

```bash
cargo test -j 12 -p rivet-core --test operation_contracts
cargo test -j 12 -p rivet-core --lib --test operation_catalog
cargo test -j 12 -p rivet-core --lib ir::portable
cargo check -j 12 -p rivet-core --lib --features nvidia-cuda
maturin develop -j 12
.venv/bin/python -m pytest -q tests/autograd/validation/test_{operation_catalog,primitive_rules,catalog_composites,catalog_selection}.py
.venv/bin/python -m pytest -q tests/autograd
.venv/bin/python bench/validation/check_primitive_rules.py --check
git diff --check
```

能力矩阵发生预期变化时先生成并审阅差异。性能对照使用 `maturin develop --release -j 12`。涉及 Tensor 构造、视觉变换或调度时遵循仓库 `AGENTS.md` 中的额外基准要求。

**最终验收场景：把已有 Eager `expm1` 接入 IR。** 修改原有 `Expm1` 声明，选用 UnaryDifferentiable 模板、`exp(x)` 系数及已有后端 `expm1` 实现，并添加小量精度、特殊值和梯度测试。不得创建第二个语义身份，不得用 `exp(x)-1` 替代稳定内核。直接运行 `cargo check -j 12 -p rivet-core --lib` 和 `maturin develop -j 12` 即可得到 Rust 与 Python 计算能力；只在更新非 Rust 产物时运行导出工具。若模板与算法已具备，不应再手工同步多套枚举、注册表、IR 编解码、绑定或文档。
