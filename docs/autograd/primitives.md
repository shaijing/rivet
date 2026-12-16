# 原语查询与线性映射

Rust 使用 `rivet_core::autograd`，Python 使用 `rivet.autograd`。注册项由名字、注册表分配的身份、递增版本号和一个固定签名的纯 Program 组成。解析扩展时把分解内联到当前轨迹。跨表身份和旧版本都会报错，已经生成的程序仍可使用。

## 统一注册与能力查询

`PrimitiveRegistry.definition(op, inputs)` 接收内置 `Primitive` 或当前注册表签发的 `PrimitiveId`。两者都返回绑定到具体签名的 `PrimitiveDefinition`。Python 可以直接调用定义，Rust 分别用 `execute` 和 `replay` 传入实际张量与追踪表达式。多结果定义的 `abstract_eval()` 按返回顺序列出所有抽象值。

```python
from rivet import Tensor
from rivet.autograd import Primitive, PrimitiveDefinition, PrimitiveRegistry, TensorSpec, make_ir

registry = PrimitiveRegistry()
x = Tensor(3.0)
spec = TensorSpec.of(x)
add = registry.definition(Primitive("add"), [spec, spec])
assert add(x, x).item() == 6

body = make_ir(lambda t: t.square(), x)
rule = make_ir(lambda t, dt: 2 * t * dt, x, x)
definition = PrimitiveDefinition("square", 1, body).with_jvp(rule)
key = registry.register_primitive(definition)
square = registry.get(key)
assert square.program.grad()(x)[0].item() == 6
assert square.abstract_eval() == [spec.value_type]
assert square.query("partial_eval").supported
assert square.partial_eval([False]).run(x).item() == 9
```

```rust
use rivet_core::{Device, Result, Tensor, autograd::*};

fn example() -> Result<()> {
    let x = Tensor::full(3_f64, (), &Device::Cpu)?;
    let spec = TensorSpec::of(&x);
    let mut registry = PrimitiveRegistry::new();
    let add = registry.definition(&Primitive::Add, &[spec.clone(), spec.clone()])?;
    assert_eq!(add.execute(&[x.clone(), x.clone()])?[0].to_scalar::<f64>()?, 6.);
    let body = make_ir(|a| Ok(vec![a[0].square()?]), &[spec])?;
    let key = registry.register_primitive(PrimitiveDefinition::new("square", 1, body)?)?;
    let square = registry.get(&key)?;
    assert!(square.query(PrimitiveTransform::Jet).supported());
    assert_eq!(square.program().grad()?.run(&[x])?[0].to_scalar::<f64>()?, 6.);
    Ok(())
}
```

扩展通过受检程序提供实现。默认的线性化、批处理、部分求值及效果分析来自分解中的原语。可以在注册前用 `with_jvp` 或 `with_vjp` 指定导数程序。反向规则默认仅支持一阶反向传播，启用高阶求导需显式声明 `supports_higher_order`。已有的 `register(name, version, program)` 使用相同的注册路径。`get` 返回定义，`resolve` 返回其程序。升级版本后，旧 ID 不能再次解析，已获得的定义和已经追踪的程序仍保留原语义。

### 独立注册后端实现

后端可为特定定义注册等价的替代程序。以下例子把平方改写成乘法。

```python
from rivet.autograd import BackendRegistry

backends = BackendRegistry()
alternative = make_ir(lambda t: t * t, x)
backends.register_lowering("native", square, alternative)
compiled = backends.compile_primitive("native", square)
assert compiled(x).item() == 9
```

`lower` 返回选中的冻结程序，`compile_primitive` 在查询编译缓存前选择该程序。规则按后端、身份、版本、属性和程序语义隔离。没有匹配规则时使用原定义。注册时检查展平的输入输出签名和可观察效果序列。数值等价性、导数以及控制流语义由规则作者保证。替代程序只作用于显式选择的定义，已经内联的调用不会追溯替换。

### 跨层算子目录

`rivet_core::ops` 统一提供算子契约与设备选择器。[语义目录](../../crates/rivet-core/src/ops/catalog.rs)定义 IR 操作的名称、参数与结果数量、效果、内核类别和方言映射。[设备目录](../../crates/rivet-core/src/ops/device.rs)维护设备入口、别名和仅在运行时可用的操作。持久化使用规范名称。动态扩展的 `PrimitiveId` 仍由每个注册表独立分配，同名扩展不会自动获得内置身份。

`rivet.ops` 提供不依赖特定设备的只读目录，与 Rust `OpKind::query`、`OpKind::schema_ref` 共用定义：

```python
import rivet as rv

add = rv.ops.get("broadcast_add")
assert add.name == "add" and "broadcast_add" in add.aliases
assert not rv.ops.get("meshgrid").schema.accepts(2, 1)
assert rv.ops.get("index_add").schema.device_signature.accepts(3, 1)
assert rv.ops.get("index_add") in rv.ops.list(dialect="rivet.index")
assert rv.ops.get("rsqrt") in rv.ops.get("div").dependents(transitive=True)
```

`signature` 统计语义输入和输出，`device_signature` 只在有设备入口时存在。`dialect_forms` 列出编码和操作数范围。`attributes` 是已登记的静态属性，不是所有设备方法的完整参数列表。`shape_rule` 和 `type_rule` 描述分阶段计算的结果规则，不代替具体验证。`Unknown` 不保证别名、类型或形状性质。`traits` 不授权浮点重排。`required_dependencies` 和 `optional_dependencies` 描述优化前的直接依赖；`leaves` 是可能的传递叶节点，不是执行顺序。

`Expr` 比较返回同精度的数值 0/1，切向量为零。`where_cond` 按非零条件选择并广播分支。`min` 和 `max` 归约传播 NaN，并在并列极值间均分梯度；逐元素 `minimum` 和 `maximum` 在只有一项为 NaN 时选择另一项。

`operation_catalog()` 按设备入口顺序列出能力，再追加没有设备入口的操作。可在[跨层矩阵](operation-catalog.md)中查找具体行。`tensor_arity` 统计设备调用的张量数量，`kind.schema.operands` 统计 IR 操作数，例如索引数组可作为静态属性。组合操作的 `restriction` 保守检查所有可能的依赖，具体签名请使用 `query`。

```python
from rivet import Tensor
from rivet.autograd import BackendRegistry, OpKind, PrimitiveDefinition, PrimitiveRegistry, make_ir

registry = PrimitiveRegistry()
assert registry.operation("broadcast_add").kind == OpKind("add")
x = Tensor(3.0)
program = make_ir(lambda t: t.square(), x)
alt = make_ir(lambda t: t.powf(2), x)
definition = PrimitiveDefinition.decomposition(OpKind("square"), 1, program)
backends = BackendRegistry()
key = registry.register_primitive(
    definition, backends=backends, lowerings={"interpreter": alt}
)
assert backends.compile_primitive("interpreter", registry.get(key))(x).item() == 9
```

Rust 对应入口为 `PrimitiveRegistry::register_with_lowerings`。所有后端实现通过验证后才更新注册表。分解检查输入输出数量与允许的依赖，数值等价性由作者验证。

### 从 eager 迁移到 IR

以 `dee768d` 的 CPU 反向能力表为基线，原先仅有 eager 路径的 178 个入口已接入 `Expr`。其中 16 个直接对应原语，162 个通过分解接入。设备调用的名字、具体签名与内部原语不一定一一对应。Rust 使用 `rivet_core::ir::Expr`，Python 使用 `rivet.autograd.make_ir` 传给回调的 `Expr`。

```python
from rivet import Tensor
from rivet.autograd import TensorSpec, make_ir

program = make_ir(lambda x: x.log1p().flip([0]).cumsum(0), TensorSpec((3,)))
x = Tensor([0.2, 0.5, 0.8], dtype="float64")
direction = x.ones_like()
y, dy = program.jvp()(x, direction)
(dx,) = program.vjp()(x, direction)
```

| 路径 | 实现与适用范围 |
|---|---|
| 逐元素与归约 | `log1p`、`expm1` 和反三角函数等有独立的数值内核及泛型系数规则。扫描和乘积归约由静态树构造，浮点累加顺序可能与 eager 不同。 |
| 形状与索引 | [坐标映射](../../crates/rivet-core/src/ir/array.rs)通过固定读取和加法转置处理重复位置。索引、计数、筛选掩码、整数幂指数及 CSR 结构在追踪时固定。修改这些参数需要重新追踪。`view` 表达逻辑形状，IR 不承诺与 eager 相同的存储别名。 |
| 排序与选择 | [排序网络](../../crates/rivet-core/src/ir/ordering.rs)使用原位置解决并列。整数结果不携带数值方向，混合输出可用 `jvp_compact()` 和 `vjp_compact()`。 |
| 收缩、空间与频谱 | `einsum` 共享 eager 的标签规划器。[空间算子](../../crates/rivet-core/src/ir/spatial.rs)复用卷积、索引和窗口几何。[频谱变换](../../crates/rivet-core/src/ir/spectral.rs)采用基二蝶形和 Bluestein 分解，复数使用末轴长度为 2 的实数对。 |
| 矩阵函数 | [矩阵调用](../../crates/rivet-core/src/ir/dense.rs)仅在解释执行时调用 F32/F64 内核。多结果沿尾轴打包再展开。导数程序用 `factor_jvp` 和 `factor_vjp` 调用现有 eager 规则，执行时可能重新分解。支持一阶导数，不支持对这些导数指令继续求导、Taylor 展开或 Native/CUDA 编译。奇异点、重复特征值等限制与具体内核相关。CSR 求解会构建稠密矩阵。 |
| 设备 | `copy_to` 显式发出 `device_copy`，转置反向复制到源设备。`to_device` 在目标相同时复用原值。设备复制使用解释器执行。 |

大规模高级索引、排序和网格采样可能构造较大的常量表或中间张量。目录覆盖表示存在 IR 路径，不能据此推断所有参数组合、设备和变换都可用。见 [CPU 数值及导数对照](../../tests/autograd/validation/test_operation_catalog.py) 和 [边界测试](../../tests/autograd/validation/test_ir_migration_edges.py)。

### 维护内置规则

每个内置 Primitive 在独立模块中实现 [`PrimitiveRule`](../../crates/rivet-core/src/ops/definitions.rs)。关联常量 `DEF` 提供静态元数据。以 [Sin](../../crates/rivet-core/src/ops/math/sin.rs) 为例，`coefficient` 描述求导系数 `cos(x)`，具体的执行方式由调用方提供的 [`Trace`](../../crates/rivet-core/src/ops/trace.rs) 决定。

```rust,ignore
pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef::unary(JvpRule::Diagonal, JetRule::Chain);
}

impl DiagonalRule for Rule {
    fn coefficient<T: Trace>(trace: &mut T, _: Operand<'_>) -> Result<T::Value> {
        use Primitive::*;
        use Source::*;
        trace.bind(Cos, &[&trace.read(Input(0))?])
    }
}
```

`unary`、`binary` 和 `reduction` 构造器为可常量折叠的纯算子设置抽象求值和批处理规则，调用处显式指定 JVP 和 Jet 规则。`linear_map` 接受批处理规则，`constant` 用于常量和标量。具有运行时效果的算子仍显式填写各字段。

`Trace::read` 按需获取输入或已有的主值输出，`Trace::bind` 在当前解释器中应用原语。比如 [Exp](../../crates/rivet-core/src/ops/math/exp.rs) 直接读取 `Source::Output`，无需再次计算指数。

| 解释器 | `Trace::Value` | `bind` 的行为 |
|---|---|---|
| [IrTrace](../../crates/rivet-core/src/ir/linear/jvp.rs) | SSA 值编号 | 推导类型并向主值程序写入指令 |
| [JetTrace](../../crates/rivet-core/src/ir/jet.rs) | Taylor 节点编号 | 复用已有节点或构造新表达式 |
| [TapeTrace](../../crates/rivet-core/src/ir/linear/build.rs) | Tensor | 冻结 eager tape 时计算系数，按活跃输入放置常量 |
| [EvalTrace](../../crates/rivet-core/src/ir/linear/nonlinear.rs) | Tensor | 在使用共享公式的 eager 反向规则中执行原语 |

[线性化过程](../../crates/rivet-core/src/ir/linear/build.rs)先保留主值指令，再由 [JVP 构建器](../../crates/rivet-core/src/ir/linear/jvp.rs)按输入累加活跃切线的贡献。每条切线都可以是符号零。VJP 通过转置已验证的线性程序得到。

| 声明 | 行为 |
|---|---|
| `JvpRule::Zero` | 比较和停止梯度等操作返回符号零 |
| `JvpRule::Factor` | 保存矩阵输入，向线性 IR 追加可转置的矩阵导数调用 |
| `JvpRule::DeviceCopy` | 切线复制到目标设备，余切复制回源设备 |
| `JvpRule::Direct` | 形状变换、加减等操作构造线性片段 |
| [`Mul`](../../crates/rivet-core/src/ops/arithmetic/mul.rs) 的 `BilinearRule` | 逐元素乘法累加 `dx * y` 和 `x * dy`，跳过没有切线的项 |
| [`Matmul`](../../crates/rivet-core/src/ops/linalg/matmul.rs) 的 `BilinearRule` | 矩阵乘法按照同一规则累加，保留左右乘数顺序 |
| `JvpRule::Diagonal` | 系数公式读取输入并构造 `cos(x)`，构建器生成 `cos(x) * dx` |

`DiagonalRule::partial` 在读取主值前识别零导数和恒等映射，例如 `where_cond` 的条件输入和 `powf` 的特殊指数。直接线性规则实现 `FragmentRule::fragment`，对角规则实现 `DiagonalRule::coefficient`。分支、循环、检查点及自定义导数有各自的区域规则。

### 编写算子特有的变换

- `JvpRule::Bilinear` 由构建器遍历活跃方向并保存另一侧乘数。算子在 `BilinearRule::product_term` 中选择逐元素缩放或矩阵收缩，并指定固定乘数的位置。
- `DiagonalRule::partial` 还可以描述掩码与归约顺序。[`WhereCond`](../../crates/rivet-core/src/ops/comparison/where_cond.rs) 使用掩码选择切线，防止未选分支的 NaN 参与计算。均值先求和再缩放，最值先按并列数量分配权重再求和。
- Jet 默认复用 `coefficient` 和链式法则。[`Sigmoid`](../../crates/rivet-core/src/ops/math/sigmoid.rs) 覆盖 `jet_coefficient`，用 `sigmoid(-x)` 计算补值的常数项。[`Div`](../../crates/rivet-core/src/ops/arithmetic/div.rs) 覆盖 `jet_term`，从分母与商的乘积递推下一阶。多项式卷积、阶乘权重和节点缓存仍由 [JetTrace](../../crates/rivet-core/src/ir/jet.rs) 管理。
- `BatchRule::batch` 处理矩阵乘法、选择、索引和形状变换。归约算子使用 `batch_reduction!(Sum)` 等声明，统一将原有轴号加一。[`BatchContext`](../../crates/rivet-core/src/ir/batch.rs) 按需对齐或展开共享操作数。一般逐元素算子继续使用通用的一元或二元批处理规则。

新增内置原语时，在 [catalog](../../crates/rivet-core/src/ops/catalog) 的同一行声明方言、签名、属性和规则模块，在对应文件中实现 `PrimitiveRule`。例如 `Add` 行末的 `=> 0 "arithmetic/add.rs"` 指定了 `PrimitiveRegistry::builtins()` 的数组索引和相对于 `ops/` 的源码路径。新增规则使用下一个空闲索引，保持已有索引和方言声明顺序。重复或越界的索引会导致编译失败。

[`primitive_modules!`](../../crates/rivet-core/src/ops/catalog.rs) 从 `plain`、`typed`、`packed` 和 `region` 声明中提取注册信息。[`define_primitives!`](../../crates/rivet-core/src/ops/definitions.rs) 据此生成模块、`RuleFamily`、静态 `BUILTINS` 数组和按族分发的穷尽 `match`。编译器根据具体的 `Trace` 类型单态化泛型方法，新增解释器无需在注册表中添加函数指针。Rust 和 Python 查询到的 `linearize` 分类由 JVP 规则在编译期推导。

构造 `BUILTINS` 时，编译器核对抽象求值、JVP、批处理和 Jet 规则所需的参数数量，检查每个语义算子的效果声明，并禁止对有副作用的原语做常量折叠。`JetRule::Chain` 和 `JetRule::Quotient` 依赖 `JvpRule::Diagonal` 的系数规则。这些元数据检查可用 `cargo check -j 12 -p rivet-core --lib` 触发。

注册宏根据 `DEF.jvp` 和 `DEF.batching` 在编译期选择 trait 实现。`JvpRule::Diagonal` 要求实现 `DiagonalRule`，`JvpRule::Direct` 要求实现 `FragmentRule`。算子模块使用默认的泛型参数即可。只有不需要该方法的分发分支才使用 `false` 对应的通用实现。缺少 trait 或必需方法时，`cargo check` 就会报错。

[能力索引](../../crates/rivet-core/src/ir/registry/catalog.rs)在编译期按 `OpKind` 和方言形式构建，检查重复、缺失和固定参数数量。对于 `index_add` 和 `scatter_add`，一元形式使用 `Index`，二元形式使用 `IndexedAdd`。查询时用规范名称和参数数量定位规则，避免依赖规则表的位置。

共享目录生成无属性操作的按名构造和双向 IR 编解码。`rivet_core::ir::portable` 负责方言与带属性的编解码。[内置规则表](../../crates/rivet-core/src/ir/registry/rules.rs)选择形状推断、线性化、批处理、Taylor 展开、部分求值和效果规则。[后端规则](../../crates/rivet-core/src/ir/backend/lowering.rs)分别选择 Native 和 CUDA 的实现路径或明确拒绝原因。

### 查询能力与生成文档

Rust 的 `PrimitiveTransform::ALL` 提供全部变换，`MATRIX` 指定自动探测顺序。`name()` 与 `description()` 来自[同一份声明](../../crates/rivet-core/src/ir/registry.rs)。Python 使用 `PrimitiveRegistry.transform_descriptions()` 取得名称与说明。

- `registry.capability_matrix()` 列出内置名称和参数个数对应的规则。零底转置与显式基底的加法操作可能同名。
- `definition.matrix()` 对具体签名探测各项变换，结果包含不支持的原因。`native` 和 `cuda` 检查默认降级路径，不调用编译器或探测显卡。需要验证实际原生编译时单独查询 `compile`。
- `PrimitiveRule.coverage()` 和 `OperationCapability.coverage()` 按相同顺序列出声明级限制。Python 返回字典，Rust 返回迭代器。`None` 表示声明层未发现限制。操作目录还考虑设备调用形式、数据类型和分解依赖。
- `PrimitiveRule.algorithm()` 返回该变换的规则名称。没有独立选择器的变换返回 `None`，例如 VJP 通过转置线性程序生成。

```python
from rivet.autograd import Primitive, PrimitiveRegistry

registry = PrimitiveRegistry()
rule = Primitive("mul").rule
assert rule.algorithm("jvp") == "Bilinear"
assert rule.coverage()["jvp"] is None
assert registry.operation("add", "float16").coverage()["native"] is not None
```

修改 Rust 声明后，先用 `maturin develop -j 12` 重建扩展，再运行 `python bench/validation/check_primitive_rules.py`。脚本同步更新[原语规则](primitive-rules.md)、[操作目录](operation-catalog.md)和 Python 类型声明中的 `_PrimitiveTransform`。提交前运行 `python bench/validation/check_primitive_rules.py --check` 检查漂移。[代表性签名测试](../../tests/autograd/validation/test_primitive_rules.py)逐行核对实际变换结果。

## 用分解注册二次函数

以下示例只定义主值。方向全为 1 时导数为 12，反向种子为 2 时梯度为 [10, 14]。

```python
from rivet import Tensor
from rivet.autograd import PrimitiveRegistry, TensorSpec, make_ir

x = Tensor([2., 3.], dtype="float64")
r = PrimitiveRegistry()
op = r.register("quadratic", 1, make_ir(lambda t: (t.square() + t).sum(), x))
answer = r.query(op, [TensorSpec.of(x)], "linearize")
assert answer.supported, answer.restriction
program = make_ir(lambda t: r.resolve(op)(t), x)
y, push = program.linearize()(x)
assert y.item() == 18 and push(x.ones_like()).item() == 12
pull = push.transpose()
assert pull(Tensor(2., dtype="float64"))[0].numpy().tolist() == [10, 14]
```

```rust
use rivet_core::{Device, Result, Tensor};
use rivet_core::autograd::{PrimitiveRegistry, PrimitiveTransform, TensorSpec, make_ir};

fn quadratic() -> Result<()> {
    let x = Tensor::from_vec(vec![2_f64, 3.], 2, &Device::Cpu)?;
    let specs = [TensorSpec::of(&x)];
    let mut r = PrimitiveRegistry::new();
    let p = make_ir(|t| Ok(vec![t[0].square()?.add(&t[0])?.sum_all()?]), &specs)?;
    let id = r.register("quadratic", 1, p)?;
    let cap = r.query(&id, &specs, PrimitiveTransform::Linearize)?;
    assert!(cap.supported(), "{:?}", cap.restriction);
    let p = make_ir(|t| r.resolve(&id)?.replay(t), &specs)?;
    let (y, push) = p.linearize()?.run(&[x])?;
    assert_eq!(y[0].to_scalar::<f64>()?, 18.);
    let pull = push.transpose()?;
    let g = pull.apply(&[Tensor::full(2_f64, (), &Device::Cpu)?])?;
    assert_eq!(g[0].to_vec::<f64>()?, vec![10., 14.]);
    Ok(())
}
```

## 查询范围

`query` 接受内建 Primitive 或扩展 PrimitiveId 以及展平的 TensorSpec 列表。结果中的 outputs 始终描述主值，restriction 给出不支持的原因。infer 和 execute 检查形状、设备、类型与静态属性，不检查实际数据的数值域。linearize、jvp、vjp、grad 会实际构造对应程序。vmap 探测长度为 2 的首轴批量，jet 探测二阶 Taylor 展开。partial_eval 使用交替的已知输入掩码检查保存与重算两种策略，effects 读取效果摘要。compile 会调用本机编译器。

input_tangents 按输入顺序返回 active、zero、unused、float0、no_tangent 或 unknown。zero 表示路径被 stop_gradient 或零次幂截断，unused 表示没有到输出的路径。整数位置的切空间为 float0。无效签名无法推断浮点活性时返回 unknown。变换失败单独报告，不能当作零导数。

## 线性化和所有权

- CPU F32/F64 支持逐元素加减乘除、取负、幂、sin、cos、exp、log、sqrt、tanh、sigmoid、sum、mean、广播、reshape、permute 和两侧矩阵乘法。向量先升为行或列，方向的批轴显式广播，转置时先归约再恢复向量形状。
- Expr 支持 `index_select(indexes, dim)`、`gather(indexes, dim)`、`index_add(indexes, source, dim)` 和 `scatter_add(indexes, source, dim)`。固定整数索引在构造时检查。Rust 用 IndexAction::new 和 transpose，Python 可用 Primitive 的 shape、indexes、dim 和 zero_base 参数指定完整形状与零底散射。重复位置累加。原生编译将固定坐标写入只读表，按逻辑顺序累加重复位置。
- eager 的 linearize 结果经 verified() 冻结，Program.linearize() 可在多个求值点运行。映射的 apply 复用只读残差，每次执行拥有独立工作区。apply_once 消费当前句柄，Python 对同一对象的所有别名同时失效。独立创建的转置仍可使用。Rust 的 residual_bytes() 和 Python 的 residual_bytes 统计动态残差保留的底层存储字节，按存储身份去重，包含视图未覆盖的区域。静态索引、程序元数据和临时工作区另计。
- 程序预计算浮点系数，在极端值可能先于乘种子出现上溢或下溢。张量指数幂的零底数偏导仍有数值域限制。边界值与专用数值内核的对照归入路线图 07.6。

## 批轴、分块和重放

`TensorSpec.vmap_lanes(specs, axes)` 从物理输入规格中移除批轴并返回共同批长和单样本规格。Rust 使用 `TensorSpec::vmap_lanes`。Program.vmap 允许负轴、非首轴和共享输入，Python 可按树结构传递 in_axes 和 out_axes。显式选择 `vmap(f, strategy="program")` 时用单样本规格追踪一次，再对整个数组执行程序。普通 eager 回调仍逐样本运行，空批次可调用原型以确定结果形状。

对已验证的 LinearMap，Rust 调用 `apply_batched(&directions, chunk_size)` 或 `apply_batched_with_stats`，Python 调用 `batched(*directions, chunk_size=16)` 或 `batched_with_stats`。转置后的映射以同样方式接收一批种子。首轴为共同批长，残差不带这个新轴。LinearBatchStats 给出 lanes、chunks、programs 和 instructions，分别为批长、实际执行块数、生成的不同块宽程序数和实际解释的 SSA 指令数。空批执行一次宽度为零的程序。块大小必须为正。

```python
from rivet import Tensor, autograd as ad

x = Tensor([2., -3.])
_, linear = ad.linearize(lambda t: t.square().sum(), x)
assert linear.batch_restriction is None
pull = linear.verified().transpose()
(dx,), stats = pull.batched_with_stats(Tensor([1., 2., 3.]), chunk_size=2)
assert dx.numpy().tolist() == [[4., -6.], [8., -12.], [12., -18.]]
assert stats.lanes == 3 and stats.chunks == 2
```

Rust 的 `Linearization::batch_restriction()` 与 Python 的同名只读属性报告缺少批量路径的节点。Jacobian 在存在可合并方向且支持整块执行时复用同一个批量程序，未支持的操作仍用逐方向解释器。选定整块路径后，验证错误和内核失败直接返回。

Expr.conv2d 将分组卷积分解为固定索引、矩阵乘法和视图，支持 CHW、HWC 及其带批轴布局。Rust 使用 ConvOptions，Python 通过 stride、padding、dilation、groups 和 layout 传参。跳过图像外的卷积核位置。F32 矩阵乘法的求和顺序可能与 eager 卷积不同。

`rivet_core::RandomKey::new(seed)` 与 `rivet.RandomKey(seed)` 构造不可变随机键。state 可以完整恢复随机键。split 产生独立子流，fold_in 通过编号选择子流。uniform 和 normal 在相同键、形状和类型下重放相同样本。eager vmap 的 same 复用键，different 按从外到内的样本编号派生子键，默认 error 拒绝抽样。

## 自定义微分的验证

custom_jvp 以及支持高阶的 custom_vjp 在需要自动转置时检查零输入的结果、方向使用方式和受限线性程序。拒绝使用方向自乘、隐藏方向依赖、非零偏移和错误规格。普通显式 VJP 仍直接调用用户提供的反向函数。Rust JVP 的方向切片只含浮点位置，Python 在整数输入的对应位置传入 None。VJP 也必须对整数位置返回 None。

## 显式随机原语与自定义批量规则

Rust 的 RandomDraw::uniform 和 normal 接收 RandomKey 和 TensorSpec，封装为 Primitive::Random。Expr 的 random_uniform(key) 和 random_normal(key) 从接收者取得静态规格，样本与接收者数值无关。Python 还可构造 `Primitive("random_normal", shape=(3,), dtype="float64", key=key)`，通过 random_key 和 random_batch_rank 读取静态属性。

Rust 用 Program::vmap_with_randomness，Python 用 Program.vmap 的 randomness 选项。same 保持未映射样本，different 从外到内按逻辑批坐标派生独立流。优化保留随机原语。编译时将样本转换成内部参数，调用时生成，用对应的样本求导。带随机原语的程序需要运行时选择流，暂不支持独立目标文件导出。普通 Generator 在纯追踪中仍然报错。

```python
from rivet import RandomKey, Tensor, autograd as ad

key = RandomKey(17)
x = Tensor.ones((3,), dtype="float64")
p = ad.make_ir(lambda t: t * t.random_normal(key), x)
samples = p.vmap(32, randomness="different").compile()
y = samples(Tensor.ones((32, 3), dtype="float64"))
```

Rust 的 custom_vmap 规则接收批长、每个输入的映射标记和已移到首轴的输入，返回结果树和逐叶布尔标记。Python 使用 @custom_vmap 和 @f.def_vmap 装饰器，规则签名为 `rule(size, in_batched, *args, **kwargs)`，返回 `(outputs, out_batched)`。映射标记按输入树和输出树排列。共享输出可保留为共享值或广播到指定轴。该接口支持在具体输入上直接调用 vmap(f)，暂不支持 program 策略或非默认随机策略。

Pullback 和 MultiPullback 也提供 batch_restriction，Python 可读取 pull.batch_restriction。批长和分块大小均大于 1 时，支持整块执行的 pullback 直接运行已验证的转置程序。依赖逐种子 hook、异常检测或专用数值内核时保留逐种子执行，并可查询原因。种子、输出和每块的临时量由本次调用持有。

## 数学算子与差距表

Rust 的 `BackendOp::ALL` 和 name() 来自设备注册宏。Rust 调用 `registry.backend_capabilities(&device, dtype, order)`，Python 调用 `registry.backend_capabilities(dtype, device="cpu", order=1)`。每项为名称、前向支持和指定正阶数的反向支持。extensions 按名字列出本注册表当前有效的扩展身份。形状、静态选项、批量和编译限制须用具体签名查询。见[自动生成的差距表](operator_matrix.md)。

- atan2(y, x) 和 hypot(y, x) 支持两端张量与标量形式。使用缩放后的坐标计算系数，避免平方溢出。在原点两个偏导均取 NaN。
- F32 与 F64 转换的切向转到目标精度，余切回到源精度，保留实际舍入。Rust 的 to_dtype 和 Python 的 astype 均适用。整数和半精度仍有单独的记录限制。
- meshgrid 与 cartesian_grid 支持 ij 和 xy。重复坐标按出现位置独立求导，广播的余切回到原坐标轴。独占填充保留负零，普通加法散射仍从正零开始。
- nan_to_num 屏蔽非有限位置的方向和种子。nan_sum、nan_mean、nan_min、nan_max 忽略 NaN，非空全 NaN 组导数为零。空归约的 sum 为零，mean 为 NaN，min 和 max 拒绝空组。
- matrix_copy 与对称秩一、秩二、秩 2k 更新以实际读取的三角形为准。独占写接口仍拒绝追踪张量。
- fmod、remainder、floor_divide、ceil、floor、round、round_to、sign 和 trunc 保留不可微契约。任一数据位置带有轨迹时拒绝，包含分段内部与边界。显式关闭记录后可仅计算主值。abs 在零处取斜率 0，成对极值相等时各分一半，归约极值平均分给并列位置。重复索引按使用次数累加。
- 不可微索引和布尔掩码没有浮点切空间。统计计数和离散采样、量化与独占写分别按输出语义和存储所有权检查，均不能把缺失的浮点规则解释为零梯度。
