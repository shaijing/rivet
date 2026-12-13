# 抽象值、切空间与符号形状

[目录](README.md) · [SSA 与冻结计划](ir.md) · [控制流](control.md)

## 从 SSA 值读取类型

`TensorSpec` 描述具体形状、元素类型和设备。`ValueType` 表示张量、索引、效果令牌或随机键。Rust 的 `Program::values()` 和 `FrozenProgram::values()` 返回带有 `ty` 和 `producer` 的值表。Python 使用 `p.values[i].value_type` 和 `p.values[i].tangent_type`。值 ID 可以从 `p.operations` 的各个结果位置取得。

| 主值 | 切空间 | 说明 |
| --- | --- | --- |
| F16、BF16、F32、F64、C64、C128 | Tensor | 保留主值的形状和浮点或复数类型 |
| Bool、U8、U32、I16、I32、I64 | Float0 | 保留形状，没有可独立变化的方向 |
| Index | 标量 Float0 | 整数位置 |
| Token、RandomKey | NoTangent | 没有张量切空间 |

Pliron 可保存以上 12 种元素类型。CPU 解释器使用 Rivet `Tensor` 的 9 种实际存储类型。Bool、C64 和 C128 可用于抽象推断，不能直接特化为 `TensorSpec`。现有比较操作仍返回数值掩码。CPU 原生编译支持整数和 F32、F64，拒绝半精度和浮点到整数的原生转换。各操作仍须满足自身的类型规则，例如整数可以求和，不能直接求对数。eager 模式的梯度记录限制不变。

`Primitive.abstract_eval` 返回结果类型和形状约束。弱标量可采用同一运算中强类型操作数的精度。显式转换会固定结果类型。

```python
from rivet.autograd import ElementType, Primitive, ValueType

x = ValueType.tensor(("B", 3), ElementType.F32)
k = ValueType.tensor((), "float64", weak_type=True)
result = Primitive("add").abstract_eval(x, k)
assert result.value == x
assert result.value.specialize({"B": 5}).shape == (5, 3)
assert ValueType.random_key().tangent_type.kind == "no_tangent"
```

## 不传递整数方向

`jvp_compact()` 和 `vjp_compact()` 使用平坦的张量位置。JVP 接收全部主值输入，再接收可微输入的方向，返回全部主值输出和可微输出的方向。VJP 接收全部主值输入，再接收可微输出的种子，仅返回可微输入的梯度。原有 `jvp()`、`vjp()` 和 `grad()` 保留树结构与位置，离散位置的导数使用同形零张量。整数和浮点之间的转换会截断该路径的梯度。

```python
from rivet import Tensor
from rivet.autograd import make_ir

x, n = Tensor(2.0), Tensor(3, dtype="int64")
p = make_ir(lambda x, n: (x * n, n), x, n)
assert p.values[1].tangent_type.kind == "float0"
product, index, direction = p.jvp_compact()(x, n, Tensor(4.0))
assert (product.item(), index.item(), direction.item()) == (6, 3, 12)
(dx,) = p.vjp_compact()(x, n, Tensor(4.0))
assert dx.item() == 12
```

## 绑定动态维度

先用一组满足约束的样例规格追踪，再用 `polymorphic` 声明各输入张量的符号形状。形状列表按张量叶子顺序排列。符号名必须至少在一个输入中单独出现。绑定时先收集符号，再检查加法、乘法、共享维度、广播、矩阵收缩及用户约束。维度运算和字节数计算检查溢出。

```python
from rivet import Tensor
from rivet.autograd import DimExpr, ShapeConstraint, TensorSpec, make_ir

b = DimExpr("B")
p = make_ir(lambda x, w: (x @ w).square(), TensorSpec((2, 3)), TensorSpec((3, 4)))
q = p.polymorphic([(b, 3), (3, 4)], constraints=[ShapeConstraint.divisible(b, 2)])
x = Tensor.ones((6, 3), dtype="float64")
w = Tensor.ones((3, 4), dtype="float64")
assert q.bind(x, w) == {"B": 6}
assert q.output_types[0].shape.evaluate({"B": 6}) == [6, 4]
assert q(x, w).shape == (6, 4)
assert max(q.memory_plan(x, w)) == 192
concrete = q.specialize(x, w)
assert concrete.compile()(x, w).shape == (6, 4)
```

Rust 和 Python 使用相同的检查与特化实现。

```rust
use rivet_core::{DType, Device, Result, autograd::*};

fn example() -> Result<()> {
    let x = TensorSpec::new([2, 3], DType::F64, Device::Cpu)?;
    let w = TensorSpec::new([3, 4], DType::F64, Device::Cpu)?;
    let p = make_ir(|a| Ok(vec![a[0].matmul(&a[1])?.square()?]), &[x, w.clone()])?;
    let b = DimExpr::from("B");
    let q = p.polymorphic(
        &[ShapeExpr(vec![b.clone(), 3.into()]), ShapeExpr::concrete(&[3, 4])],
        &[ShapeConstraint::Divisible(b, 2)],
    )?;
    let inputs = [TensorSpec::new([6, 3], DType::F64, Device::Cpu)?, w];
    assert_eq!(q.bind(&inputs)?["B"], 6);
    assert_eq!(q.specialize(&inputs)?.output_specs()[0].shape.dims(), [6, 4]);
    Ok(())
}
```

`memory_plan` 给出每个可复用执行槽的最大逻辑字节数。视图共享、分配器开销和原生内核工作区可能使实际内存占用与这些容量不同。运行时按绑定结果生成具体程序，无需再次执行用户追踪回调。重复执行同一形状时可以直接复用 `specialize` 返回的程序。

逐元素运算、矩阵乘、归约和转置按符号推断。显式 reshape 或 broadcast 的目标默认保持追踪时的形状。若目标也需变化，可用 `targets={result_id: (b, 3072)}` 指定相应结果的表达式，Rust 使用 `polymorphic_with_targets`。扫描支持符号序列长度，包括特化到零长度，单步形状仍需满足循环体签名。其他闭合区域及索引映射目前要求具体形状。
