# 符号零和无切空间

`linearize_symbolic` 允许在同一参数树中传入浮点张量、整数索引和 U8 掩码。正向返回值保留原类型。切向与余切由对应的参数位置给出形状、精度和设备。普通 `linearize` 和 `jvp` 保留原有的浮点张量契约。

| Rust | Python | 语义 |
| --- | --- | --- |
| `Tangent::Value(t)` | Tensor | 一条实际方向，即使数值全零也执行规则，保留外层依赖 |
| `Tangent::Zero` | `Tangent.Zero` | F32 或 F64 空间中的符号零，无需分配该形状的存储 |
| `Tangent::NoTangent` | `Tangent.NoTangent` | 整数、U8 掩码和索引的唯一合法切向，等价于 JAX 的 float0 槽 |
| `Tangent::Unused` | `Tangent.Unused` | 反向返回，浮点参数与全部输出均无路径。作为新方向时按 Zero 处理 |
| `Tree::Static(Config::None)` | None | 静态容器字段不进入切向量列表 |

常量或 `detach()` 输出的切向是 Zero。若一个参数只通过 `detach()` 参与计算，转置对它返回 Unused。若输入可达，但本次所有相关种子为 Zero，则返回 Zero。没有根据浮点值是否为零判断连通性。当前仅 F32、F64 可直接追踪，F16、BF16 仍须先提升。

```python
from rivet import Tensor
from rivet.autograd import Tangent, linearize_symbolic

x = Tensor([2., 4., 5.], dtype="float64")
ids = Tensor([2, 0, 2], dtype="int64")
_, push = linearize_symbolic(lambda t, i, unused: t.index_select(i, 0), x, ids, x)
assert push(Tangent.Zero, Tangent.NoTangent, x) is Tangent.Zero
dx, di, unused = push.transpose(x)
assert dx.numpy().tolist() == [4., 0., 7.]
assert di is Tangent.NoTangent and unused is Tangent.Unused
```

```rust
use rivet_core::{Device, Result, Tensor, autograd::{Tangent, linearize_symbolic_many}};
fn main() -> Result<()> {
    let x = Tensor::full(3f64, (), &Device::Cpu)?;
    let i = Tensor::full(2i64, (), &Device::Cpu)?;
    let (_, linear) = linearize_symbolic_many(
        |p| Ok(vec![p[0].square()?, p[1].clone()]), &[x, i]
    )?;
    let dy = linear.apply(&[Tangent::Zero, Tangent::NoTangent])?;
    assert!(matches!(dy.as_slice(), [Tangent::Zero, Tangent::NoTangent]));
    Ok(())
}
```

一次性接口是 Python `jvp_symbolic`、Rust `jvp_symbolic_many` 和 `jvp_symbolic_tree`。Rust `linearize_symbolic_tree` 接收 `Tree`，转置和正向使用 `Tree<Tangent>`。Python 中多个参数用元组表示，转置总是返回输入元组。静态字段传 None。Rust 也允许重复相同的静态配置。方向与种子不匹配会在应用时出错，原计划可以再次使用。

全零分支跳过导数规则。包含活跃方向的自定义回调仍使用原 Tensor 接口，缺失方向用标量零广播。自定义 JVP 的初始线性检查仍执行。标记本身没有可算术运算的张量值。
