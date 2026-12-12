# 条件选择、基础函数与激活的一阶梯度

在 Rust 中启用 `rivet-core/autograd`。Python 扩展默认启用。以下[反向规则](../crates/rivet-core/src/autograd/rules/activation.rs)适用于 CPU F32 和 F64。记输入为 x、输出为 y、上游梯度为 g。

| 入口 | 保存的前向值 | 返回的梯度 |
| --- | --- | --- |
| `mask.where_cond(a, b)` | 广播后的 U8 掩码 | 将 g 分配给选中的分支，另一个分支对应位置取 0。分别还原为 a 和 b 的形状。 |
| `x.exp()` | y | `g * y` |
| `x.log()` | x | `g / x` |
| `x.relu()` | y | 非正位置取 0，其他位置取 g。正零、负零处的导数都是 0。 |
| `x.softmax(dim)` | y 和归一化轴 | `y * (g - sum(g * y, dim, keepdim=True))` |

## 条件选择

U8 中任意非零值都选择 a。比较结果可以直接作为条件，掩码没有梯度。条件选择允许两个分支和掩码各自广播。先对每个位置选择 g 或 0，再由[广播规则](autograd-arithmetic.md)还原每个输入的梯度形状。

```python
from rivet import Tensor
from rivet.autograd import grad

mask = Tensor([[1, 0, 1], [0, 1, 0]], dtype="uint8")
a = Tensor([[1.], [2.]], dtype="float64")
b = Tensor([3., 4., 5.], dtype="float64")
def loss(x, y):
    return mask.where_cond(x, y).sum()

da, db = grad(loss, argnums=(0, 1))(a, b)
assert da.numpy().tolist() == [[2.], [1.]]
assert db.numpy().tolist() == [1., 1., 1.]
assert mask.grad is None
```

条件选择可以阻止未选中的 NaN 或无穷大污染另一分支的梯度。两个分支都在选择前求值，各自的上游算子仍会执行自己的反向公式。例如对 `log(0)` 返回的零梯度继续求导，可能产生 `0 / 0`。涉及定义域时，应先用条件选择替换无效输入，再计算对数。

## Softmax

Rust 使用非负轴，Python 支持负轴且默认使用最后一轴。反向沿同一轴归约，保留维度以便广播。对有限输入和种子，沿该轴的梯度和应在舍入误差内为 0。空维保持原形。非有限输入沿用[概率归一化](tensor-numerics.md)的前向输出计算反向公式。

```rust
use rivet_core::{Device, Result, Tensor, autograd::vjp};

fn main() -> Result<()> {
    let x = Tensor::from_slice(&[0f64, 0., 1000., -1000.], [2, 2], &Device::Cpu)?;
    let (_, pullback) = vjp(|t| t.softmax(1), &x)?;
    let seed = Tensor::from_slice(&[1f64, 3., 4., 2.], [2, 2], &Device::Cpu)?;
    let dx = pullback.apply(&seed)?;
    assert_eq!(dx.to_vec::<f64>()?, [-0.5, 0.5, 0., 0.]);
    Ok(())
}
```

`log_softmax`、`masked_softmax` 和 `leaky_relu` 尚未提供反向规则。对带历史的输入使用这些入口时，记录模式返回 `BackwardUnsupported`。
