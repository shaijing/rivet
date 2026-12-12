# 条件选择、基础函数与激活的一阶梯度

在 Rust 中启用 `rivet-core/autograd`。Python 扩展默认启用。以下[反向规则](../crates/rivet-core/src/autograd/rules/activation.rs)适用于 CPU F32 和 F64。记输入为 x、输出为 y、上游梯度为 g。

| 入口 | 保存的前向值 | 返回的梯度 |
| --- | --- | --- |
| `mask.where_cond(a, b)` | 广播后的 U8 掩码 | 将 g 分配给选中的分支，另一个分支对应位置取 0。分别还原为 a 和 b 的形状。 |
| `x.exp()` | 普通反传且全部为正规值时保存 y，否则保存 x | `g * exp(x)` |
| `x.log()` | x | `g / x` |
| `x.relu()` | y | 非正位置取 0，其他位置取 g。正零、负零处的导数都是 0。 |
| `x.softmax(dim)` | y 或 x 及归一化轴 | `y * (g - sum(g * y, dim, keepdim=True))` |

对于有限输入，`exp` 和 `expm1` 在指数过大或过小时，将 `exp(x/8)` 的八个因子和种子一同缩放。例如 F64 的 `exp(-1000)` 输出已舍入为零，给定种子 10³⁰⁰ 后，梯度仍为约 5.07596×10⁻¹³⁵。这里使用实数函数的导数。求导不会改变前向返回值。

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

当所有概率均为正规值且小于 0.99 时，反传直接使用保存的 y。若加权和足以使减法溢出，则从正常概率的对数恢复相对输入并进入缩放分支。饱和或非正规输出直接保存输入，此时[缩放分支](../crates/rivet-core/src/autograd/rules/activation/softmax.rs)沿每条归一化轴，以最大输入位置的种子为基准计算加权差值。小概率乘上大种子后仍可参与梯度计算。对输入再次求导使用 `y * ((g - E[g]) * (h - E[h]) - Cov(g, h))`，其中 h 为外层种子，期望和协方差均按 y 加权。对内层种子求导仍使用同一个 softmax 雅可比矩阵。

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

`log_softmax`、`masked_softmax` 和 `leaky_relu` 的梯度规则及示例见[数学与概率算子](autograd-math.md)。
