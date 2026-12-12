# 极值与裁剪的梯度

CPU F32/F64 支持一阶和二阶函数变换。相等和选点按前向值判断，二阶求导时固定选择。若极值或裁剪位于损失的中间，仍须对传回的种子求导。

| 接口 | 一阶规则 |
| --- | --- |
| `min`、`max` | 在每个归约组中把种子均分给所有与结果相等的元素。正负零并列。前向传播 NaN 时，所有 NaN 平分。 |
| `min_with_indices`、`max_with_indices` | 仅前向实际选中的首个位置接收梯度，索引没有梯度。见[排序与分位数](autograd-ordering.md)。 |
| `minimum`、`maximum` | 胜出的一侧获得全部梯度，并列各一半。同一个值作为两个参数时两路相加。与 Rivet 的逐元素前向一致，只有一个 NaN 时选择另一侧，两者都是 NaN 时均分。 |
| `clamp_min`、`clamp_max`、`clamp` | 相等时输入接收梯度，越界时传给生效的边界。先应用下限再应用上限。下限大于上限时最终选择上限。NaN 沿逐元素选择规则，双方都是 NaN 时选择输入。 |

Python 归约的 `dim=None` 表示全轴，整数或序列可以使用负轴，空序列保留原值。空归约组会报错，组数为零时梯度仍保持输入形状。Rust 使用 `max_all`、`max`、`max_keepdim`、`max_dims` 和相应的 min 系列。能力查询分别使用 `max`、`min`。广播操作先按输出坐标选择，再归约到每个参数原来的形状。掩码仅保存选点，不持有输入图。

```python
from rivet import Tensor
from rivet.autograd import grad

x = Tensor([2., 3., 3.])
assert grad(lambda t: t.max())(x).numpy().tolist() == [0., 0.5, 0.5]
assert grad(lambda t: t.max_with_indices()[0])(x).numpy().tolist() == [0., 1., 0.]

lo = Tensor(2.)
hi = Tensor([2.5])
dx, dl, dh = grad(lambda a, b, c: a.clamp(b, c).sum(), (0, 1, 2))(x, lo, hi)
assert dx.numpy().tolist() == [1., 0., 0.]
assert dl.item() == 0. and dh.numpy().tolist() == [2.]
```

Rust 的 `clamp_tensor` 接受可广播的同 dtype Tensor 边界，至少指定一侧。原有标量接口仍可用。Python 的 `clamp` 支持单侧、混合 Tensor 和标量边界，`clamp_min` 与 `clamp_max` 也接受 Tensor。

```rust
use rivet_core::{Device, Result, Tensor, autograd::grad};
fn main() -> Result<()> {
    let x = Tensor::from_slice(&[-1f64, 0., 2.], 3, &Device::Cpu)?;
    let lo = Tensor::full(0f64, (), &Device::Cpu)?;
    let dx = grad(|v| v.clamp_tensor(Some(&lo), None)?.sum_all())(&x)?;
    assert_eq!(dx.to_vec::<f64>()?, [0., 1., 1.]);
    Ok(())
}
```
