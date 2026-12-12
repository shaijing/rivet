# 掩码选择和掩码归约

Rust 启用 `autograd`，Python 扩展默认启用。在 CPU 上追踪 F32、F64 数据，U8 掩码的任意非零字节表示选中。掩码不接收梯度。先广播数据与掩码，反向再把广播位置的贡献加回原输入。

| 方法 | 一阶反传 | 对种子再次求导 |
| --- | --- | --- |
| `mask_select` | 按逻辑行主序把一维种子写回选中位置，其他位置为零 | 以相同掩码选取方向分量 |
| `masked_sum` | 将种子沿归约轴扩展，只保留选中位置 | 沿相同轴执行掩码求和 |
| `masked_mean` | 按每组有效元素数均分种子。没有有效元素的组输出零，梯度也为零 | 对方向做相同的掩码均值 |

选点固定时，对输入本身的二阶项为零。上游若依赖输入，链式法则仍保留这部分导数。反向用条件选择排除无效位置，避免把 NaN 乘以零。空轴列表逐元素执行掩码操作，省略轴时归约所有维度。`keepdim=True` 保留归约轴。显式 VJP 的种子形状与结果完全一致。

```python
from rivet import Tensor
from rivet.autograd import grad

x = Tensor([[1., float("nan"), 3.]])
mask = Tensor([[0, 0, 1], [2, 0, 1]], dtype="uint8")
assert x.mask_select(mask).numpy().tolist() == [3., 1., 3.]
dx = grad(lambda t: t.masked_mean(mask, -1).sum())(x)
assert dx.numpy().tolist() == [[0.5, 0., 1.5]]
```

```rust
use rivet_core::{Device, Result, Tensor, autograd::grad};
fn main() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, f64::NAN, 3.], [1, 3], &Device::Cpu)?;
    let m = Tensor::from_slice(&[0u8, 0, 1, 2, 0, 1], [2, 3], &Device::Cpu)?;
    let dx = grad(|t| t.masked_mean(&m, Some(&[-1]), false)?.sum_all())(&x)?;
    assert_eq!(dx.to_vec::<f64>()?, [0.5, 0., 1.5]);
    Ok(())
}
```
