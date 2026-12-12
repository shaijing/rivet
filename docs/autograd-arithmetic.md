# 广播与四则运算的一阶梯度

CPU F32、F64 支持同形加减乘除、按尾轴广播的四则运算、负号，以及两侧的标量运算。Rust 开启 `autograd` feature 后使用这些梯度，Python 运算符直接调用相应 Rust 接口。

| 运算 | Rust | Python |
| --- | --- | --- |
| 显式广播 | `x.broadcast_as(shape)`、`x.expand(shape)`、`x.broadcast_left(prefix)` | `x.broadcast_to(shape)` |
| 同形四则 | `add`、`sub`、`mul`、`div` | `+`、`-`、`*`、`/` |
| 自动广播 | `broadcast_add`、`broadcast_sub`、`broadcast_mul`、`broadcast_div` | 同一组运算符 |
| 与标量计算 | `add_scalar`、`sub_scalar`、`mul_scalar`、`div_scalar`、`rsub_scalar`、`rdiv_scalar`、`neg` | `x + c`、`c + x`、`x - c`、`c - x`、`x * c`、`c * x`、`x / c`、`c / x`、`-x` |

## 每个输入恢复自己的形状

只有需要扩展的操作数才会新建广播视图。二元算子的反向结果与广播后的输出同形。每个视图在反向传播时独立归约新添的前置轴和被扩展的单例轴，然后恢复输入形状。单例轴从 1 扩到 0 时，对应输入位置的梯度为 0。若同一参数出现在不同输入位置，贡献在恢复原形后相加。

```python
from rivet import Tensor

x = Tensor([[2.], [4.]], dtype="float64").require_grad()
y = Tensor([1., 2., 4.], dtype="float64").require_grad()
loss = (x * y - x / y + y).sum()
loss.backward()
assert x.grad.numpy().tolist() == [[5.25], [5.25]]
assert y.grad.numpy().tolist() == [14., 9.5, 8.375]
```

```rust
use rivet_core::{Device, Result, Tensor};

fn main() -> Result<()> {
    let x = Tensor::from_slice(&[2f64, 4.], [2, 1], &Device::Cpu)?.require_grad()?;
    let y = Tensor::from_slice(&[1f64, 2., 4.], 3, &Device::Cpu)?.require_grad()?;
    let z = x.broadcast_mul(&y)?.sub(&x.broadcast_div(&y)?)?.broadcast_add(&y)?;
    z.sum_all()?.backward()?;
    assert_eq!(x.grad()?.expect("x").to_vec::<f64>()?, [5.25, 5.25]);
    assert_eq!(y.grad()?.expect("y").to_vec::<f64>()?, [14., 9.5, 8.375]);
    Ok(())
}
```

## 常量与除法

数值标量始终作为常量。希望对标量本身求导时可先构造形状为 `()` 的浮点 Tensor 并调用 `require_grad()`。Rust 数值标量须匹配 Tensor 的 dtype。Python 绑定按张量类型解析标量。

对于 `x / y`，记上游梯度为 g，分子梯度为 `g / y`，分母梯度按 `-g * ((x / y) / y)` 计算以避开直接平方分母导致的溢出。仅求分子梯度时保存分母值即可。求分母梯度时还需保存分子，即使分子为常量。分母为零时遵循浮点运算的无穷大、符号零和 NaN 规则。
