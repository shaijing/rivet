# 多输入函数求导

[一阶自动微分](autograd-recording.md)可以在一次前向和一次反向遍历中计算多个位置参数的偏导数。函数必须返回形状为 `()` 的浮点 Tensor。选中的输入为 CPU F32、F64 Tensor，也可以是包含这些张量的[参数树](autograd-parameter-trees.md)。直接求导无须先创建持久叶子。

## Python

整数 `argnums=0` 是默认选择，返回第一个位置参数的梯度。使用元组时，结果始终是按指定顺序排列的元组，包括只选一个位置的情况。位置从零开始计数，非 Tensor 配置参数也占用位置。关键字选项原样传给用户函数。要求导的参数必须按位置传入。

```python
from rivet import Tensor
from rivet.autograd import grad, value_and_grad

def loss(a, b, *, scale):
    return (a * b).sum() * scale

x = Tensor([2., -3.], dtype="float64")
y = Tensor([4., 1.], dtype="float64")
evaluate = value_and_grad(loss, argnums=(1, 0))
value, (dy, dx) = evaluate(x, y, scale=2.)
assert value.item() == 10.
assert dy.numpy().tolist() == [4., -6.]
assert dx.numpy().tolist() == [8., 2.]

only_x = grad(loss, argnums=0)
assert only_x(x, y, scale=2.).numpy().tolist() == [8., 2.]
```

## Rust

启用 `rivet-core` 的 `autograd` feature。`grad_wrt` 和 `value_and_grad_wrt` 接收形如 `Fn(&[Tensor]) -> Result<Tensor>` 的函数及参数位置，返回可重复调用的闭包。Rust 始终用 `Vec<Tensor>` 表示按位置排列的梯度。配置值可以由闭包借用。

```rust
use rivet_core::{Device, Result, Tensor, autograd::{grad_wrt, value_and_grad_wrt}};

fn main() -> Result<()> {
    let x = Tensor::from_slice(&[2f64, -3.], 2, &Device::Cpu)?;
    let y = Tensor::from_slice(&[4f64, 1.], 2, &Device::Cpu)?;
    let args = [x, y];
    let scale = 2f64;
    let loss = |xs: &[Tensor]| xs[0].mul(&xs[1])?.sum_all()?.mul_scalar(scale);
    let evaluate = value_and_grad_wrt(loss, [1, 0])?;
    let (value, grads) = evaluate(&args)?;
    assert_eq!(value.to_scalar::<f64>()?, 10.);
    assert_eq!(grads[0].to_vec::<f64>()?, [4., -6.]);
    assert_eq!(grads[1].to_vec::<f64>()?, [8., 2.]);
    let only_x = grad_wrt(loss, [0])?;
    assert_eq!(only_x(&args)?[0].to_vec::<f64>()?, [8., 2.]);
    Ok(())
}
```

两个入口都可以同时返回[辅助结果](autograd-aux.md)，例如训练中的预测值。

## 参数身份与错误

- `argnums` 必须非空，位置为互不重复的非负整数。构造变换时检查空选择和重复项，调用时在执行用户函数前检查位置是否越界及选中参数能否求导。
- 每次调用都为每个选中位置创建独立临时叶子。例如 `f(a, b) = sum(a * b)`，同时求 `f(x, x)` 的两份偏导会得到 `(x, x)`。对于单个参数的函数 `g(t) = f(t, t)`，两条路径累加，结果为 `2 * t`。
- 未选中的位置参数视为常量。未参与计算的选中参数得到与自身形状、类型、设备相同的零梯度。函数式求导不会更新原有叶子的梯度槽。
- [`vjp`](autograd-vjp.md) 保留单输入形式，也支持多个输入与结构化输出。多输入的 `grad` 和 `value_and_grad` 支持[二阶变换](autograd-higher.md)，包括对未选中位置的混合偏导。Python 回调抛错时保留原异常，下一次调用会创建独立的计算图。
