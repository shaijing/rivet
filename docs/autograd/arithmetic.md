# 广播、四则运算和幂的一二阶梯度

CPU F32、F64 支持同形加减乘除、按尾轴广播的四则运算、负号、幂和两侧的标量运算。Rust 开启 `autograd` feature 后使用这些梯度，Python 运算符直接调用相应 Rust 接口。

| 运算 | Rust | Python |
| --- | --- | --- |
| 显式广播 | `x.broadcast_as(shape)`、`x.expand(shape)`、`x.broadcast_left(prefix)` | `x.broadcast_to(shape)` |
| 同形四则 | `add`、`sub`、`mul`、`div` | `+`、`-`、`*`、`/` |
| 自动广播 | `broadcast_add`、`broadcast_sub`、`broadcast_mul`、`broadcast_div` | 同一组运算符 |
| 与标量计算 | `add_scalar`、`sub_scalar`、`mul_scalar`、`div_scalar`、`rsub_scalar`、`rdiv_scalar`、`neg` | `x + c`、`c + x`、`x - c`、`c - x`、`x * c`、`c * x`、`x / c`、`c / x`、`-x` |
| 幂 | `powf`、`powi_scalar`、`powi`、`pow`、`broadcast_pow` | `x ** n`、`x.powi(n)`、`x.broadcast_pow(n)` |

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

对于 `x / y`，记上游梯度为 g，两个输入的梯度分别是 `g / y`、`-g*x/y²`。仅求分子梯度时保存分母即可。求分母梯度时还需保存分子，即使分子为常量。分母为零时遵循浮点运算的无穷大、符号零和 NaN 规则。对分母再求导得到 `2*g*x/y³`，与分子的混合偏导为 `-g/y²`。

## 幂的实数域约定

`x ** n` 的底数梯度为 `g*n*x^(n-1)`，浮点 Tensor 指数的梯度为 `g*x^n*log(x)`。指数为零时底数梯度为零。底数为零且指数为正时指数梯度为零。负底数的非整数幂和指数方向导数超出实数域，结果为 NaN。指数方向的混合偏导应在正底数处使用，此时两种求导顺序均为 `g*x^(n-1)*(1+n*log(x))`。

整数指数不求导。`powi` 保留整数奇偶性，包括 F32 无法精确表示的奇数以及最小有符号 32 位指数。`powi_scalar` 保留逐步平方的前向舍入，追踪时将整次运算记录为一个节点，避免反向依赖已经溢出或下溢的中间平方值。

## 缩放和舍入

[逐元素反向内核](../../crates/rivet-core/src/autograd/rules/arithmetic.rs)按逻辑顺序读取输入和种子。F32 先提升为 F64，在最终输出处转回原 dtype。乘除中间结果进入非正规范围时，[缩放计算](../../crates/rivet-core/src/autograd/rules/arithmetic/scaled.rs)将各因子的有效数与二进制指数分开，最后一次性恢复量级。幂运算还会补偿指数减一或减二的舍入误差，必要时把幂拆成八个相等的因子。嵌套求导保留底数、浮点指数和种子的外层依赖。该策略保护局部规则中的中间值，无法恢复传入前已经丢失的信息，也无法避免最终梯度本身超出 dtype 范围。

```python
from rivet import Tensor
from rivet.autograd import vjp

x = Tensor(1e-25, dtype="float32")
n = Tensor(3.0, dtype="float32")
g = Tensor(1e30, dtype="float32")
_, power = vjp(lambda t: t ** n, x)
assert abs(power(g).item() / 3e-20 - 1) < 2e-7

y = Tensor(1e20, dtype="float32")
_, quotient = vjp(lambda t: 1e-20 / t, y)
assert abs(quotient(g).item() / -1e-30 - 1) < 2e-7
```

[Python 回归](../../tests/autograd/operators/test_autograd_power_division.py)对已存储浮点数使用 90 位十进制精度计算参考值，非零极值检查符号，相对误差预算为 8 倍对应 dtype 的机器精度，绝对容差为零。平滑点的二阶偏导另与 PyTorch、JAX F64 和中心差分核对。[Rust 回归](../../crates/rivet-core/tests/autograd/operators/autograd_power_division.rs)覆盖广播、非连续种子和加权二阶导数。
