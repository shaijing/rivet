# 数学函数、概率与张量组合的梯度

Rust 使用 `rivet-core/autograd`，Python 扩展默认启用。以下接口沿用原来的前向计算。梯度支持 CPU F32 和 F64。按操作名和 dtype 调用 `supports_backward` 可查询一阶能力。

## 数学函数

| 操作 | 导数约定 |
| --- | --- |
| `abs`、`affine`、`elu`、`leaky_relu` | abs 在零点取 0，affine 乘以斜率，ELU 在零点取 alpha，LeakyReLU 在零点取负半轴斜率 |
| `powf`、`powi_scalar`、`powi`、`pow`、`broadcast_pow`、Python `**` | 对底数使用 p·x^(p−1)。浮点张量指数还会收到 x^p·log(x) 的梯度，整数指数没有梯度 |
| `log1p`、`expm1`、`sqrt`、`recip`、`rsqrt` | 使用实数域导数，奇点和无效输入沿用浮点无穷或 NaN |
| `sin`、`cos`、`tan` 及对应反函数，双曲函数及对应反函数 | 三角函数以弧度计，`deg2rad` 与 `rad2deg` 的梯度为对应比例 |
| `sigmoid`、`silu`、`softplus`、`erf`、`gelu`、`gelu_erf` | 两种 GELU 分别匹配前向的 tanh 近似和误差函数公式 |

[逐元素规则](../crates/rivet-core/src/autograd/rules/unary.rs)按输入和种子的逻辑顺序读取。普通反传在一次遍历中计算局部导数与上游梯度的乘积。嵌套求导会记录局部斜率与输入的关系，保留外层依赖。分段函数在不可微点采用表中约定，数值差分只对光滑点有效。

```python
from rivet import Tensor
from rivet.autograd import grad

x = Tensor(2., dtype="float64")
def cube(t):
    return t ** 3

assert grad(cube)(x).item() == 12.
assert grad(grad(cube))(x).item() == 12.
```

浮点指数需要求导时宜使用正底数。对零底数和正指数，指数方向返回零。对于 x⁰，底数方向返回零，包括 x 为零时。整数幂的反传保留整数指数奇偶性，特别处理最小有符号 32 位指数。

## 概率与归约

- `log_softmax` 直接使用稳定的对数概率。给定输出 y 和种子 g，梯度为 `g - exp(y) * sum(g, keepdim=True)`，沿前向指定轴求和。极小的概率下溢到零时无需再取对数。
- `masked_softmax` 仅让 U8 掩码非零的位置参与归约。未选中种子中的 NaN 和无穷大不会污染有效位置。全遮罩行梯度为零。
- `log_sum_exp` 在反向恢复被消去的维度，并乘以对应的 softmax。支持多个归约轴、保留维度和空批次。`cumsum` 的梯度按相反方向累加。

```rust
use rivet_core::{Device, Result, Tensor, autograd::grad};

fn main() -> Result<()> {
    let x = Tensor::from_slice(&[1000f64, -1000.], 2, &Device::Cpu)?;
    let dx = grad(|t| t.log_softmax(0)?.sum_all())(&x)?;
    assert_eq!(dx.to_vec::<f64>()?, [-1., 1.]);
    Ok(())
}
```

## 组合操作

- `cat` 和 `stack` 按输入位置记录边。反向时按区间或新轴索引切出对应梯度，同一个张量多次出现时贡献相加。`chunk`、`split`、`split_with_sizes` 和 `iter_dim` 保留各自的视图依赖。
- `repeat`、`repeat_dim`、`repeat_interleave`、`roll`、`roll_dims` 和 `flip` 按逻辑位置还原梯度。重复次数、索引与掩码属于常量。`take`、`embedding` 的重复索引会累加。`mask_fill` 仅向未填充的位置传递梯度。
- `diag`、`trace`、`tril`、`triu` 按偏移和三角区域返回贡献。空对角线产生同形零梯度。
- `einsum` 和 `tensordot` 复用对角线、置换、广播和矩阵乘法的反向规则。空收缩维度也保留输入依赖。涉及 [仅支持一阶的索引规则](autograd-higher.md) 时仍限制为一阶。

```python
from rivet import Tensor

x = Tensor([[1., 2.], [3., 4.]]).require_grad()
Tensor.einsum("ij,ji->", [x, x]).backward()
assert x.grad.numpy().tolist() == [[2., 6.], [4., 8.]]
```

尚未接入的路径包括排序与并列极值、整数除法及舍入、部分掩码归约、高级索引和量化。完整登记见[算子清单](../crates/rivet-core/tests/fixtures/autograd_inventory.txt)。
