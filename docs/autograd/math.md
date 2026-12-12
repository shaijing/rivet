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

[逐元素规则](../../crates/rivet-core/src/autograd/rules/unary.rs)按输入和种子的逻辑顺序读取。普通反传在一次遍历中计算局部导数与上游梯度的乘积。嵌套求导对乘积 `g f′(x)` 分别记录输入 x 和上游梯度 g 的边。仅当外层需要对 x 求导时，才为二阶项保存 g。即使 x 为常量，外层仍能对 g 求导。分段函数在不可微点采用表中约定，数值差分只对光滑点有效。

```python
from rivet import Tensor
from rivet.autograd import grad

x = Tensor(2., dtype="float64")
def cube(t):
    return t ** 3

assert grad(cube)(x).item() == 12.
assert grad(grad(cube))(x).item() == 12.
```

下面的例子先对固定的 b 求导，再对闭包捕获的 a 求导。混合偏导为 cos(0.5)。[混合偏导回归](../../tests/autograd/transforms/test_autograd_mixed.py)还对照 PyTorch 和 JAX 的 F64 结果，覆盖反序参数、别名和转置种子。

```python
import math
from rivet import Tensor
from rivet.autograd import grad

z = Tensor(0.5, dtype="float64")
mixed = grad(lambda a: grad(lambda b: b.sin() * a)(z))
assert math.isclose(mixed(Tensor(2., dtype="float64")).item(), math.cos(0.5))
```

浮点指数需要求导时宜使用正底数。对零底数和正指数，指数方向返回零。对于 x⁰，底数方向返回零，包括 x 为零时。整数幂的反传保留整数指数奇偶性，特别处理最小有符号 32 位指数。

### 极值与精度

`recip`、`rsqrt`、`sqrt` 和 `log1p` 的反向运算把种子纳入乘除计算。中间值超出 F64 正规范围时，分开处理尾数与二进制指数，最后按目标 dtype 舍入。例如 F64 的 x 与 g 均为 10³⁰⁰ 时，`recip` 的梯度为 −10⁻³⁰⁰，`rsqrt` 的梯度为 −5×10⁻¹⁵¹。幂与除法参见[算术规则](arithmetic.md)。

[极值回归](../../tests/autograd/operators/test_autograd_extremes.py)以实际存储的输入和种子计算 80 位十进制参考值。有限非零样例分别检查符号和相对误差，F32 允许 3×10⁻⁷，F64 允许 3×10⁻¹⁵，绝对容差为零。无穷、NaN 和符号零单独验证。数字预算仅针对列出的样例。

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
- `einsum` 和 `tensordot` 复用对角线、置换、广播和矩阵乘法的反向规则。空收缩维度也保留输入依赖。嵌套反传中的索引与视图规则见[二阶函数求导](higher.md)。

```python
from rivet import Tensor

x = Tensor([[1., 2.], [3., 4.]]).require_grad()
Tensor.einsum("ij,ji->", [x, x]).backward()
assert x.grad.numpy().tolist() == [[2., 6.], [4., 8.]]
```

排序和并列极值见[归约与排序](support.md)。尚未接入的路径包括整数除法、舍入和量化。完整登记见[算子清单](../../crates/rivet-core/tests/fixtures/autograd_inventory.txt)。
