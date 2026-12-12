# 排序、选择与分位数的反向传播

[排序与分位数](../tensor/ordering.md)的 CPU F32、F64 输入支持一阶反传和两层函数求导。Rust 需开启 `autograd`。Python 使用同一套 Rust 规则。每个输出值沿前向选中的逻辑位置回传，索引为无历史 I64 张量。`argsort`、`argsort_last_dim` 和 `argtopk` 仅返回离散结果。

## 位置和并列值

| 操作 | 选择与梯度 |
| --- | --- |
| `sort`、`sort_with_indices` | 稳定排序，两种方向的 NaN 都排在最后。相等值和正负零按原位置排序。每个种子按逆排列回到原位置。 |
| `topk`、`topk_with_indices` | 截断点并列时优先靠前的元素。`sorted=False` 按输入顺序输出已选元素。未选位置的贡献为零，k 为零时整个输入梯度为零。 |
| `min_with_indices`、`max_with_indices` | 第一个极值位置接收全部种子。有 NaN 时选第一个 NaN。无索引的 `min` 和 `max` 有单独的并列值约定。 |
| `median`、`median_with_indices` | 对长度 n 的组取稳定升序中秩为 `(n-1)//2` 的元素，秩从零起计。全部种子给该位置，遇到 NaN 时给第一个 NaN。 |
| `quantile`、`percentile` | 使用线性插值，百分位 p 对应 q = p / 100。遇到 NaN 时给第一个 NaN 全部种子。 |

分位数的秩为 r = q(n−1)。令 w 为 r 的小数部分。按稳定升序把 (1−w)g 和 wg 分别给下、上两个秩对应的输入，即使两处的值相等也保留各自的权重。整数秩和端点只给一个位置全部种子。无穷值按数值大小参与选择，正负无穷之间插值的结果为 NaN，梯度仍遵循已选秩和插值权重。分位数输出和对应种子为 F64，按权重分配后转回输入 dtype。q、p、维度与排序选项均为常量。

并列处不保证经典导数存在。上述约定在反向传播中固定前向秩。对上游种子再求导时，按同样的索引读取外层方向。对输入本身的局部二阶贡献为零，后续非线性损失仍能通过种子产生非零二阶导数。

## 多轴约定

Rust 的 `median_dims`、`median_with_indices_dims`、`quantile_dims`、`percentile_dims` 接受有符号轴列表。Python 在对应原方法的 `dim` 参数中接受整数、序列或 `None`，默认值仍为 −1。`None` 按自然轴序归约全部轴，空列表将每个元素视为独立的一组，标量可用 `dim=None`。重复轴和长度为零的归约轴会报错。未归约维度可以为空。

计算时先保留未选轴的原顺序，再按参数顺序将选中轴合并为一个组。最后指定的轴变化最快。例如形状为 (2, 3, 4)，选轴 (2, 0) 时，组内坐标 (i₂, i₀) 对应扁平位置 2i₂ + i₀。这个顺序也决定并列值的先后。`keepdim=True` 在原来的每个选中轴上保留长度 1，梯度始终恢复到完整输入形状。

## 示例

```python
import numpy as np
from rivet import Tensor
from rivet.autograd import grad

x = Tensor([3., 3., 1., 2.], dtype="float64")
# 稳定降序取两项，两个相等元素各自接收对应的种子。
weight = Tensor([2., 5.], dtype="float64")
dx = grad(lambda t: (t.topk(2) * weight).sum())(x)
np.testing.assert_array_equal(dx.numpy(), [2., 5., 0., 0.])

# 中位数取较低的中间秩，50% 分位数在两个秩间插值。
np.testing.assert_array_equal(grad(lambda t: t.median())(x).numpy(), [0., 0., 0., 1.])
df = grad(lambda t: t.percentile(50))
np.testing.assert_array_equal(df(x).numpy(), [0.5, 0., 0., 0.5])
```

```rust
use rivet_core::{Device, Result, Tensor, autograd::grad};

fn main() -> Result<()> {
    let x = Tensor::arange(0f64, 24., &Device::Cpu)?.reshape([2, 3, 4])?;
    let (_, ids) = x.median_with_indices_dims(&[2, 0], false)?;
    assert_eq!(ids.to_vec::<i64>()?, [6, 6, 6]);
    let df = grad(|t| t.quantile_dims(0.5, &[2, 0], false)?.sum_all());
    let dx = df(&x)?;
    assert_eq!(dx.dims(), [2, 3, 4]);
    assert_eq!(dx.sum_all()?.to_scalar::<f64>()?, 3.);
    Ok(())
}
```

## 再现与成本

仅在需要反传时，值输出才额外请求选择位置。排序和带索引归约复用 gather 的伴随，每个输出保留一个 I64 位置。分位数每组保存两个 I64 位置，不需要在反向时重新排序。前向按行复用选择工作区，跨轴重排若无法表示为视图则可能产生一次连续化复制。所有位置快照均不持有原输入存储。

[Rust 测试](../../crates/rivet-core/tests/autograd/operators/autograd_ordering.rs)覆盖快照释放、带历史和无历史调用、极值种子与非连续方向。[Python 测试](../../tests/autograd/operators/test_autograd_ordering.py)使用稳定 NumPy 排序核对位置，在互异值上用 F64 中心差分检查方向导数和 Hessian 向量积，并与 PyTorch、JAX x64 交叉验证。不同框架可能选择不同的并列元素，边界测试按上述约定直接检查位置。
