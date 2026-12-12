# 向量范数、特征归一化和余弦相似度求导

Rust 开启 `rivet-core/autograd` 后，CPU F32、F64 支持以下入口的一阶反传和两层函数变换。Python 的 Tensor 方法和 `rivet.linalg.norm`、`rivet.linalg.norm_l1` 调用相同规则。前向参数见[向量统计](../tensor/linear.md)。

| 入口 | 输入与形状 | 反传约定 |
| --- | --- | --- |
| `norm()` | 所有元素的 L2 范数，标量输出 | 非零时返回 `g x / ‖x‖₂`，原点取零 |
| `norm_l1()` | 所有元素的绝对值之和 | 返回 `g sign(x)`，正负零处取零 |
| `vector_norm(dim, p, keepdim)` | 沿单轴归约，Python 允许负轴，保留维度时长度为 1 | 每个向量接收独立种子，按下表求导 |
| `normalize(dim, p, eps)` | 形状不变，p 必须为正 | 每个向量除以 `max(‖x‖ₚ, eps)` |
| `cosine_similarity(other, dim, eps)` | 先广播再沿单轴点积，移除该轴 | 两边分别按 L2 范数归一化并独立应用 eps。广播轴上的贡献归约回各自形状 |

## p 的取值与边界

`vector_norm` 接受非负 p，包括正无穷。负数、负无穷和 NaN 会报错。`normalize` 还拒绝 p 为零。`eps` 必须有限且非负。空向量的范数为零，空输入的梯度保留原形。标量使用 `norm` 或 `norm_l1`，无可供 `vector_norm` 归约的轴。

令 n 为向量的 p 范数，a 为选用的范数梯度。n 为零时取 a 和曲率均为零。其余约定如下。

| p | a | 二阶约定 |
| --- | --- | --- |
| 0 | 计数函数的局部导数取零 | 零 |
| 1 | 非零位置取符号 | 固定符号，曲率为零 |
| 正无穷 | 在所有绝对值达到最大值的位置按符号均分 | 固定选中集合与权重 |
| 其他正有限值 | 非零位置取 `sign(x) (abs(x) / n)^(p−1)`，零位置取零 | p 为 2 时保留零分量的二阶项。其余 p 在零分量上将对角幂项设为零 |

例如 `[2, -2, 0]` 的无穷范数梯度为 `[0.5, -0.5, 0]`。有限 p 在奇点的取值属于实现约定，尤其是 p 小于 1 时数学导数可不存在。p 为 0 时 NaN 也计为非零。其余 p 若某个输入为 NaN，则该组的一阶范数梯度为 NaN。p 为正无穷时，正负无穷的绝对值并列。有限 p 的无穷输入按浮点公式处理，例如 L2 范数的无穷分量产生 NaN。

## 归一化和二阶变换

设 `d = max(n, eps)`，`z = x / d`。在 n 大于或等于 eps 且 n 非零的分支，归一化对上游种子 g 的反传为 `(g − a (g·z)) / d`。当 n 小于 eps 时，分母视作常量，反传为 `g / eps`。当 n 与 eps 同时为零，沿用前向零向量约定并取零梯度。相似度对一侧的反传将另一侧的归一化值乘上输出种子，再代入上述公式。

[反向规则](../../crates/rivet-core/src/autograd/rules/vector.rs)保留输入和种子的外层依赖。对归一化反传再求导时，种子方向使用 `(u − z (a·u)) / d`。输入方向还包括范数曲率。在光滑的有限 p 分支，`n Hₙu = (p−1) (abs(z)^(p−2) u − a (a·u))`。归一化与余弦相似度的一阶和二阶结果均接受非连续种子。

计算以最大绝对值缩放向量，在 F64 中分别保留尺度、幂和及其 p 次方根。即使范数在目标精度中溢出，也能从输入恢复梯度。例如四个最大有限值组成的向量，L2 范数会溢出，梯度仍为四个 0.5。极小分量与大种子的乘除使用分离指数的路径。[Rust 回归](../../crates/rivet-core/tests/autograd/operators/autograd_vector.rs)与 [Python 回归](../../tests/autograd/operators/test_autograd_vector.py)覆盖这些极值、F64 两个步长的中心差分和 PyTorch、JAX 对照。对照只在光滑区域要求一致。PyTorch 的零阶计数范数不返回梯度，JAX 在部分零向量上的范数梯度可能为 NaN。

## 示例

下面对特征向量做归一化，以正样本的余弦距离训练。每一行对应一个样本。

```python
from rivet import Tensor
from rivet.autograd import grad

features = Tensor([[1., 2.], [-1., 1.]], dtype="float64")
positives = Tensor([[1., 0.], [0., 1.]], dtype=features.dtype)

def contrastive(t):
    z = t.normalize()
    return (1 - z.cosine_similarity(positives)).mean()

updated = features - 0.1 * grad(contrastive)(features)
assert contrastive(updated).item() < contrastive(features).item()
```

```rust
use rivet_core::{Device, Result, Tensor, autograd::grad};

fn main() -> Result<()> {
    let x = Tensor::from_slice(&[3f64, 4., 0., 0.], [2, 2], &Device::Cpu)?;
    let gradient = grad(|t| t.vector_norm(1, 2., true)?.sum_all())(&x)?;
    assert_eq!(gradient.to_vec::<f64>()?, [0.6, 0.8, 0., 0.]);
    Ok(())
}
```
