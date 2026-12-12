# 结构化线性代数、叉积与协方差的梯度

CPU F32 和 F64 支持一阶反传与嵌套二阶求导。Rust 启用 `rivet-core/autograd`，Python 的 `rivet.linalg` 在至少一个参数为 Tensor 时返回 Tensor，直接使用相同的 Rust 实现。

| Rust Tensor 方法 | Python |
| --- | --- |
| `triangular_solve`、`triangular_solve_with_options` | `linalg.triangular_solve` |
| `batch_triangular_solve`、`batch_triangular_solve_vector` | `linalg.batch_triangular_solve`、`linalg.batch_triangular_solve_vector` |
| `triangular_matmul`、`triangular_matmul_with_options`、`triangular_mv` | `linalg.triangular_matmul`、`linalg.triangular_mv` |
| `symmetric_matmul`、`symmetric_matmul_with_side`、`symmetric_mv` | `linalg.symmetric_matmul`、`linalg.symmetric_mv` |
| `cross`、`cov` | `x.cross(y, dim)`、`x.cov(dim, correction=...)` |

## 三角系统

先按 `upper` 选择矩阵 A 的存储三角，再按 `transpose` 决定是否转置，得到 M。`unit_diagonal` 将对角线视为常数 1。未读取的存储位置可以含 NaN，梯度仍为零。非单位对角线含精确零时前向报奇异矩阵错误，批量版本另报告展平后的批次索引。

下表令 Y 为输出，G 为种子。逆矩阵符号仅表达数学关系，实际反传切换转置选项复用三角求解器。

| 方程 | B 的梯度 H | M 的梯度 |
| --- | --- | --- |
| MY = B | M⁻ᵀG | −HYᵀ |
| YM = B | GM⁻ᵀ | −YᵀH |
| Y = MB | MᵀG | GBᵀ |
| Y = BM | GMᵀ | BᵀG |

将 M 的梯度按前向选项转置回 A 的方向，再仅保留实际读取的三角。批量求解中，矩阵右端形状在左侧系统为 `[..., N, R]`，在右侧系统为 `[..., R, N]`。显式向量接口都接收 `[..., N]`。向量先提升为列或行，广播批轴后按矩阵求解，反向通过视图恢复向量与原批形状。嵌套求导保留解对输入的外层依赖，因此对 A 的一阶梯度再求导时，既包含转置求解项，也包含解本身的变化。

```python
from rivet import Tensor, linalg
from rivet.autograd import grad

a = Tensor([[2., float("nan")], [1., 3.]], dtype="float64")
b = Tensor([4., 5.], dtype="float64")
def objective(matrix, rhs):
    return linalg.triangular_solve(matrix, rhs).sum()

da, db = grad(objective, (0, 1))(a, b)
assert da.numpy()[0, 1] == 0.
assert abs(db.numpy()[0] - 1/3) < 1e-14
```

## 对称矩阵

对称矩阵只读一个三角形。设按普通矩阵乘法得到的完整矩阵梯度为 D。存储三角的非对角元素 `(i,j)` 接收 `D[i,j] + D[j,i]`，对角元素只接收 `D[i,i]`，另一半梯度为零。另一操作数的梯度直接复用同一侧的对称乘法。

```rust
use rivet_core::{Device, Result, Tensor, autograd::grad};

fn main() -> Result<()> {
    let a = Tensor::from_slice(&[2f64, f64::NAN, 1., 3.], [2, 2], &Device::Cpu)?;
    let x = Tensor::from_slice(&[4f64, 5.], 2, &Device::Cpu)?;
    let da = grad(|t| t.symmetric_mv(&x, false)?.sum_all())(&a)?;
    assert_eq!(da.to_vec::<f64>()?, [4., 0., 9., 5.]);
    Ok(())
}
```

## 向量和统计

对 `a × b`，两个输入分别接收 `b × G` 与 `G × a`。轴号按广播后的形状解释，该轴必须长 3。每个输入沿自己的扩展维度归约回原形状。

`cov` 沿指定轴观察 N 个样本，剩余轴中最后一轴代表变量，其余为批维。将观测轴移到倒数第二位，对每个变量先减去第一项，再去均值，得到中心化矩阵 C。协方差为 `CᵀC / (N - correction)`。内部使用可微的 F64 转换与矩阵运算，再转回原 dtype。梯度由 `C(G + Gᵀ)/(N - correction)` 经过相同的中心化投影与轴还原得到。单向量沿用[方差规则](statistics.md)，N 必须大于修正量。协方差内部的类型转换不改变公开 `to_dtype` 的求导限制。

[Rust 测试](../../crates/rivet-core/tests/autograd/transforms/autograd_structured.rs)覆盖两种求解方向、向量、广播、空批、忽略区域和奇异输入。[Python 测试](../../tests/autograd/transforms/test_autograd_structured.py)组合上下三角、左右侧、转置和单位对角线，对比解析公式、中心差分、PyTorch 与 JAX F64。
