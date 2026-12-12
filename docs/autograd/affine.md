# 融合矩阵乘法、批处理和 Gram 矩阵求导

Rust 启用 `rivet-core/autograd`。CPU F32 和 F64 支持下表各项的一阶与二阶反向求导。Python 使用 `rivet.linalg`，`outer` 也可直接对 Tensor 调用。纯 NumPy 输入仍返回只读数组。混用 NumPy 与 Tensor 时，NumPy 数据作为常量参与计算。

| Rust | Python | 计算方式 |
| --- | --- | --- |
| `x.outer(y)` | `linalg.outer(x, y)` 或 `x.outer(y)` | 向量外积 x yᵀ |
| `c.addr(x, y, alpha, beta)` | `linalg.addr(c, x, y, alpha=..., beta=...)` | βC + α x yᵀ |
| `c.addmv(a, x, alpha, beta)` | `linalg.addmv(c, a, x, ...)` | βc + α A x |
| `c.addmm(a, b, alpha, beta)` | `linalg.addmm(c, a, b, ...)` | βC + α AB |
| `a.batch_mv(x, transpose)` | `linalg.batch_mv(a, x, transpose=...)` | 每批计算 Ax，允许先转置矩阵 |
| `c.batch_addmv(a, x, alpha, beta, transpose)` | `linalg.batch_addmv(c, a, x, ...)` | βc + α Ax，按批次广播 A 和 x |
| `c.baddbmm(a, b, alpha, beta)` | `linalg.baddbmm(c, a, b, ...)` | 每批计算 βC + α AB |
| `c.addbmm(a, b, alpha, beta)` | `linalg.addbmm(c, a, b, ...)` | βC + α Σᵢ Aᵢ Bᵢ，求和覆盖所有批轴 |
| `c.batched_addmm(a, b, alpha, beta, reduce)` | `linalg.batched_addmm(c, a, b, ..., reduce=False)` | reduce 为真时调用 addbmm，否则调用 baddbmm |
| `a.gram(transpose)` | `linalg.gram(a, transpose=False)` | AAᵀ 或 AᵀA |
| `c.gram_update(a, transpose, alpha, beta, upper)` | `linalg.gram_update(c, a, ..., upper=False)` | β sym(C) + α Gram(A)，sym 只读选定的三角区域 |

Python 中 `alpha`、`beta` 默认为 1，`transpose` 和 `upper` 默认为 False，均为关键字参数。这些配置本身不求导。加数须与输出形状完全相同。矩阵的最后两个轴和向量的最后一个轴是数据轴，其余轴按尾轴对齐广播。归约批次的 addbmm 只接收二维加数。

## 梯度公式和视图

设 G 为输出的种子。对于 βC + α AB，加数收到 βG，A 收到 α GBᵀ，B 收到 α AᵀG。addbmm 将 G 扩展到每一批。每个操作数随后独立还原广播、转置和向量升维。向量乘法的矩阵梯度是 α Gxᵀ，外积的两个向量分别收到 α Gy 和 α Gᵀx。同一叶子出现在多个位置时，各项相加。

```python
from rivet import Tensor, linalg
from rivet.autograd import grad

a = Tensor.ones((2, 1, 2, 3), dtype="float64")
b = Tensor.ones((1, 4, 3, 2), dtype=a.dtype)
c = Tensor.ones((2, 2), dtype=a.dtype)

def loss(a, b, c):
    return linalg.addbmm(c, a, b, alpha=-0.5, beta=3).sum()

da, db, dc = grad(loss, (0, 1, 2))(a, b, c)
assert (da.shape, db.shape, dc.shape) == (a.shape, b.shape, c.shape)
assert da.sum().item() == -48 and db.sum().item() == -48
assert dc.sum().item() == 12
```

## Gram 的两条贡献

对 AAᵀ，A 的梯度为 (G + Gᵀ)A。对 AᵀA，梯度为 A(G + Gᵀ)。更新版本再乘以 α。G 无需对称。对于加数，选中的对角线只接收 βGᵢᵢ，严格三角区域接收 β(Gᵢⱼ + Gⱼᵢ)，另一侧为零。这与[对称矩阵规则](structured.md)共用同一投影。

```rust
use rivet_core::{DType, Device, Result, Tensor};

fn main() -> Result<()> {
    let a = Tensor::ones([2, 3], DType::F64, &Device::Cpu)?.require_grad()?;
    let c = Tensor::zeros([2, 2], DType::F64, &Device::Cpu)?.require_grad()?;
    let g = Tensor::from_slice(&[1f64, 2., 3., 4.], [2, 2], &Device::Cpu)?;
    c.gram_update(&a, false, 1., 3., true)?.backward_with(&g)?;
    assert_eq!(c.grad()?.unwrap().to_vec::<f64>()?, [3., 15., 0., 12.]);
    assert_eq!(a.grad()?.unwrap().to_vec::<f64>()?, [7., 7., 7., 13., 13., 13.]);
    Ok(())
}
```

## 边界与验证

- 系数按前向 dtype 舍入。零系数对应的分支返回同形零，不读取该分支的 NaN 或无穷数值。空批次或空收缩轴没有乘积贡献，仍保留有效的加数梯度。
- 对量级相反的极端系数和种子，[反向规则](../../crates/rivet-core/src/autograd/rules/affine.rs)可将系数提前作用于种子。若 Gram 的 G + Gᵀ 溢出，则分别计算两个矩阵乘积后求和。矩阵内积仍在原 dtype 中计算，不能保证所有动态范围和严重消减场景下的相对精度。
- 求导支持非连续输入、非连续种子以及复用同一参数。独占写入接口继续拒绝追踪输入。无需读取的乘数不会保存值快照。
- [Rust 回归](../../crates/rivet-core/tests/autograd/operators/autograd_affine.rs)检查显式解析式、共享参数、空批次和存储释放。[Python 回归](../../tests/autograd/operators/test_autograd_affine.py)逐项验证两个步长的 F64 一阶与二阶方向差分，并用 PyTorch 和 JAX 检查批量乘法与 Gram 组合的混合偏导。

## 性能复测

[基准脚本](../../bench/autograd/autograd_affine.py)使用 CPU 4、`RAYON_NUM_THREADS=1`、16×16 F32 矩阵、长度 16 的向量及 4 个批次。E 版 `93b0b0a` 运行 `--forward-only`。F 版使用相同前向输入，并对所有操作数构建 VJP，以全 1 种子复用反传。Intel Core Ultra 7 270K Plus、Rust 1.100.1，Release 构建。交替运行三次，每次对 7 组各 256 次调用取中位数，再取三次运行的中位数。单位为 µs。

| 操作 | E 前向 | F 前向 | F 构建 VJP | F 重复反传 |
| --- | ---: | ---: | ---: | ---: |
| outer | 0.284 | 0.283 | 0.815 | 0.854 |
| addmv | 0.224 | 0.232 | 0.940 | 0.858 |
| addr | 0.298 | 0.305 | 0.983 | 0.878 |
| addmm | 0.325 | 0.325 | 1.009 | 0.939 |
| batch_mv | 0.649 | 0.657 | 1.438 | 1.686 |
| batch_addmv | 0.808 | 0.774 | 1.839 | 1.690 |
| batched_addmm | 0.841 | 0.821 | 1.771 | 5.799 |
| batched_addmm，reduce=True | 1.024 | 0.997 | 1.969 | 6.669 |
| addbmm | — | 0.963 | 1.905 | 6.669 |
| baddbmm | — | 0.829 | 1.789 | 5.794 |
| gram | 0.429 | 0.440 | 0.841 | 0.761 |
| gram_update | 0.586 | 0.590 | 1.133 | 1.548 |

E 版无独立的 Python `addbmm`、`baddbmm` 入口，两个分支均通过 `batched_addmm` 测量。该组结果不代表更大矩阵、其他批次布局或线程配置。
