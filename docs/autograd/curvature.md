# 矩阵自由曲率积与稀疏导数

Rust 入口位于 `rivet_core::autograd`，Python 入口位于 `rivet.autograd`。计算支持 CPU 实数 F32 和 F64，以单个 Tensor 为输入，允许任意阶数组以及非连续视图。需要把多个参数放入同一个向量时，可在模型回调内用视图切开并恢复形状。

## 曲率积

记 J 为模型在给定点的 Jacobian。CurvatureOperator 只保留线性化计划、残差和所需的概率，不保留完整 Jacobian、Hessian 或单位基。构造时调用一次模型，每次 apply 在独立工作区先求 Jv，再计算度量作用并调用转置。外层变换仍可对求值点和方向求导。

| 接口 | 模型的返回值 | 作用在方向 v 上的结果 |
| --- | --- | --- |
| gauss_newton_operator、gauss_newton_product | 残差数组 r | Jᵀ Jv，对应目标 ½ ‖r‖² |
| fisher_operator、fisher_vector_product，empirical | 每样本的对数似然向量，或一个标量 | Jᵀ Jv / N，各样本梯度外积的均值 |
| fisher_operator、fisher_vector_product，categorical | 最后一维为类别的 logits | 每样本 Jᵀ (diag(p) − p pᵀ) Jv 的均值，p 为该样本的 softmax |

Rust 以 FisherMetric::Empirical 或 FisherMetric::Categorical 选择度量，Python 通过 mode 选择，默认为 empirical。分类模式仅沿最后一轴归一化，把其他轴的元素数乘积作为样本数。全体样本为空或类别数为零时报错。对数似然的总和会丢失逐样本的梯度信息。计算经验 Fisher 时应保留样本轴。

```python
from rivet import Tensor
from rivet.autograd import gauss_newton_operator, fisher_vector_product

x = Tensor([1., 2.])
v = Tensor([3., -1.])
a = Tensor([[1., 2.], [-1., 1.], [2., 0.]])
op = gauss_newton_operator(lambda z: a @ z, x)
assert op(v).numpy().tolist() == [17., -2.]
result = fisher_vector_product(lambda z: a @ z, x, v, mode="categorical")
```

## 稀疏恢复

sparse_jacobian 展平输出为行、输入为列，按逻辑行主序排列。sparse_hessian 要求模型返回标量，以同样的方法恢复其梯度的 Jacobian。返回的 SparseDerivative 以 CSR 存储，values 可继续求导。matvec 和 transpose_matvec 接受与值存储同类型的扁平向量。to_dense 在分配前检查 max_bytes，Python 默认上限 1 GiB。

- 未给 pattern 时，取行列数中较小的一边逐个探测单位方向或种子，保留在当前点数值非零的条目。无须存放完整单位阵。此时 sweeps 等于 min(m,n)。若实际导数接近稠密，存储结果本身仍可能需要平方空间。
- 已知结构时，由 SparsityPattern 指定所有可能非零的位置。行指针长度为行数加一，从 0 开始，末项为条目数。每行的列下标须严格递增、无重复且不越界。对角结构可用 diagonal(n) 创建。已知结构保留当前数值恰为零的项，适合对这些值继续求导。
- 构造结构时同时检查行列邻接度。优先选择冲突较少的一侧，贪心着色后，同色方向在相反一侧的支撑集互不相交。每种颜色只需一次 JVP 或 VJP，按位置读取结果后恢复原始 CSR 顺序。着色可在不同求值点复用。对角阵只需一种颜色，三对角阵至多三种。
- 给定的结构属于调用契约。默认 verify=True 在非空问题中再用两个可复现的方向对照压缩结果与直接 JVP，sweeps 包含这两次探测。这个检查能发现常见遗漏，但无法证明整个定义域上的支撑集。verify=False 适合结构已由模型确定的情况。漏填非零位置会导致压缩冲突或遗漏。验证使用 F32 的 1e−4 或 F64 的 1e−10 绝对与相对容差。
- 普通调用的方向和结果按向量或 CSR 条目存储。外层求导可能保留各次扫描的中间结果。若导数会在当前点消失且仍需更高阶，务必给出结构上界。

```rust
use rivet_core::{Device, Result, Tensor};
use rivet_core::autograd::{sparse_hessian, SparsityPattern};

fn example() -> Result<()> {
    let x = Tensor::from_slice(&[2_f64, 3.], 2, &Device::Cpu)?;
    let pattern = SparsityPattern::diagonal(2)?;
    let h = sparse_hessian(|t| t.square()?.mul(t)?.sum_all(), &x, Some(&pattern), true)?;
    assert_eq!(h.values().to_vec::<f64>()?, [12., 18.]);
    assert_eq!(h.sweeps(), 3);
    Ok(())
}
```

```python
from rivet import Tensor
from rivet.autograd import sparse_hessian, SparsityPattern

x = Tensor([2., 3.])
h = sparse_hessian(lambda z: (z * z * z).sum(), x, pattern=SparsityPattern.diagonal(2))
assert h.values.numpy().tolist() == [12., 18.]
assert h.matvec(Tensor([1., 2.])).numpy().tolist() == [12., 36.]
```

## 数值和内存复验

[Rust 测试](../../crates/rivet-core/tests/autograd/applications/autograd_curvature.rs) 和 [Python 测试](../../tests/autograd/applications/test_autograd_curvature.py) 验证独立稠密参考、三对角和非方形映射、两类 Fisher、外层混合偏导、第三阶导数、空形状、结构及字节预算错误。分类 Fisher 另与固定目标分布的 JAX x64 交叉熵 Hessian 对照。

```bash
cargo test -j 8 -p rivet-core --features autograd --test autograd_curvature
source .venv/bin/activate
maturin develop --release -j 8
JAX_PLATFORMS=cpu python -m pytest -q tests/autograd/applications/test_autograd_curvature.py
python bench/autograd/autograd_curvature.py --cpu 6
```

[原始结果](results/curvature_cpu.jsonl) 包含 20 次独立进程的测量。每个子进程固定 CPU 6，Rayon、OpenBLAS 和 OMP 均为单线程，F64，预热 2 次后测 5 次。曲率积计时复用已建立的算子。稀疏恢复复用结构，计时包含一次函数追踪、一次着色方向和两个验证方向。残差为 x²，Hessian 的目标为 Σ x³。每个结果在计时后按独立公式核对，最大绝对误差 2.78e−17。下表为峰值进程 RSS，单位 KiB，包含解释器、依赖、输入和结果。稠密列按 n² × 8 估算，未申请相应大数组。

| n | Gauss–Newton | 经验 Fisher | 分类 Fisher | 稀疏 Jacobian | 稀疏 Hessian | 稠密 F64 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 52044 | 52388 | 52844 | 52860 | 53460 | 32 KiB |
| 4096 | 52280 | 52480 | 52920 | 52992 | 53604 | 128 MiB |
| 65536 | 54200 | 54360 | 56872 | 62008 | 62800 | 32 GiB |
| 262144 | 62388 | 62568 | 71320 | 87696 | 90420 | 512 GiB |

最大规模的五项中位耗时按表中顺序分别为 714、890、1315、20768、21784 µs。这个规模曲线对应对角结构，不能外推为任意稀疏问题的上限。
