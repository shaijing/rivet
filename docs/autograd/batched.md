# 分块批量 VJP

一次前向后，可将多组种子交给同一个反向函数。对输出 `y`，种子的形状是 `[B, *y.shape]`，返回输入 `x` 的梯度形状为 `[B, *x.shape]`。第 i 行与单独使用第 i 组种子的反传一致，不在批轴求和。CPU F32 和 F64 均可用。

## Python

`pb.batched(seeds, *, chunk_size=None)` 默认每块最多 16 组种子。多输出使用与[普通 VJP](vjp.md)相同的树形，所有种子叶子的批轴长度一致。单输入得到一个 Tensor，多输入按位置得到元组。

```python
from rivet import Tensor
from rivet.autograd import vjp

x, y = Tensor(2.), Tensor(3.)
_, pb = vjp(lambda a, b: (a*b, a+b), x, y)
seeds = (Tensor([1., 0., 2.]), Tensor([0., 1., -1.]))
dx, dy = pb.batched(seeds, chunk_size=2)
assert dx.numpy().tolist() == [3., 1., 5.]
assert dy.numpy().tolist() == [2., 1., 3.]
```

## Rust

`Pullback::apply_batched` 接收单个种子 Tensor，`MultiPullback::apply_batched` 接收种子切片，`StructuredPullback::apply_batched` 接收与[输出结构](vjp-tree.md)同类型的树。第二个参数均为正整数块大小。下例用单位矩阵的两行作为种子，得到逐元素平方的雅可比矩阵。

```rust
use rivet_core::{Device, Result, Tensor, autograd::vjp};

fn main() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2.], 2, &Device::Cpu)?;
    let (_, pb) = vjp(Tensor::square, &x)?;
    let seeds = Tensor::from_slice(&[1f64, 0., 0., 1.], [2, 2], &Device::Cpu)?;
    let rows = pb.apply_batched(&seeds, 1)?;
    assert_eq!(rows.to_vec::<f64>()?, [2., 0., 0., 4.]);
    Ok(())
}
```

## 校验与生命周期

每个种子的尾部形状、设备和 dtype 都必须匹配输出。B 为零时返回对应的空批，仍检查所有种子以及嵌套变换的生命周期。块大小可超过 B。非连续输入与种子按逻辑顺序读取。错误不会更新持久梯度槽，不影响同一反向函数的下一次调用。

[执行器](../../crates/rivet-core/src/autograd/transform/batched.rs)在 Rust 内分块准备种子视图，各行顺序复用同一个反传计划。最外层调用把每行结果直接写入最终对齐分配，不保留全部逐行梯度。块大小主要限制同时存活的种子视图数，完整输出仍占 B 份梯度空间。嵌套求导使用可微的堆叠与拼接来保留外层历史，额外空间还包括所需的计算图。该接口不保证并行执行。

## 本机测量

以 `maturin develop --release -j 12` 构建，执行 `RAYON_NUM_THREADS=1 python bench/autograd/autograd_batched.py --cpu 4 --batch 64 --width 4096 --runs 7`。按行调用与分块模式都生成两个完整梯度批。每种模式在独立进程中运行，计时不含前向与逐行一致性检查。以下为同机对照的一次测量，时间取 7 轮中位数，峰值增长为测量前后进程 VmHWM 的差，含分配器开销。

| dtype | 宽度 | Python 逐行调用再堆叠，µs | 每块 16 组，µs | 逐行峰值增长，KiB | 分块峰值增长，KiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| F32 | 16 | 69.435 | 36.990 | 152 | 196 |
| F64 | 16 | 67.306 | 37.206 | 176 | 208 |
| F32 | 4,096 | 1,082.983 | 726.748 | 4,576 | 2,016 |
| F64 | 4,096 | 2,167.974 | 1,493.563 | 8,824 | 4,120 |
| F32 | 65,536 | 20,794.645 | 14,576.059 | 70,488 | 32,316 |
| F64 | 65,536 | 42,579.965 | 41,974.432 | 141,024 | 64,460 |

[基准脚本](../../bench/autograd/autograd_batched.py)还比较块大小 1、4、64 和结果释放后的进程常驻内存。宽度为 16 时，当前配置的分块模式峰值增量略高。宽度为 65,536 的 F64 用例中，时间差较小，主要收益是减少峰值占用。数据规模、缓存和分配器都会影响结果。测试见 [Rust](../../crates/rivet-core/tests/autograd/transforms/autograd_batched.rs) 和 [Python](../../tests/autograd/transforms/test_autograd_batched.py)。
