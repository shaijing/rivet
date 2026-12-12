# 并行反向传播

默认按串行顺序执行。CPU 上独立分支较多且每个分支的数值计算足够大时，可在调用反传的线程上启用并行调度。作用域覆盖 `backward`、`backward_many`、直接梯度查询、`grad` 及可复用的 VJP。前向图可以在进入作用域之前构建。

## Python

```python
from rivet import Tensor
from rivet.autograd import backward_many, gradients, parallel_backward

a = Tensor(2.).require_grad()
b = Tensor(3.).require_grad()
z = a * b
roots = (z + a, z - b)
with parallel_backward(workers=4, deterministic=True):
    da, db = gradients(roots, (a, b))
    assert (da.item(), db.item()) == (7., 3.)
    assert a.grad is None and b.grad is None
    backward_many(roots)
assert (a.grad.item(), b.grad.item()) == (7., 3.)
```

Python 的 `parallel_backward()` 默认创建 4 个 worker。参数 `workers` 必须为正，1 使用普通串行路径。嵌套的 `with parallel_backward(1)` 可暂时关闭外层并行，离开后恢复原设置。

## Rust

开启 `rivet-core/autograd`。可用 `parallel_backward` 包裹一个返回 `Result` 的闭包，也可以在当前线程保留 `ParallelGuard::new(options)?` 直到所需作用域结束。`ParallelOptions::default()` 使用 1 个 worker 和确定性累加。

```rust
use rivet_core::{Device, Result, Tensor, autograd::{ParallelOptions, backward_many, parallel_backward}};

fn main() -> Result<()> {
    let a = Tensor::full(2f64, (), &Device::Cpu)?.require_grad()?;
    let b = Tensor::full(3f64, (), &Device::Cpu)?.require_grad()?;
    let product = a.mul(&b)?;
    let roots = [product.add(&a)?, product.sub(&b)?];
    let options = ParallelOptions { workers: 4, deterministic: true };
    parallel_backward(options, || backward_many(&roots, &[]))?;
    assert_eq!(a.grad()?.unwrap().to_scalar::<f64>()?, 7.);
    assert_eq!(b.grad()?.unwrap().to_scalar::<f64>()?, 3.);
    Ok(())
}
```

## 执行和错误语义

[图调度器](../../crates/rivet-core/src/autograd/engine/parallel.rs)统计每个节点还有多少条下游边未完成。重复边分别计数。每轮把所有已就绪的节点分给作用域内的 Rayon 线程池，只有一个就绪节点时直接在协调线程处理。共享父节点收齐贡献后只执行一次反向规则。图调度的工作线程数和矩阵乘法等内核自身的并行度是两个不同的参数。内核使用 Rayon 时可能共享当前池，外部 BLAS 库还可能自行创建线程。

- `deterministic=True` 按串行反向遍历的顺序合并每个父节点的贡献，同时保留同一子节点的重复参数顺序。这使图层的浮点累加顺序与 worker 完成时间无关。仍需保证底层数值内核及用户回调的确定性。
- `deterministic=False` 按当前轮的完成次序合并贡献。浮点加法顺序变化可能影响末位，尤其是数量级相差较大或相互抵消的项。
- 同一节点的 hook 仍依注册顺序运行，不同节点上的 hook 和自定义回调可能并发运行。回调应避免依赖执行顺序，不能重入另一次反传。Python 回调仍需获取 GIL。
- 若有节点失败，调度器停止向上游传播，并等待已经执行的工作结束。只有整次反传成功后，协调线程才会按 TensorId 的固定顺序锁定并更新叶子与 `retain_grad` 指定的中间梯度槽。已有梯度快照不变。回调已产生的外部副作用不会回滚。
- 设置是线程局部的。不同调用者线程可以并行使用同一张图或同一个 pullback，各自拥有梯度工作区。反复调用时，建议围绕整个循环建立一次作用域，避免每步重建线程池。

## Release 计时与内存

[基准脚本](../../bench/autograd/autograd_parallel.py)为每个配置启动独立进程，并将 `RAYON_NUM_THREADS`、`OMP_NUM_THREADS` 和 `OPENBLAS_NUM_THREADS` 设为 1。使用普通逐元素正弦内核，计时对象为缓存计划的重复 VJP，排除建图、线程池创建、预热及对照验证。每种配置独立运行三次，每次取七轮中位数，每轮三次调用，下表再取三次中位数，单位为微秒。

```bash
maturin develop --release -j 12
python bench/autograd/autograd_parallel.py --cpus 0 1 2 3 7 8 9 10
python bench/autograd/autograd_parallel.py --cpus 0 1 2 3 7 8 9 10 --no-deterministic
```

本机使用 Intel Core Ultra 7 270K Plus，F64，CPU 集合如上。共享图从同一个中间值分出 16 条链，独立图有 16 个输入及各自独立的输出，分支均连续计算 4 次正弦再求和。每条链的向量宽度为 32,768，小图仅为 16。深链为 64 次串联的正弦。H 阶段提交 `333619e` 的串行基线使用相同脚本的 `--serial-only`。

| 图 | H 串行 | 当前串行 | 1 worker | 2 workers | 4 workers | 8 workers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 共享 | 9,407.362 | 9,415.848 | 9,419.458 | 5,244.339 | 4,128.847 | 2,675.147 |
| 独立 | 9,896.736 | 9,919.305 | 9,897.985 | 5,007.294 | 3,693.978 | 2,287.622 |
| 小图 | 12.162 | 11.867 | 11.857 | 48.183 | 55.167 | 62.676 |
| 深链 | 7,948.312 | 7,936.646 | 7,946.455 | 7,952.928 | 7,947.650 | 7,944.201 |

上表采用确定性累加。与 1 个 worker 相比，8 个 worker 在共享图和独立图上分别提速约 3.52 倍和 4.33 倍。按完成次序累加时，8 个 worker 下这两组耗时分别为 2,560.983 和 2,411.805 微秒，收益因图而异。对于很小的张量，任务调度和同步的开销可能超过计算成本。深链每步只有一个就绪节点，基本没有可利用的图并行。

并行调度会同时保留若干分支的中间梯度。下表按上述方法取中位数，单位为 KiB。峰值增长为预热串行参考之后至并行计时结束的进程 VmHWM 差值。常驻增长为退出并行作用域后与进入前的 VmRSS 差值，图和参考结果仍保留，数值包括分配器保留页和线程资源。

| 图 | 1 worker 峰值增长 | 8 workers 峰值增长 | 1 worker 常驻增长 | 8 workers 常驻增长 |
| --- | ---: | ---: | ---: | ---: |
| 共享 | 392 | 19,872 | 256 | 17,456 |
| 独立 | 4,268 | 19,084 | 128 | 14,456 |
| 小图 | 0 | 680 | 0 | 760 |
| 深链 | 256 | 548 | 256 | 640 |

[Python 回归](../../tests/autograd/runtime/test_autograd_parallel.py)验证 worker 实际并发执行、相反根顺序下的并发提交、共享根、未用分支剪枝、重复边、回调重入、失败恢复和串行按位一致性。另以 PyTorch、JAX 及 F64 中心差分核对一阶与二阶结果。
