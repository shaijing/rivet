# 前向切向传播与可复用线性化

给定输入 x 和方向 u，`jvp` 同时返回 f(x) 和 J(x)u。输出轴沿用 f，方向必须逐项匹配输入形状、dtype 和设备。常量输出得到同形零切向量。输入别名按参数出现位置独立，重复使用同一个中间值时会合并所有方向贡献。

```python
from rivet import Tensor
from rivet.autograd import grad, jvp, linearize

x, y = Tensor(2.), Tensor(3.)
def f(a, b):
    return a*b, a+b

values, tangent = jvp(f, (x, y), (Tensor(1.), Tensor(-1.)))
assert tuple(t.item() for t in tangent) == (1., 0.)
_, push = linearize(f, x, y)
assert tuple(t.item() for t in push(y, x)) == (13., 5.)
assert jvp(grad(lambda a: a**3), x, y)[1].item() == 36.
```

```rust
use rivet_core::{Device, Result, Tensor, autograd::{jvp, linearize}};
fn main() -> Result<()> {
    let x = Tensor::full(2f64, (), &Device::Cpu)?;
    let h = Tensor::full(3f64, (), &Device::Cpu)?;
    let (y, dy) = jvp(Tensor::square, &x, &h)?;
    assert_eq!((y.to_scalar::<f64>()?, dy.to_scalar::<f64>()?), (4., 12.));
    let (_, push) = linearize(Tensor::square, &x)?;
    assert_eq!(push.apply_one(&h)?.to_scalar::<f64>()?, 12.);
    Ok(())
}
```

多输入版本 `jvp_many`、`linearize_many` 接收 Tensor 切片，回调按顺序返回 `Vec<Tensor>`。同名 `try_` 接口保留回调错误。还可使用 [Rust 参数树](rust-trees.md) 和 [Python 参数树](parameter-trees.md)。

## 执行方式与代价

1. 仅线性化层记录各操作输出的形状与精度。层标识随临时输入传递，回调只执行一次。前向计划引用不可变图，不保留回调。释放最后一个计划和图根时释放对应快照。
2. 每次调用按输入到输出的拓扑顺序传播切向量，最后一个使用者读完后释放该槽。矩阵乘法按 `dA @ B + A @ dB`，广播、视图和求和沿同一方向映射。对角与对称雅可比可直接复用乘积内核。统计量使用前缀或中心矩切向规则。
3. 内置原语直接计算切向量。拼接、堆叠和批量填充联合处理所有输入，未追踪的位置用广播零填充。对声明可高阶求导的 custom_vjp，在种子上转置其反向规则。checkpoint 按原随机流重放一次并传播方向。
4. 固定点线性化可以跨线程重复使用。嵌套线性化仅在相应父变换及其后代中有效。祖先层的方向参与外层求导。输入和方向的持久梯度槽保持原值。

[回归矩阵](../../tests/autograd/validation/test_autograd_forward.py)对 179 个入口验证 F64 两步长差分、内积恒等式、反向套前向、前向套反向和前向套前向。测试还覆盖回调释放、错误后重试和并发调用。

## 重复方向测量

`RAYON_NUM_THREADS=1 python bench/autograd/autograd_linearize.py --cpu 6 --runs 7`，Core Ultra 7 270K Plus，Release，F64，八层逐元素多项式后求和。每轮 100 次，表内是七轮中位数，单位 µs。

| 向量长度 | 构建并释放线性化 | 每次调用 jvp | 复用一次方向 |
| ---: | ---: | ---: | ---: |
| 16 | 12.62 | 17.31 | 4.18 |
| 512 | 14.71 | 23.50 | 7.50 |
| 4096 | 28.32 | 67.93 | 37.15 |

## 复用转置

`linearize(f, *xs)` 返回的线性化对象可以同时计算 Ju 和 Jᵀv。正向和转置共用一份计算图、执行计划与保存值。在 Python 中，`push.transpose(v)` 的 v 与函数输出树同结构，结果为按输入参数排列的元组。单参数也保留元组。Rust 提供 `transpose_one`、`transpose` 及 `TreeLinearization::transpose`。

```python
from rivet import Tensor
from rivet.autograd import linear_transpose, linearize

a = Tensor([[0., 1., 2.], [3., 4., 5.]], dtype="float64")
x = Tensor([0., 1., 2.], dtype="float64")
v = Tensor([1., -2.], dtype="float64")
_, push = linearize(a.matmul, x)
(dx,) = push.transpose(v)
assert dx.numpy().tolist() == [-6., -7., -8.]
assert linear_transpose(a.matmul, x)(v)[0].numpy().tolist() == dx.numpy().tolist()
```

```rust
use rivet_core::{Device, Result, Tensor, autograd::{linear_transpose, linearize}};
fn main() -> Result<()> {
    let x = Tensor::full(2f64, (), &Device::Cpu)?;
    let (_, push) = linearize(Tensor::sin, &x)?;
    let g = push.transpose_one(&x)?;
    assert!((g.to_scalar::<f64>()? - 2. * 2f64.cos()).abs() < 1e-12);
    let adjoint = linear_transpose(|t| t.mul_scalar(3f64), &x)?;
    assert_eq!(adjoint(&x)?.to_scalar::<f64>()?, 6.);
    Ok(())
}
```

独立入口 `linear_transpose` 要求调用者保证函数线性。Rust 另有 `linear_transpose_many` 和 `linear_transpose_tree`。当前使用具体 F32/F64 张量执行一次前向追踪，不能只提供形状和 dtype。对非线性函数应显式调用 `linearize` 选择线性化点。嵌套创建的线性化仅在所属父变换或其后代中有效。顶层线性化可跨线程重用，转置可对新种子求导。

## 单次调用的执行统计

Rust 的 `Linearization::apply_with_stats` 和 `TreeLinearization::apply_with_stats`、Python 的 `push.apply_with_stats(*directions)` 返回切向结果和 `JvpStats`。统计范围是本次计划，回调里的独立变换另计。direct 记录直接规则调用数，普通多输入规则按活跃输入边计数，联合规则只计一次。local_transposes 按执行顺序列出需要转置的自定义规则名。basis_rows 表示逐基收缩行数，内置前向执行器已移除逐基路径。显式构造稠密 Jacobian 时选择的方向数另计。

```python
from rivet import Tensor
from rivet.autograd import linearize

x = Tensor([1., 2., 3.])
_, push = linearize(lambda t: t[1:].square(), x)
dy, stats = push.apply_with_stats(x.ones_like())
assert dy.numpy().tolist() == [4., 6.]
assert stats.direct > 0
assert stats.local_transposes == [] and stats.basis_rows == 0
```
