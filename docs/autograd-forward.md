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

多输入版本 `jvp_many`、`linearize_many` 接收 Tensor 切片，回调按顺序返回 `Vec<Tensor>`。同名 `try_` 接口保留回调错误。还可使用 [Rust 参数树](autograd-rust-trees.md) 和 [Python 参数树](autograd-parameter-trees.md)。

## 执行方式与代价

1. 仅线性化层记录各操作输出的形状与精度。层标识随临时输入传递，回调只执行一次。前向计划引用不可变图，不保留回调。释放最后一个计划和图根时释放对应快照。
2. 每次调用按输入到输出的拓扑顺序传播切向量，最后一个使用者读完后释放该槽。矩阵乘法按 `dA @ B + A @ dB`，广播、视图和求和沿同一方向映射。对角与对称雅可比可直接复用乘积内核。统计量使用前缀或中心矩切向规则。
3. 对只实现了可微伴随的原语，在该节点局部转置线性映射。嵌套求导或终端数值规则无法直接转置时，按输出基方向逐行收缩局部导数，保留外层依赖。这类大输出原语可能需要多次计算，尤其是嵌套网格采样。不会对整个函数做有限差分。用 [Jacobian 与 Hessian](autograd-jacobian.md) 选择合适的变换方向。
4. 固定点线性化可以跨线程重复使用。嵌套线性化仅在相应父变换中有效。超过两层函数求导会报错。输入和方向的持久梯度槽保持原值。

[回归矩阵](../tests/test_autograd_forward.py)对 179 个入口验证 F64 两步长差分、内积恒等式、反向套前向、前向套反向和前向套前向。测试还覆盖回调释放、错误后重试和并发调用。

## 重复方向测量

`RAYON_NUM_THREADS=1 python bench/autograd_linearize.py --cpu 6 --runs 7`，Core Ultra 7 270K Plus，Release，F64，八层逐元素多项式后求和。每轮 100 次，表内是七轮中位数，单位 µs。

| 向量长度 | 构建并释放线性化 | 每次调用 jvp | 复用一次方向 |
| ---: | ---: | ---: | ---: |
| 16 | 12.62 | 17.31 | 4.18 |
| 512 | 14.71 | 23.50 | 7.50 |
| 4096 | 28.32 | 67.93 | 37.15 |
