# 多输入、多输出的向量雅可比积

给定 `f(x, y) = (x * y, x + y)`，分别为两个输出提供种子 v₁、v₂。对两个输入的梯度为

- dx = v₁ × y + v₂
- dy = v₁ × x + v₂

若输入经过广播，梯度还会沿广播轴求和，恢复为每个输入原来的形状。一般情况下，每个输入收到所有输出关于它的雅可比转置与各自种子的乘积之和。重复输出、一个输出同时是另一个的祖先、共享中间值都保留各自贡献。

## Python

`rivet.autograd.vjp(f, x, *args)` 返回前向结果和可重复使用的 `Pullback`。每个位置参数都是独立的求导输入，即使几个位置传入同一 Tensor。单个 Tensor 输入返回一个梯度 Tensor，[参数树](parameter-trees.md)输入返回同结构的梯度。多个输入按位置返回梯度元组。未参与计算的输入收到同形、同 dtype、同设备的零梯度。调用者已有的梯度槽保持不变。

```python
from rivet import Tensor
from rivet.autograd import Pullback, vjp

x, y = Tensor(2.0), Tensor(3.0)
outputs, pb = vjp(lambda a, b: (a * b, a + b), x, y)
assert isinstance(pb, Pullback)
assert [t.item() for t in outputs] == [6.0, 5.0]
dx, dy = pb((Tensor(4.0), Tensor(-1.0)))
assert (dx.item(), dy.item()) == (11.0, 7.0)
assert [t.item() for t in pb((Tensor(0.0), Tensor(1.0)))] == [1.0, 1.0]

# 只有一个标量 Tensor 输出时可以使用隐式种子 1。
_, scalar = vjp(lambda a, b: a * b, x, y)
assert [g.item() for g in scalar.apply_scalar()] == [3.0, 2.0]
_, single = vjp(lambda a: a.square(), x)
assert single.apply_scalar().item() == 4.0
```

输出可以由 Tensor、内置 tuple、list 和字符串键 dict、collections.OrderedDict 嵌套组成。至少需要一个 Tensor 叶子。容器中的 None 可作为静态字段的占位符，种子对应位置也应为 None，因此可以直接使用 `vjp(grad(f), params)`。输出结构必须无环，和辅助结果一样，容器嵌套最多 64 层。种子匹配每一层容器类型、长度和键集合。返回的字典沿用前向插入顺序，种子字典通过键匹配。结构化输出即使只有一个标量也需显式提供同结构的种子。

```python
from rivet import Tensor
from rivet.autograd import vjp

def features(t):
    z = t.square()
    return {"elements": [z, t], "total": z.sum()}

x = Tensor([2.0, 3.0], dtype="float64")
out, pb = vjp(features, x)
seed = {"total": Tensor(1.0), "elements": [Tensor([1.0, 0.0]), Tensor([2.0, 1.0])]}
assert pb(seed).numpy().tolist() == [10.0, 7.0]
```

容器或叶子类型错误会触发 `TypeError`，长度或键集合不一致会触发 `ValueError`。每个种子的形状、设备和 dtype 必须与对应输出一致，Rust 对不匹配的种子报告 `AutogradError(kind="SeedMismatch")`。一次失败后仍可用正确的种子重新调用。

## Rust

开启 `rivet-core/autograd`。单输入单输出仍可调用 `vjp`，返回 `Pullback`。`vjp_many` 使用有序的 Tensor 切片和向量，返回 `MultiPullback`。只含一个输入和一个输出时，可以用 `into_single()` 取得原来的 `Pullback`。

```rust
use rivet_core::{Device, Result, Tensor, autograd::{vjp_many, vjp_structured}};

fn main() -> Result<()> {
    let scalar = |x: f64| Tensor::full(x, (), &Device::Cpu);
    let args = [scalar(2.)?, scalar(3.)?];
    let (_, pb) = vjp_many(
        |p| Ok(vec![p[0].mul(&p[1])?, p[0].add(&p[1])?]),
        &args,
    )?;
    let grads = pb.apply(&[scalar(4.)?, scalar(-1.)?])?;
    assert_eq!(grads[0].to_scalar::<f64>()?, 11.);
    assert_eq!(grads[1].to_scalar::<f64>()?, 7.);

    let (_, tree) = vjp_structured(
        |p| Ok((p[0].mul(&p[1])?, vec![p[0].add(&p[1])?])),
        &args,
    )?;
    let grads = tree.apply(&(scalar(4.)?, vec![scalar(-1.)?]))?;
    assert_eq!(grads[0].to_scalar::<f64>()?, 11.);
    assert_eq!(grads[1].to_scalar::<f64>()?, 7.);
    Ok(())
}
```

`vjp_structured` 返回的 `StructuredPullback<T>` 接受与输出同类型的种子。内置 `TensorTree` 实现包括 Tensor、一到六元组、数组、Vec、Option 和 BTreeMap。自定义容器的遍历顺序、种子校验和生命周期见 [Rust 结构化 VJP 协议](vjp-tree.md)。需要保留外部回调错误类型时，可使用 `try_vjp`、`try_vjp_many` 或 `try_vjp_structured`。

## 执行和生命周期

前向回调只运行一次。Python 绑定记录输出的容器描述，不保留回调和可变容器。修改已返回的容器不会改变种子契约。最外层的结果不带梯度历史，内部反传图和必要的数值快照由 pullback 持有。顶层 pullback 可跨线程复用，各次反传独立累加。嵌套的 pullback 必须在创建它的父变换内调用，历史的投影与释放见[二阶求导](higher.md)。

[Python 回归](../../tests/autograd/runtime/test_autograd_multi_vjp.py)验证位置别名、祖先输出、异常恢复、并发和回调释放。广播示例使用相同 F64 数据和非连续种子核对 PyTorch `autograd.grad`、JAX `vjp` 及中心差分。单输入的返回约定延续 Rivet 原有接口。JAX 的单输入 pullback 会返回一元组。

多次应用使用[可复用执行计划](legacy-execution.md)。同一组输出有多个方向时，可用 [`pb.batched`](batched.md) 按块处理前置种子轴。

顶层已缓存的 pullback 还可对新的显式种子求导，如 `grad(lambda g: pb(g).sum())(seed)`。嵌套创建的对象只允许在其父变换有效时使用，子层可传入当前层或祖先层的活跃种子。隐式种子不能借此跨层发起反传。持久槽与反向重入的保护不变。
