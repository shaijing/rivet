# 自定义反向规则与切向规则

CPU F32、F64 支持自定义 VJP 与 JVP。Rust 开启 `autograd`。输入是一个或多个位置 Tensor，输出至少包含一个 Tensor。输入输出可以有不同的形状和浮点 dtype。参数、种子和返回梯度按各自位置检查数量、形状、dtype 和设备。

## 自定义 VJP

用 `@custom_vjp` 包装函数，再调用 `defvjp(forward, backward)`。没有追踪输入或位于 `no_grad` 时直接调用原函数。追踪时 `forward(*inputs)` 返回一对值，分别为与原函数一致的输出和反传所需的保存值。规则内部可直接调用被装饰的函数获取普通前向值。

```python
from rivet import Tensor
from rivet.autograd import custom_vjp, grad, vjp

@custom_vjp
def pair(x, y):
    return x * y, x + y

def forward(x, y):
    return pair(x, y), {"x": x, "y": y}

def backward(saved, seed):
    u, v = seed
    return u * saved["y"] + v, u * saved["x"] + v

pair.defvjp(forward, backward, supports_higher_order=True)
x, y = Tensor(2.), Tensor(3.)
_, pb = vjp(pair, x, y)
dx, dy = pb((Tensor(4.), Tensor(-1.)))
assert (dx.item(), dy.item()) == (11., 7.)
assert grad(grad(lambda t: pair(t, t)[0]))(x).item() == 2.
```

- 输出可使用[与 VJP 相同的容器](vjp.md)。`backward(saved, seed)` 接收与输出同结构的种子，每次反传对同一个调用只执行一次。未被损失使用的输出得到同形零种子。重复输出先合并贡献。
- 反向函数按输入顺序返回一个梯度序列。某个位置为 None 表示该处的导数恒为零。单输入也可直接返回 Tensor 或 None。即使只查询部分参数，仍检查所有返回位置。失败时不发布部分叶子梯度。
- 默认只支持一阶反传。若保存值和反向公式保留可微依赖，而且反向公式对种子线性，可显式声明 `supports_higher_order=True`。此时保存的输入只携带外层历史，嵌套反传沿它继续求导。前向模式通过对反向公式的种子变量求转置得到切向。未声明时，二阶和前向求导会报告 `HigherOrderUnsupported`。
- 保存值可以包含 Tensor 及[参数树](parameter-trees.md)支持的纯配置。绑定在前向结束时快照容器结构，张量共享不可变存储。改变调用者的容器不会改变保存值。

Rust 的 `CustomVjp` 通过关联类型 `Saved` 保留具体的保存值类型，接口要求规则和值均满足 `Send + Sync + 'static`。可实现 `saved_bytes` 为图诊断提供逻辑保存字节数，未提供时返回零。

```rust
use rivet_core::{Device, Result, Tensor, autograd::{CustomVjp, custom_vjp, grad}};

struct Cube;
impl CustomVjp for Cube {
    type Saved = Tensor;
    fn forward(&self, p: &[Tensor]) -> Result<(Vec<Tensor>, Tensor)> {
        Ok((vec![p[0].square()?.mul(&p[0])?], p[0].clone()))
    }
    fn backward(&self, x: &Tensor, g: &[Tensor]) -> Result<Vec<Option<Tensor>>> {
        Ok(vec![Some(x.square()?.mul(&g[0])?.affine(3., 0.)?)])
    }
    fn supports_higher_order(&self) -> bool { true }
    fn saved_bytes(&self, x: &Tensor) -> usize { x.logical_bytes() }
}

fn main() -> Result<()> {
    let x = Tensor::full(2f64, (), &Device::Cpu)?;
    let cube = |x: &Tensor| Ok(custom_vjp(Cube, std::slice::from_ref(x))?.remove(0));
    assert_eq!(grad(cube)(&x)?.to_scalar::<f64>()?, 12.);
    assert_eq!(grad(grad(cube))(&x)?.to_scalar::<f64>()?, 12.);
    Ok(())
}
```

## 自定义 JVP

`@custom_jvp` 的 `defjvp` 接收一个纯函数。它的参数为原始值元组和方向元组，返回前向结果与同结构的方向导数。Rust 的 `CustomJvp` 分别实现 `forward` 与 `jvp`，后者只返回方向导数。反向模式在零方向处对切向公式做局部 VJP，不构造完整 Jacobian。

```python
from rivet import Tensor
from rivet.autograd import custom_jvp, grad, jvp

@custom_jvp
def square(x):
    return x.square()

@square.defjvp
def square_tangent(primals, tangents):
    (x,), (v,) = primals, tangents
    return square(x), 2 * x * v

x = Tensor(3.)
value, tangent = jvp(square, x, Tensor(2.))
assert (value.item(), tangent.item()) == (9., 12.)
assert grad(square)(x).item() == 6.
```

```rust
use rivet_core::{Device, Result, Tensor, autograd::{CustomJvp, custom_jvp, jvp}};

struct Square;
impl CustomJvp for Square {
    fn forward(&self, p: &[Tensor]) -> Result<Vec<Tensor>> {
        Ok(vec![p[0].square()?])
    }
    fn jvp(&self, p: &[Tensor], d: &[Tensor]) -> Result<Vec<Tensor>> {
        Ok(vec![p[0].mul(&d[0])?.affine(2., 0.)?])
    }
}

fn main() -> Result<()> {
    let x = Tensor::full(3f64, (), &Device::Cpu)?;
    let v = Tensor::full(2f64, (), &Device::Cpu)?;
    let (_, dy) = jvp(|x| Ok(custom_jvp(Square, std::slice::from_ref(x))?.remove(0)), &x, &v)?;
    assert_eq!(dy.to_scalar::<f64>()?, 12.);
    Ok(())
}
```

切向公式必须对方向线性，并且方向不能脱离历史。追踪时会额外执行零方向及一对相反方向的数值探测，与规则在零方向处的线性化比较。探测可发现常量偏移、平方、单侧截断或意外 detach 等错误，有限次探测无法证明任意函数全局线性。使用 `gradcheck` 和 `gradgradcheck` 继续核对平滑点的一阶和二阶导数。切向规则可能执行多次，避免随机数、状态更新或依赖调用次数。

## 生命周期与开销

多输出调用共享一个逻辑根。各位置种子按区间汇入 F64 向量，由共同根按原 dtype 和形状还原，F32 转入 F64 无舍入损失。根前向使用零步幅视图，只有反传才为实际种子分配完整区间。大量独立输出会增加拼接和补零开销。单输出直接传递种子。

Python 绑定只在执行回调和处理容器时持有 GIL。图保留求导需要的回调，所以即使装饰器对象离开作用域，已创建的 pullback 仍可调用。**避免在回调闭包、可变状态或 Rust 保存值中反向持有该调用的输出图、pullback 或线性化对象**，此类跨语言强引用环可能无法被 Python 垃圾回收器发现。保存原始输入和前向中间值即可。回调异常保留原类型、对象和 traceback，退出后恢复线程的记录模式。

[Rust 回归](../../crates/rivet-core/tests/autograd/custom/autograd_custom.rs)与 [Python 回归](../../tests/autograd/custom/test_autograd_custom.py)覆盖混合 dtype、未使用输出、共享输入、方向和反向内积、异常恢复、并发复用、回调回收、嵌套求导及 PyTorch、JAX 数值对照。
