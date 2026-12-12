# 从已有计算图查询梯度

在 Rust 中启用 `rivet-core/autograd`。在 Python 中从 `rivet.autograd` 导入 `Gradients`、`gradients` 和 `backward_many`。这些操作使用已记录的图，无需再次运行前向函数。函数变换 `grad(f)`、`value_and_grad(f)`、`vjp(f, ...)` 继续使用临时输入身份。

| 用途 | Rust | Python | 对持久梯度槽的影响 |
| --- | --- | --- | --- |
| 查询标量可达的全部叶子 | `loss.gradients()?` | `loss.gradients()` | 保持原值 |
| 查询指定种子下的全部叶子 | `y.gradients_with(&seed)?` | `y.gradients(seed)` | 保持原值 |
| 按输入顺序查询叶子和中间值 | `gradients(&outputs, &inputs, &seeds, options)?` | `gradients(outputs, inputs, seeds, unused="error")` | 保持原值 |
| 一次累积多个输出 | `backward_many(&outputs, &seeds)?` | `backward_many(outputs, seeds)` | 成功后累加到所有可达叶子 |

## 从叶子集合取出梯度

`Gradients` 按逻辑 TensorId 查找。克隆句柄保留身份，独立创建的叶子和视图即使共享存储也有不同身份。集合只保存键和梯度，不依赖查询者持有原始输出。下例在清空集合后仍能使用先前读取的快照。

```python
from rivet import Tensor
from rivet.autograd import Gradients

x = Tensor(2., dtype="float64").require_grad()
y = x.detach().require_grad()
values = (x.square() + 3 * y).gradients()
assert isinstance(values, Gradients)
assert len(values) == 2 and x in values and y in values
old = values.get(x)
values.accumulate(x, x.ones_like())
assert values.remove(x).item() == 5
assert not values.contains(x) and values.get(x) is None
values.clear()
assert values.is_empty() and old.item() == 4
assert x.grad is None and y.grad is None
```

Rust 使用 `Gradients::new()` 或 `Gradients::default()`，Python 使用 `Gradients()`。两端均提供 `get`、`remove`、`contains`、`accumulate`、`clear`、`len` 和 `is_empty`。Rust 的 `get` 返回 `Option<&Tensor>`，需要跨修改保存快照时可克隆句柄。`remove` 返回 `Option<Tensor>` 并转移所有权。Python 的 `get` 和 `remove` 在键不存在时返回 None。

`accumulate(input, gradient)` 接受 F32 或 F64 键，梯度的形状、dtype 和设备须与键完全相同。第一份贡献直接存入，后续使用张量加法，失败时保留原条目。手动传入带历史的梯度时，加法遵循当前记录模式。Rust 通过可变借用修改集合。Python 每个集合使用独立互斥锁，允许多个线程累加。

## 查询非叶子与多根反传

每个输出都要有历史。Python 允许单个 Tensor 或一个序列。Rust 用空种子切片、Python 省略 seeds 或传空序列，可为所有标量输出使用隐式种子 1。显式种子序列应与输出等长，其中的 None 仅用于标量。非标量种子必须匹配对应输出的完整形状、dtype 和设备。

对于输出 yᵢ 和种子 gᵢ，一次查询给出各项 `Jᵢᵀ gᵢ` 之和。重复根的种子相加。若一个根同时是另一根的祖先，它自身的种子和下游贡献都会传入上游。重复目标按原顺序返回，查询中间梯度不会阻止传播到其父节点。下面 v 对 u 的梯度为 8，u 自身的种子为 1，所以 u 收到 9，x 收到 36。

```python
from rivet import Tensor
from rivet.autograd import backward_many, gradients

x = Tensor(2., dtype="float64").require_grad()
u = x.square()
v = u.square()
du, dx, du_again = gradients((u, v), (u, x, u))
assert (du.item(), dx.item(), du_again.item()) == (9., 36., 9.)
assert x.grad is None
backward_many((u, v))
assert x.grad.item() == 36. and u.grad is None
```

```rust
use rivet_core::{Device, Result, Tensor};
use rivet_core::autograd::{GradOptions, UnusedGrad, backward_many, gradients};

fn main() -> Result<()> {
    let x = Tensor::full(2f64, (), &Device::Cpu)?.require_grad()?;
    let u = x.square()?;
    let v = u.square()?;
    let outputs = [u.clone(), v];
    let inputs = [x.clone(), u, x.detach()];
    let options = GradOptions { unused: UnusedGrad::None };
    let result = gradients(&outputs, &inputs, &[], options)?;
    assert_eq!(result[0].as_ref().unwrap().to_scalar::<f64>()?, 36.);
    assert_eq!(result[1].as_ref().unwrap().to_scalar::<f64>()?, 9.);
    assert!(result[2].is_none() && x.grad()?.is_none());
    backward_many(&outputs, &[])?;
    assert_eq!(x.grad()?.unwrap().to_scalar::<f64>()?, 36.);
    Ok(())
}
```

## 未用输入与异常

`gradients` 接受非空的输出和输入集合。返回 Rust 的 `Vec<Option<Tensor>>` 或 Python 的 tuple。输入为未追踪的浮点张量，或在图中不可达时，采用下面的策略。

| Rust `GradOptions.unused` | Python `unused` | 结果 |
| --- | --- | --- |
| `UnusedGrad::Error`，默认 | `"error"` | Rust 返回 InvalidArgument，Python 抛出 ValueError |
| `UnusedGrad::None` | `"none"` | 对应位置返回 None |
| `UnusedGrad::Zero` | `"zero"` | 对应位置使用同形、同 dtype 和设备的零张量 |

无历史输出报告 NoGraph，错误的种子形状或 dtype 报告 SeedMismatch。所有根完成计算后，`backward_many` 才提交持久梯度。任何一次失败后均可复用原图。已有图查询返回去图结果，普通带历史的种子作为常量使用。嵌套函数变换和跨层逸出的临时种子不能用于直接查询。需要二阶导数时，使用[嵌套函数变换](autograd-higher.md)。

[Rust 回归](../crates/rivet-core/tests/autograd_gradients.rs)验证所有权、失败原子性与重复身份。[Python 回归](../tests/test_autograd_gradients.py)还覆盖并发访问、PyTorch 与 JAX 对照和中心差分。JAX 对照通过给中间值附加零扰动读取该节点的余切量。
