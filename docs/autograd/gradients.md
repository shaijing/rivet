# 从已有计算图查询梯度

在 Rust 中启用 `rivet-core/autograd`。在 Python 中从 `rivet.autograd` 导入 `Gradients`、`gradients` 和 `backward_many`。这些操作使用已记录的图，无需再次运行前向函数。函数变换 `grad(f)`、`value_and_grad(f)`、`vjp(f, ...)` 继续使用临时输入身份。

| 用途 | Rust | Python | 对持久梯度槽的影响 |
| --- | --- | --- | --- |
| 查询标量可达的全部叶子 | `loss.gradients()?` | `loss.gradients()` | 保持原值 |
| 查询指定种子下的全部叶子 | `y.gradients_with(&seed)?` | `y.gradients(seed)` | 保持原值 |
| 按输入顺序查询叶子和中间值 | `gradients(&outputs, &inputs, &seeds, options)?` | `gradients(outputs, inputs, seeds, unused="error")` | 保持原值 |
| 保留返回梯度的可微依赖 | `gradients_with_graph(&outputs, &inputs, &seeds, options)?` | `gradients(outputs, inputs, seeds, create_graph=True)` | 保持原值 |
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

无历史输出报告 NoGraph，错误的种子形状或 dtype 报告 SeedMismatch。所有根完成计算后，`backward_many` 才提交持久梯度。任何一次失败后均可复用原图。默认查询返回去图结果，普通带历史的种子作为常量使用。默认查询不接受嵌套函数变换中的临时值。

[Rust 回归](../../crates/rivet-core/tests/autograd/runtime/autograd_gradients.rs)验证所有权、失败原子性与重复身份。[Python 回归](../../tests/autograd/runtime/test_autograd_gradients.py)还覆盖并发访问、PyTorch 与 JAX 对照和中心差分。JAX 对照通过给中间值附加零扰动读取该节点的余切量。

## 保留可微依赖

Rust 的 `gradients_with_graph` 与 `gradients` 接受相同的参数。Python 使用关键字参数 `create_graph=True`。两者记录反传中对原始操作数、输出、显式种子和钩子返回值的依赖，包括本次未请求梯度的其他输入。常量导数和未用输入的零梯度可以没有历史。

```python
from rivet import Tensor
from rivet.autograd import gradients

x = Tensor(2.).require_grad()
w = Tensor(3.).require_grad()
y = x.square() * x
dx, = gradients(y, x, w, create_graph=True)
dxx, dxw = gradients(dx, (x, w))
assert (dxx.item(), dxw.item()) == (36, 12)
assert x.grad is None and w.grad is None
y.backward()
assert x.grad.item() == 12
```

查询只读取已有记录，允许重复读取已被普通 `backward` 消费的根。查询不会恢复该根的写入资格。需要多次累积同一根时，应在消费前使用 Rust 的 `backward_retain` 或 Python 的 `backward(retain_graph=True)`。持久叶子和保留中间值的梯度槽均保持去图。每次查询只在当前规则内恢复所需边，原图没有指回返回梯度的边。释放梯度后即可回收仅由它持有的记录。

显式记录可在 `no_grad` 或活动的外层函数变换中使用，退出后恢复原模式。失效的临时输入、输出和种子均报告 `HigherOrderUnsupported`。若所请求的路径穿过检查点、依赖前向残差的自定义规则或隐式求解，现有记录不足以恢复全部依赖，查询也报告该错误。可根据相应规则支持的阶数改用[嵌套函数变换](higher.md)。

[Rust 测试](../../crates/rivet-core/tests/autograd/runtime/autograd_query_graph.rs)和 [Python 测试](../../tests/autograd/runtime/test_autograd_query_graph.py)覆盖高阶导数、别名、多根、并行查询、记录复用和释放。

## 独占存储与首次提交

[累加内核](../../crates/rivet-core/src/autograd/accumulation.rs)对未追踪的 CPU F32、F64 稠密梯度尝试复用存储。形状、dtype 和设备必须匹配。两个输入均须连续，写入目标还须覆盖整个分配。工作区可以转移任一侧的所有权。叶子提交与手动 `accumulate` 仅允许转移新贡献的所有权，因此已发布的旧值在其他更新失败时仍然有效。

`is_uniquely_owned` 只用于快速排除共享句柄。实际写入前，`try_into_exclusive` 必须成功取得句柄和存储两层的独占权。随后按原加法顺序写入，恢复为具有新身份的不可变 Tensor。若所有权转移失败，或有外层追踪、重叠广播或转置布局，则使用普通 `add`。共享种子、保留的中间值与返回给调用者的快照都保持可读。

### 复测方法

```bash
RAYON_NUM_THREADS=1 RIVET_BENCH_TRACK=1 taskset -c 4 cargo bench -j 12 -p rivet-core \
  --bench autograd_graph --features bench-internals,autograd
RAYON_NUM_THREADS=1 .venv/bin/python bench/autograd/autograd_accumulation.py --cpu 4 --runs 7
```

在 Intel Core Ultra 7 270K Plus、Rust 1.100.1、CPU 4 上，Rust 基准比较了同一版本的两种输入。每次建立独立集合，存入一份 4×4 F32 初值，再加入一次平方结果并取出总梯度。保持平方结果别名时需要 11 次分配，独占时需要 8 次。三次进程测量的中位时间分别为 268.35 和 202.21 ns。每个结果持有 240 B，释放后计数均为 0 B。

Python 基准比较 `53fe020` 与加入执行计划缓存、工作区和独占累加后的 Release 构建。每项为三轮交替执行所得的中位数，每轮取七次测量的中位数，单位为 µs。此表反映整条反传路径。共享种子用 `x+x`，新贡献和叶子提交用 `x.square()`。输入均为 512×512。

| 路径 | F32 原版 | F32 优化后 | F64 原版 | F64 优化后 |
| --- | ---: | ---: | ---: | ---: |
| 共用种子的重复 VJP | 22.551 | 21.981 | 65.718 | 66.806 |
| 两份新贡献的重复 VJP | 708.787 | 479.502 | 1463.702 | 1061.527 |
| 重复 backward 并保留初始快照 | 394.216 | 350.172 | 850.742 | 789.903 |

小规模和不同布局的收益会变化。128×128 F32 的两份新贡献耗时为 5.268 与 5.283 µs。共享种子的 F64 路径也未显示加速。
