# Rivet Tensor 自动微分设计

**状态**　CPU F32/F64 支持[按阶数查询能力](autograd-support.md)、[直接查询梯度](autograd-gradients.md)、[多输入输出 VJP](autograd-vjp.md)与[嵌套二阶求导](autograd-higher.md)。训练可选[混合精度](autograd-mixed-precision.md)、[损失缩放](autograd-scaler.md)、[检查点](autograd-checkpoint.md)和[并行反传](autograd-parallel.md)。

| 目标 | 文档 |
| --- | --- |
| 建图和训练 | [基础指南](autograd-recording.md)、[多参数](autograd-multi.md)、[辅助输出](autograd-aux.md)、[线性回归](autograd-training.md) |
| 函数变换 | [JVP 与线性化](autograd-forward.md)、[Jacobian、Hessian 和 HVP](autograd-jacobian.md)、[vmap](autograd-vmap.md)、[批量 VJP](autograd-batched.md) |
| 参数树 | [Python](autograd-parameter-trees.md)、[Rust](autograd-rust-trees.md)、[静态容器](autograd-vjp-tree.md) |
| 扩展和调试 | [自定义导数](autograd-custom.md)、[梯度检查](autograd-check.md)、[hook 与异常](autograd-debug.md)、[图导出](autograd-inspection.md) |
| 执行成本 | [执行计划](autograd-execution.md)、[节点与快照](autograd-graph-storage.md)、[基准](autograd-baseline.md)、[完整验收对照](autograd-validation.md) |
| 接口覆盖 | [契约](autograd-contract.md)、[入口分类](autograd-inventory.md)、[低精度提升](autograd-precision.md) |

## 已提供的诊断

Rust 的可选 feature `autograd` 默认关闭。启用后可匹配 `rivet_core::Error::Autograd(err)`，其中 `err` 为 [AutogradError](../crates/rivet-core/src/autograd/mod.rs)。Python 扩展已启用该 feature，导出 `rivet.autograd.AutogradError`，继承 `RuntimeError`。两端都保留 `op`、`dtype` 和 `reason`。Python 的 `dtype` 采用 Rust `DType::name()`，`kind` 采用 Rust `AutogradErrorKind::name()`，调用方可以按类别处理错误。

| 稳定类别名 | 对应情况 |
| --- | --- |
| `NoGraph` | 对没有历史的值显式反传 |
| `InvalidLeaf` | 输入类型或节点状态不允许建立叶子 |
| `SeedMismatch` | 缺少必要种子，或形状、类型、设备不符 |
| `BackwardUnsupported` | 算子或特定输入缺少反向规则 |
| `Anomaly` | 检测到非有限梯度 |
| `HigherOrderUnsupported` | 请求尚未支持的高阶求导 |
| `LockPoisoned` | 叶子梯度锁因先前的 panic 而中毒 |

## 1. 设计结论

保留 `rivet_core::Tensor` 和 `rivet.Tensor` 两个现有入口。为 Rust Tensor 增加可选的计算图信息，在 Tensor 算子层记录运算，在 Rust 中实现一套向量雅可比积（VJP）引擎。调用方式决定梯度写到哪里。

| 入口 | 使用场景 | 梯度去向 |
| --- | --- | --- |
| `loss.backward()` | 已经计算出损失，训练循环要累积梯度 | 累加到可达叶子的梯度槽 |
| `grad(f)(x)` | 从函数得到可复用的梯度函数 | 返回本次调用的梯度 |
| `value_and_grad(f)(x)` | 同时需要损失与梯度 | 一次前向，返回值和梯度 |
| [`vjp(f, x, y)`](autograd-vjp.md) | 单个或多个输入，输出可嵌套，按不同种子反传 | 返回前向值和可重复调用的反向函数 |
| [`loss.gradients()`](autograd-gradients.md) | 已有图，读取所有叶子的本次贡献 | 返回独立 Gradients 容器 |
| `gradients(outputs, inputs, seeds)` | 已有图，同时求中间节点和叶子的梯度 | 按输入顺序返回，未用位置可选报错、空值、零 |
| `backward_many(outputs, seeds)` | 多个损失共享子图，需要累积 | 一次遍历，按稳定顺序原子提交叶子槽 |

令 `y = f(x)`，给定与 y 同形的上游梯度 v，反向函数计算 `J_f(x)ᵀ v`。标量损失使用同 dtype、同设备的标量 1 作为 v。一个计算图只需为每个原语定义一次 VJP。叶子累积、函数变换和多次应用反向函数都复用该规则。

**Rust 的关键取舍**　计算图由不可变句柄共享，每次反传的临时梯度由本次调用独占。叶子梯度槽和显式注册的调试状态使用节点本地同步。默认推理不创建图节点、梯度表或锁。保留当前 Tensor 类型，现有 `fn(&Tensor) -> Result<Tensor>` 无需改写为泛型函数即可参与求导。

## 2. 本地实现对照

以下相对路径以各参考仓库根目录为准，版本为本次阅读的本地提交。

| 项目 | 关键源码 | 对 Rivet 的启发 |
| --- | --- | --- |
| PyTorch `baee9fdf` | `torch/_tensor.py:571`，`torch/autograd/__init__.py:256,466`，`torch/_functorch/eager_transforms.py:1476` | 区分叶子累积、指定输入返回梯度和函数变换。`torch.func.grad` 是与 JAX 接口最接近的对照。 |
| JAX `907b63dcc5` | `jax/_src/api.py:409,486,1660` | `grad` 基于 `value_and_grad` 和 VJP，按参数位置选择输入，要求标量主输出，辅助输出不参与求导。 |
| Candle `27c7147` | `candle-core/src/op.rs:1093`，`tensor.rs:594,2384`，`backprop.rs:165,735`（后两者同目录） | 任一输入需要梯度时才构造运算记录。独立的梯度表便于释放中间结果。 |
| Burn `b774326` | `crates/burn-autodiff/src/tensor.rs:19,188,247`，`crates/burn-autodiff/src/grads.rs:45` | 区分底层数值、图节点和梯度容器。按节点标识取梯度，给以后重计算留下空间。 |

Rivet 已有 [TensorId 和 Arc 句柄](../crates/rivet-core/src/tensor/mod.rs)、[独占转换](../crates/rivet-core/src/tensor/access.rs) 和 [共享视图](../crates/rivet-core/src/tensor/view.rs)。直接沿用这些约束。引入单独的 `DiffTensor<B>` 会要求现有大量具体的 `impl Tensor` 方法和 Python 绑定支持第二套类型。全局磁带则让两次前向、不同线程和嵌套函数变换的归属变得复杂。推荐由结果张量持有向前追溯的边。

## 3. 用户接口

### 3.1 叶子累积

Rust 和 Python 均用 `require_grad()` 返回新句柄，调用者必须接收返回值。对已有叶子重复调用返回同一逻辑叶子。对非叶子调用报错，若要重新起图，显式执行 `detach().require_grad()`。

```rust
use rivet_core::{Device, Result, Tensor};

fn loss(x: &Tensor) -> Result<Tensor> {
    x.square()?.sum_all()
}

fn main() -> Result<()> {
    let x = Tensor::from_slice(&[2f32, -3.], 2, &Device::Cpu)?.require_grad()?;
    loss(&x)?.backward()?;
    let dx = x.grad()?.expect("x participates in loss");
    assert_eq!(dx.to_vec::<f32>()?, [4., -6.]);
    x.zero_grad()?;
    assert!(x.grad()?.is_none());
    Ok(())
}
```

```python
from rivet import Tensor

x = Tensor([2., -3.], dtype="float32").require_grad()
loss = x.square().sum()
loss.backward()
assert x.grad.numpy().tolist() == [4., -6.]
loss.backward()
assert x.grad.numpy().tolist() == [8., -12.]
x.zero_grad()
assert x.grad is None
```

- `requires_grad` 表示当前值有可追踪的梯度路径。`is_leaf` 表示可追踪且无生产该值的上游算子。普通常量两者都为假。用户创建的叶子默认有持久梯度槽，中间值可通过 `retain_grad()` 按需开启。
- `grad()` / `.grad` 读取不可变快照。第一次反传前、清空后、未保留的非叶子以及未追踪输入均返回 `None`。清空释放槽内张量，不改变已经返回的快照。
- `backward()` 要求输出形状为 `()`，形状 `(1,)` 也要显式归约或提供种子。Rust `backward_with(&seed)` 对应 Python `backward(seed)`。种子的形状、dtype、设备必须逐项相等，禁止隐式广播。
- 对未追踪的输出调用 `backward` 报错。默认只写叶子，未到达的叶子保留旧梯度。重复反传的生命周期见第 5 节。

### 3.2 函数变换

```rust
use rivet_core::{Device, Result, Tensor, autograd::{grad, value_and_grad, vjp}};

fn energy(x: &Tensor) -> Result<Tensor> {
    x.square()?.sum_all()
}

fn main() -> Result<()> {
    let x = Tensor::from_slice(&[2f64, -3.], 2, &Device::Cpu)?;
    let derivative = grad(energy);
    assert_eq!(derivative(&x)?.to_vec::<f64>()?, [4., -6.]);
    let (value, dx) = value_and_grad(energy)(&x)?;
    assert_eq!(value.to_vec::<f64>()?, [13.]);
    assert_eq!(dx.to_vec::<f64>()?, [4., -6.]);

    let (_, pullback) = vjp(|t| t.square(), &x)?;
    let v = Tensor::from_slice(&[2f64, 3.], 2, &Device::Cpu)?;
    assert_eq!(pullback.apply(&v)?.to_vec::<f64>()?, [8., -18.]);
    Ok(())
}
```

```python
from rivet import Tensor
from rivet.autograd import grad, value_and_grad, vjp

def energy(x):
    return x.square().sum()

x = Tensor([2., -3.], dtype="float64")
derivative = grad(energy)
assert derivative(x).numpy().tolist() == [4., -6.]
value, dx = value_and_grad(energy)(x)
assert value.numpy().item() == 13.
assert x.grad is None

y, pullback = vjp(lambda t: t.square(), x)
v = Tensor([2., 3.], dtype="float64")
assert pullback(v).numpy().tolist() == [8., -18.]
```

下面用类型约束展示 Rust 单输入接口。返回闭包持有 f，允许 f 借用模型和常量，避免强加 `'static`、`Send` 或 `Sync`。调用一次即完成一次求导，每次调用创建独立的输入叶子。需要跨线程共享时由 Rust 根据捕获内容推导约束。

```rust
use rivet_core::{Device, Result, Tensor, autograd::{grad, value_and_grad, vjp, Pullback}};

fn verify<F>(f: F, x: &Tensor) -> Result<()>
where F: Fn(&Tensor) -> Result<Tensor> {
    let derivative = grad(&f);
    let both = value_and_grad(&f);
    let _: Tensor = derivative(x)?;
    let _: (Tensor, Tensor) = both(x)?;
    let _: (Tensor, Pullback) = vjp(&f, x)?;
    Ok(())
}

fn main() -> Result<()> {
    verify(Tensor::square, &Tensor::full(2f64, (), &Device::Cpu)?)
}
```

`Pullback` 持有图根和目标节点标识，前向返回后即可释放 f。它实现 `apply(&self, seed: &Tensor)`。函数变换默认返回脱离本次追踪的值，调用者原来的 `.grad` 始终保持不变。

### 3.3 多输入、共享参数与辅助输出

Rust 提供 `grad_wrt(f, argnums)?` 和 `value_and_grad_wrt(f, argnums)?`。f 接收 `&[Tensor]`，变换拥有校验后的参数下标列表，返回的闭包按请求顺序输出 `Vec<Tensor>`。两种接口复用同一个反向引擎。Python 的 `argnums=int` 保留选中参数的树结构，多个位置按请求顺序返回元组。见 [Rust 参数树](autograd-rust-trees.md) 和 [Python 参数树](autograd-parameter-trees.md)。首版只选择位置参数，拒绝空列表、越界和重复下标。

```python
from rivet import Tensor
from rivet.autograd import grad

x = Tensor([2., -3.], dtype="float64")

def cost(a, b):
    return (a * b).sum()

da, db = grad(cost, argnums=(0, 1))(x, x)
# a 与 b 是两个形式参数，两份偏导分别等于 x。
dx = grad(lambda t: cost(t, t))(x)
# 同一形式参数使用两次，两条路径相加，结果为 2*x。
```

即使传入两个相同的 Tensor，每个被选中的参数位置也要分配独立叶子。未选中的参数和闭包捕获值在本次变换中视为常量。返回值为浮点常量或未使用某个参数时，为该参数生成同形零梯度。显式 `detach` 同样切断路径。未实现导数的运算必须在前向报告错误，避免把缺少梯度规则误报为常量。

Rust 已提供 `value_and_grad_with_aux` 等变换，Python 支持 `has_aux=True`。f 返回 `(loss, aux)`，变换返回 `((loss, aux), grads)`。只有 loss 接收种子。辅助结果中的 Tensor 自动去除历史，可用容器与自定义 Rust 结构的约定见[辅助输出](autograd-aux.md)。

## 4. 图结构与所有权

### 4.1 分开数值、节点和梯度

[Tensor_](../crates/rivet-core/src/tensor/mod.rs) 通过可选的 `history: Option<Arc<Node>>` 持有[图节点](../crates/rivet-core/src/autograd/graph.rs)。Rust 使用 `autograd` feature 控制编译，Python 扩展默认启用。普通张量不分配节点。每个节点含逻辑身份、追踪层和可选外层投影。一元、二元边直接内联，多输入边按需分配。可选调试状态按需初始化，详情见[梯度观察](autograd-debug.md)。

- 每个被追踪的逻辑输出使用自身 `TensorId` 标识节点。克隆句柄保留身份。真实视图有独立 id，即使共享同一存储。重复操作数在输入边数组中保留重复位置。不得按存储地址合并梯度。
- `require_grad()` 为普通值创建共享存储、独立 id 的新叶子。函数变换创建无持久槽的临时叶子。`detach()` 创建无历史的共享句柄。保留原句柄及其别名的语义。
- 节点只强引用父节点和所需数值。保存输出时只能持有去图的数值快照，禁止节点持有带自身历史的输出 Tensor。叶子槽中的梯度也必须去图。这样不会形成 `Arc` 强引用环。
- 梯度规则按需求保存值。加法无需保存输入数据。乘法仅左侧需要梯度时只保存右值，反之亦然。指数函数按数值范围和嵌套状态保存输入或输出。求和和均值仅保存形状与轴信息，统计量按需要保存输入。视图快照可能保留很大的底层分配，先测量再决定是否复制小切片。
- 通过 `Arc` 保存值可复用当前不可变存储。扩展 [try_into_exclusive](../crates/rivet-core/src/tensor/access.rs) 时显式拒绝带历史的句柄，失败返回原值。即使调用者已 detach，只要快照仍共享存储，现有唯一所有权检查也必须失败。对外部可写别名无法保证内容稳定时，在保存前复制或拒绝追踪。
- 反向变换最多嵌套两层，回调要求线程安全，保持 `Tensor: Send + Sync`。用自定义 Debug 摘要展示 id 和算子名，避免递归打印整张图。长链释放采用迭代拆边，只展开成功取得唯一所有权的节点。

### 4.2 在哪个层次记录运算

在 Tensor 算子层接入。底层 `Storage`、CPU 内核和通用 [构造函数](../crates/rivet-core/src/tensor/construction.rs) 缺少数学操作与父节点信息，继续只负责数值。

1. 原语提前检查追踪状态和规则支持。无历史输入直接执行当前路径，不创建节点或保存快照。记录关闭时，任何返回已有句柄的快捷路径也要遵守去图约定。
2. 成功计算后，构造逻辑结果时附加历史。让内部构造入口一次完成 id 和节点初始化。禁止向已经被共享的 `Arc<Tensor_>` 回填字段。
3. 组合算子优先依赖内部原语记录。例如 [broadcast_binary](../crates/rivet-core/src/tensor/ops.rs) 已调用 `broadcast_as` 和普通二元运算，分别在这两层记录，广播反向只归约一次。
4. 融合内核需要独立 VJP 时，内部以原始数值执行，外部只记录一个融合节点。区分“可微原语”“由可微原语组合”“离散输出”“显式停梯度”“暂未支持”五类路径。对直接访问存储再构造结果的旁路逐项审计，包含 [linalg](../crates/rivet-python/src/linalg.rs) 和 Python 运算符。
5. `Tensor.supports(op)` 保留已有前向含义。另设 Rust `supports_backward(op, dtype)` 和 Python 同名查询，明确仅表示已有对应类型的梯度规则，布局、模式及参数仍需另行验证。

### 4.3 如何防止静默断图

现有 `from_exact_owned_storage` 只能看到结果，看不到输入历史。在这个函数里统一检查无法发现断图。建议为 Tensor 运算增加内部分类清单，按入口生成参数化测试。第一轮至少覆盖所有公开的 Tensor 到 Tensor 路径，包括静态方法、接收 Tensor 列表的方法、运算符重载和返回多个值的方法。新增入口没有分类时检查失败。

对尚未接入的入口，在接触 storage 前使用共享的检查函数，扫描所有张量参数。记录开启且任一参数带历史时返回 `BackwardUnsupported`。对组合路径，用最小可微输入断言结果可反传到正确的参数。对离散输出，明确测试无历史的预期。由此区分合法常量和遗漏规则，无需猜测函数返回的常量来自哪条路径。

## 5. 统一的反向执行器

### 5.1 执行步骤

```text
backward(loss)             ─┐
grad(f) → value_and_grad(f) ├→ 构建或复用前向图 → run_vjp → 本次梯度表
vjp(f, x) → pullback(v)    ─┘                              ├→ 按参数位置返回
                                                          └→ 提交到叶子槽
```

1. 校验输出和种子。标量默认生成 1。函数变换的常量输出采用零映射。显式反传对无图输出报告错误。
2. 对全部根的并集做迭代式后序遍历，以节点 id 去重，获得父节点在前的拓扑序。指定求导目标时仅保留通向目标的路径，仍保存其他操作数提供的数值。
3. 重复根先累加种子。根互为祖先时，上游根还会收到下游路径的贡献。以根节点和种子初始化[执行计划](autograd-execution.md)中的局部连续梯度槽。按逆拓扑取出每个节点已累积的梯度，执行 VJP，将各输入位置的贡献逐项相加。首份贡献直接移入表，避免先分配零张量。
4. 每个节点执行一次，每条位置边贡献一次。例如 `z = x * x; y = z + z`，先合并 z 的两份上游梯度，再沿乘法两条边各累加一次，得到 `4*x`。请求的中间梯度在继续向上游传播后保留，其他中间值最后一次使用后释放。
5. 引擎成功后才处理目标。函数式入口按位置提取，缺失项补零。累积入口把可达的持久叶子梯度与旧快照求和，再替换槽内值。临时梯度表从不保存在 Tensor 上。

### 5.2 生命周期、并发与失败

**首版选择可重复反传**。只要输出或 `Pullback` 仍持有根，其图和必要快照就存活。第二次反传使用独立的临时梯度槽，pullback 复用只读计划。释放最后一个根时自动回收不可达节点，保留叶子不会反向持有子图。此语义与 PyTorch 默认反传后释放中间保存值的行为有差异。重复反传不需要 `retain_graph`。训练日志若需要长期保存损失值，应存入脱离历史的 Tensor 或标量。

- 普通反向运算使用无历史的数值和种子，不记录梯度的计算过程。函数变换每次调用只执行一次 f，支持按实际执行的分支建图，不回放随机数和副作用。
- 多次函数式求导可共享不可变图。并发 `backward` 先独立计算，再按稳定的 TensorId 顺序锁定相关叶子，计算所有待提交的新值，成功后统一替换。避免在持锁期间调用 Python 回调。锁中毒或计算失败转换为 Rust 错误，保留原有梯度。并发批次的浮点累加顺序不保证逐位一致。
- `zero_grad` 与提交共享叶子锁，训练循环负责规定清空与反传的先后。默认串行遍历拓扑。可选择[并行调度](autograd-parallel.md)，张量内核仍可使用已有并行实现。
- `no_grad(|| ...)` 对应 Python `with no_grad():`。用线程局部嵌套状态和不可跨线程移动的 RAII guard 恢复模式，覆盖提前返回、错误和异常。函数变换进入自己的显式启用作用域，f 内部的 `no_grad` 仍有效。状态只影响记录，不存放整张图。工作线程若执行 Tensor 级逻辑，需要显式传递模式。
- 函数变换对本次所选参数创建新叶子，反向只求这些叶子的梯度。对于闭包捕获的已有历史，前向允许复用其数值，目标裁剪阻止提交到外部槽。禁止通过改写调用者的 `requires_grad` 标记实现隔离。

### 5.3 训练更新示例

持久叶子的值保持不可变，更新后重新绑定参数。新叶子有新的 id，梯度槽初始为空。若以后引入优化器，应使用独立的参数标识维护动量等跨步状态，不能直接以每步变化的 TensorId 为键。

```python
from rivet import Tensor
from rivet.autograd import no_grad

w = Tensor([2.], dtype="float32").require_grad()
for _ in range(3):
    loss = w.square().sum()
    loss.backward()
    with no_grad():
        updated = w - w.grad * 0.1
    w = updated.require_grad()
```

## 6. 梯度规则和边界

所有梯度按**逻辑输入形状**返回。记 g 为上游梯度。形状恢复、重复索引累加与广播归约应集中成公共原语并单独测试。

| 前向 | VJP | 必测情况 |
| --- | --- | --- |
| `x + y`、`x - y` | `(g, g)`、`(g, -g)` | 同一节点重复出现 |
| `x * y`、`x / y` | `(g*y, g*x)`、`(g/y, -g*x/y²)` | 常量操作数、标量左除、零分母遵循浮点语义 |
| `square`、`exp`、`log` | `2*x*g`、`exp(x)*g`、`g/x` | 保存输入或输出，避免强引用环 |
| `sum`、`mean` | 补回删去的轴，广播至原形，均值再除以归约元素数 | 负轴、多轴、keepdim、空归约沿用前向约定 |
| `broadcast_as` | `sum_to_shape` 归约前置轴及从 1 扩展的轴 | 维度 1 扩到 0，标量广播 |
| `reshape`、`contiguous`、`copy_to` | 恢复原逻辑形状或设备 | 视图路径与实际复制路径结果一致 |
| `transpose`、`permute` | 应用逆置换 | 非连续上游梯度 |
| `narrow`、切片、`diagonal` | 在原形零张量对应位置散射相加 | 非零起始偏移、步长、空切片 |
| `gather`、`index_select`、`unfold` | 索引散射累加或按窗口 `fold` | 重复索引和重叠窗口，索引无梯度 |
| `matmul(A,B)` | 矩阵情形为 `g @ Bᵀ` 与 `Aᵀ @ g`，再还原批广播 | 向量升维与降维、批维广播、转置视图 |
| `where(mask,a,b)` | 按 mask 将 g 分配给 a 或 b，再还原广播 | mask 无梯度，未选分支不乘 NaN |
| `relu`、`softmax` | 零点导数取 0。softmax 为 `y*(g-sum(g*y, axis, keepdim=True))` | 饱和输入、指定轴 |

当前 [索引实现](../crates/rivet-core/src/tensor/index.rs) 已有 `scatter_add`。复用时验证相同索引会累加。对于 `x = [a,b,c]`，`unfold(0,2,1)` 的两个窗口求和后梯度应为 `[1,2,1]`。视图链按各自逻辑变换逐层求导，直接给整块底层 storage 分配梯度容易把不同叶子的贡献混在一起。

### 暂不支持的情况

- 只有受支持的浮点张量可成为叶子。整数、U8 掩码、索引和比较结果不携带梯度。允许这些值作为选择条件或索引。浮点转整数、量化以及跨 NumPy、DLPack、文件的往返必须明确告知调用者梯度边界，要求对追踪值先 detach 再导出。
- 未支持的浮点操作只要收到追踪输入就返回包含算子名、dtype 和原因的错误。普通无追踪输入沿用已有实现。对标量提取和外部库转换，提供显式的停梯度路径，不隐式转换为可微的数值。
- 离散采样与伪量化没有隐式导数。排序仅将值的梯度送回选中位置。最大池化并列值按行优先选首项。频域求导使用末轴实虚对的实内积。

## 7. Rust 模块与 Python 绑定

建议按以下职责拆分。每个阶段同时交付 Rust 公开接口、PyO3 绑定、Python 类型声明、文档及测试。

| 建议位置 | 职责 |
| --- | --- |
| `crates/rivet-core/src/autograd/mod.rs` | 导出 grad、value_and_grad、vjp、Pullback、no_grad |
| `autograd/graph.rs`、`autograd/mode.rs` | 节点、快照、叶子槽、记录模式与释放 |
| `autograd/engine.rs` | 目标裁剪、拓扑遍历、梯度表、提交 |
| `autograd/rules/` | 按算子族组织 VJP，提供广播还原与散射辅助函数 |
| `autograd/transform.rs` | 临时输入、参数选择、闭包调用及输出整理 |
| `crates/rivet-core/src/tensor/autograd.rs` | Tensor 的叶子、detach、backward、grad 接口 |
| `crates/rivet-python/src/autograd.rs`、`src/rivet/autograd.py` | Python 可调用对象、参数绑定、上下文管理和公开导出 |
| `src/rivet/_tensor.pyi`、`src/rivet/autograd.pyi` | Tensor 属性、函数变换重载与返回类型 |

**回调错误处理**　Rust 公开的单输入函数接受返回 `rivet_core::Result` 的闭包。绑定调用 `try_vjp<F, E>` 或 `Argnums::try_value_and_grad`，接收返回 `Result<Tensor, E>` 的闭包，以 `TransformError<E>` 区分用户回调错误和引擎错误。Python 绑定选择 `E = PyErr`，完整传回异常类型和 traceback。core 不依赖 PyO3。

**GIL 与对象生命周期**　Python 梯度函数对象持有用户 callable。各次调用在持有 GIL 时包装临时输入并执行 Python 前向，普通算子继续使用现有绑定。取得 Rust 输出后，纯 Rust 反向阶段通过 `py.detach` 释放 GIL。图节点不保存 Python 对象。Python 的 `py.detach` 表示释放解释器锁，Tensor 的 `detach()` 表示切断梯度路径，二者职责独立。Python 只负责参数映射和调用，不实现任何梯度公式。

**扩展规则**　内置算子使用枚举匹配。自定义算子通过 [CustomVjp 和 CustomJvp](autograd-custom.md) 验证输入输出与保存值契约。计算图支持[检查点与随机重放](autograd-checkpoint.md)、[数值梯度检查](autograd-check.md)、[梯度 hook、保留中间值和异常定位](autograd-debug.md)及[只读图导出](autograd-inspection.md)。

## 8. 分层求导与扩展边界

[追踪层](autograd-higher.md)支持两层纯函数变换，包括多参数混合偏导与 Hessian 向量积。内层的前向数值和可微反向表达式保留外层依赖，显式 detach 和辅助结果会去除全部历史。最外层反向及持久梯度槽继续使用无历史值。

三阶变换、递归 backward 和越过父层使用内层 pullback 返回 `HigherOrderUnsupported`。通过 `supports_backward_order` 或 Python 的 `order=2` 查询二阶能力。另见[前向切向传播](autograd-forward.md)、[Jacobian 与 Hessian](autograd-jacobian.md)、[批轴映射](autograd-vmap.md)。

## 9. 实施顺序与验收

| 阶段 | 最小交付范围 | 验收门槛 |
| --- | --- | --- |
| P0a · 图与执行器 | feature、叶子、detach、no_grad、种子、局部梯度表、提交、加乘、square、sum_all | Rust 和 Python 同时跑通 `backward`、`grad`、`value_and_grad`、`vjp` 单输入示例。未接入路径具有明确保护。 |
| P0b · 可训练的最小闭环 | 多输入、标量运算、广播、减除、mean、reshape、transpose、matmul | 线性回归 `mean((X @ w + b - y)²)` 两种入口的梯度与解析解一致，使用无记录更新后损失下降。 |
| P1 · 数据与模型算子 | 切片、重复索引、重叠窗口、选择、常用激活、softmax、特征归一化、辅助输出 | 非连续输入、空维和重复索引通过参考对照。发布已支持与显式拒绝的算子矩阵。 |
| P2 · 拓展 | 高阶追踪、低精度、卷积和频域规则分项推进 | 每类先确定数学约定、误差预算和内存成本，再开放能力查询。 |

### 必须自动化的回归用例

- **数值**　小尺寸 F64 平滑输入用中心差分核对方向导数。任取方向 u 和种子 v，比较 `⟨v, (f(x+h*u)-f(x-h*u))/(2*h)⟩` 与 `⟨pullback(v), u⟩`。使用多个步长，初始可选 `h=1e-6`，对良态样例以 `rtol=1e-5, atol=1e-7` 起步。非光滑点直接测试约定的导数。
- **参考结果**　同一批输入分别与 PyTorch 的 `backward`、`torch.func.grad`、JAX 的 `grad` 和 `vjp` 比较。F64 对照显式打开 JAX x64。对齐轴、归约方式、种子及精度。参考框架仅作开发测试依赖。
- **身份与副作用**　重复使用同一节点、两个别名分属不同形式参数、同一叶子被多个损失共享、常量输出、未用参数、已有 `.grad` 的输入、闭包捕获叶子均有独立断言。用计数器确认 `value_and_grad` 每次仅调用一次 f。
- **图与失败恢复**　同一 pullback 连续使用不同种子，反向失败后叶子梯度不变，Python 回调抛错保留原异常，嵌套 no_grad 退出恢复记录。验证线程隔离和同一叶子并发累积，深链销毁不溢出栈。
- **所有权**　用弱引用检查释放图根后快照可回收。测试持有图、视图、NumPy 或 DLPack 别名时独占转换失败，所有别名释放后符合条件的去图值能够独占转换。
- **推理开销**　比较 feature 关闭、开启但不追踪、实际追踪三种配置。记录小张量算子延迟、视图创建、分配次数、图峰值内存及释放后占用。无追踪路径要求零新增图分配。若修改构造或视觉路径，按 [AGENTS.md](../AGENTS.md) 在同机用相同 worker 数复跑 Release CIFAR 基准。性能目标先以基线和波动范围确定。

## 10. 第一轮实现的决策清单

- [x] 锁定独立叶子身份、标量种子、未使用参数补零、显式累积和图可重复使用的语义。
- [x] 逐项清点直接访问 storage、原样返回句柄、外部导出和 PyO3 专用入口。为未接入的可微路径建立拒绝测试。
- [x] 先完成 P0a 的 Rust 引擎和绑定，运行两端同一组样例并测量推理开销。
- [x] 完成 P0b 的线性回归闭环后，再扩展算子覆盖。高阶求导与训练系统各自跟踪。
