# Tensor 一阶自动微分与记录模式

Rust 启用 `rivet-core` 的 `autograd` feature 后可以记录前向历史。Python 扩展默认启用。CPU F32 和 F64 支持广播四则运算、平方、归约、形状变换、矩阵乘法、基础切片、索引、激活、特征归一化、卷积、池化和频域变换。用 `backward` 将梯度累加到可达叶子，或用函数变换返回梯度。完整训练示例见[线性回归](autograd-training.md)，新增算子的适用范围见[支持矩阵](autograd-support.md)。

## 选择求导入口

| 需求 | Rust | Python |
| --- | --- | --- |
| 对已计算的标量损失反传 | `loss.backward()?` | `loss.backward()` |
| 对输出指定上游梯度 | `y.backward_with(&seed)?` | `y.backward(seed)` |
| 返回标量函数的梯度函数 | `grad(f)(&x)?` | `grad(f)(x)` |
| 在同一次前向中得到值和梯度 | `value_and_grad(f)(&x)?` | `value_and_grad(f)(x)` |
| 同时返回多个输入的偏导 | `value_and_grad_wrt(f, [0, 1])?(&args)?` | `value_and_grad(f, argnums=(0, 1))(w, b)` |
| 重复计算不同的向量雅可比积 | `let (y, pb) = vjp(f, &x)?;`，再调用 `pb.apply(&seed)?` | `y, pb = vjp(f, x)`，再调用 `pb(seed)` |

默认种子 1 仅适用于形状为 `()` 的标量。形状 `(1,)` 也要传入种子。种子必须与输出的形状、dtype 和设备相同，种子本身不会接收梯度。对已记录的结果可以反复调用 backward，无需额外的保留图参数。每次调用先在独立的梯度表中完成计算，再按叶子 id 排序加锁、准备并提交所有梯度。发生校验或累加错误时保留原有梯度。

## 创建叶子与读取结果

```python
from rivet import Tensor
from rivet.autograd import enable_grad, is_grad_enabled, no_grad

source = Tensor([2., -3.], dtype="float32")
x = source.require_grad()
assert x.is_leaf and x.requires_grad and x.same_storage(source)
assert not source.requires_grad
loss = x.square().sum()
assert loss.requires_grad and not loss.is_leaf
assert loss.detach().item() == 13.
assert x.grad is None
loss.backward()
first = x.grad
loss.backward()
assert x.grad.numpy().tolist() == [8., -12.]
x.zero_grad()
assert x.grad is None and first.numpy().tolist() == [4., -6.]

with no_grad():
    assert not x.square().requires_grad
    with enable_grad():
        assert (x * x).requires_grad
    assert not is_grad_enabled()
assert is_grad_enabled() and x.requires_grad
```

```rust
use rivet_core::{Device, Result, Tensor, autograd::{enable_grad, no_grad}};

fn main() -> Result<()> {
    let source = Tensor::from_slice(&[2f32, -3.], 2, &Device::Cpu)?;
    let x = source.require_grad()?;
    assert!(x.same_storage(&source) && x.is_leaf());
    assert_ne!(x.id(), source.id());
    let loss = x.square()?.sum_all()?;
    assert!(loss.requires_grad() && !loss.is_leaf());
    assert_eq!(loss.detach().to_scalar::<f32>()?, 13.);
    no_grad(|| -> Result<()> {
        assert!(!x.square()?.requires_grad());
        assert!(enable_grad(|| x.mul(&x))?.requires_grad());
        Ok(())
    })?;
    loss.backward()?;
    let dx = x.grad()?.expect("x is a reachable leaf");
    assert_eq!(dx.to_vec::<f32>()?, [4., -6.]);
    x.zero_grad()?;
    assert!(x.grad()?.is_none());
    Ok(())
}
```

- `require_grad()` 返回新句柄。克隆叶子或再次对叶子调用该方法保留节点和梯度槽。对同一个普通值分别调用两次会得到两个独立的叶子。对算子结果重新起图需要 `result.detach().require_grad()`。
- `detach()` 共享存储和布局，创建不带历史的新身份。可以先在普通输入上创建切片，再对切片调用 `require_grad()`。此时梯度身份属于该切片。
- `no_grad` 使作用域内的运算返回无历史值，保留输入身份。已有叶子的显式克隆仍是同一个叶子。直接返回已有句柄的算子快捷路径会剥离历史。模式按线程独立，异常与提前返回恢复外层状态。
- 在 Rust 工作线程执行 Tensor 运算时，先在调用线程捕获 `let enabled = is_grad_enabled();`，再在工作线程创建 `let _guard = GradModeGuard::new(enabled);`。嵌套 guard 按相反顺序释放。Python 在工作线程内重新创建对应上下文。线程局部状态不会随异步任务切换，避免跨越挂起点。

## 函数式求导

```python
from rivet import Tensor
from rivet.autograd import grad, value_and_grad, vjp

def energy(t):
    return t.square().sum()

x = Tensor([2., -3.], dtype="float64")
derivative = grad(energy)
assert derivative(x).numpy().tolist() == [4., -6.]
value, dx = value_and_grad(energy)(x)
assert value.item() == 13. and x.grad is None
y, pullback = vjp(lambda t: t.square(), x)
seed = Tensor([2., 3.], dtype="float64")
assert pullback(seed).numpy().tolist() == [8., -18.]
assert pullback(seed).numpy().tolist() == [8., -18.]
```

```rust
use rivet_core::{Device, Result, Tensor, autograd::{grad, value_and_grad, vjp}};

fn main() -> Result<()> {
    let x = Tensor::from_slice(&[2f64, -3.], 2, &Device::Cpu)?;
    let energy = |t: &Tensor| t.square()?.sum_all();
    let derivative = grad(energy);
    assert_eq!(derivative(&x)?.to_vec::<f64>()?, [4., -6.]);
    let (loss, dx) = value_and_grad(energy)(&x)?;
    assert_eq!(loss.to_scalar::<f64>()?, 13.);
    assert_eq!(dx.to_vec::<f64>()?, [4., -6.]);
    let (_, pullback) = vjp(Tensor::square, &x)?;
    let seed = Tensor::from_slice(&[2f64, 3.], 2, &Device::Cpu)?;
    assert_eq!(pullback.apply(&seed)?.to_vec::<f64>()?, [8., -18.]);
    Ok(())
}
```

每次变换调用为输入创建独立的临时叶子，调用者无需先执行 `require_grad()`。闭包捕获的其他张量即使与输入共享存储，也视作常量。若函数返回与输入无关的浮点张量或显式 detach 的结果，返回与输入同形、同类型的零梯度。值与梯度均无历史，原有叶子的梯度不变。函数需要返回单个 F32 或 F64 Tensor。

`vjp` 只执行一次前向，返回的 pullback 不保留回调。调用时每个种子独立求导，可以跨线程复用。标量输出也可以调用 `apply_scalar()`。外层 `no_grad` 不会关闭变换内部的前向追踪，函数内部的 `no_grad` 仍然生效。可微原语支持[两层嵌套求导](autograd-higher.md)。三阶变换、回调里显式反传或再次对逸出的临时值求导会得到 `HigherOrderUnsupported`。

[多输入求导](autograd-multi.md)支持按位置选择参数。Rust 使用 `grad_wrt` 或 `value_and_grad_wrt`，Python 使用 `argnums`。即使两个位置传入同一个句柄，也分别返回偏导数。

若回调返回 `(loss, aux)`，可用 Python `has_aux=True` 或 Rust `value_and_grad_with_aux`，获得 `((loss, aux), grads)`。只有主损失参与反向传播。[辅助输出](autograd-aux.md)列出了支持的容器类型和多输入用法。

## 算子与边界

| 入口 | 当前行为 |
| --- | --- |
| [四则运算与负号](autograd-arithmetic.md) | 支持两侧标量和按尾轴广播，每个输入的梯度恢复到自己的形状。 |
| [初等函数与组合算子](autograd-math.md) | 包括幂函数、三角函数、log_softmax、cat、stack 和张量收缩。 |
| `square` | 委托同一输入相乘，保留两条位置边并共享一份快照。 |
| [归约与视图](autograd-shape.md) | sum 和 mean 可按单轴、多轴或全量归约。支持 reshape、transpose、permute、连续化和复制。 |
| [矩阵与向量乘法](autograd-training.md) | 支持 dot、mv、matmul 和前置批维广播。 |
| [基础切片与索引](autograd-indexing.md) | 支持基础下标、diagonal、gather、index_select 和 unfold，重复位置累加。 |
| [选择与激活](autograd-activation.md) | where_cond、exp、log、relu 和 softmax 均支持非连续布局。 |
| [特征归一化](autograd-normalization.md) | layer_norm 与 rms_norm 支持多特征轴和广播参数。 |
| 比较、离散输出、只依赖形状的构造 | 输出不传播历史，例如 `x > 0`、`x.ones_like()`。 |
| [卷积与池化](autograd-spatial.md) | 普通和转置卷积支持输入、权重和偏置梯度。平均和最大池化支持固定和自适应窗口。 |
| [频域变换](autograd-spectral.md) | FFT 系列按末轴实虚对计算伴随，STFT 支持可选窗口梯度。 |
| [半精度输入](autograd-precision.md) | F16/BF16 可用 require_grad_f32() 创建独立 F32 叶子。 |
| 其余尚未接入的浮点路径 | 记录开启时，遇到带历史的输入会报 `BackwardUnsupported`。例如高级索引、整数除法和网格采样。可显式使用 `no_grad`。 |
| 标量与数组提取、NumPy、DLPack、文件写入 | 即使位于 `no_grad` 中，也需先 `detach()`。NPZ 与 SafeTensors 在写入之前检查整个输入集合。 |
| 独占转换 | 带历史时保留原句柄并拒绝转换。detach 后仍需结束所有共享别名和快照的生命周期。 |

Rust `Device::supports_backward(op, dtype)`、`Tensor::supports_backward(op, dtype)` 和 Python `x.supports_backward("mul")` 查询可执行的反向规则。例如 CPU 的 float32 和 float64 在 `broadcast_add`、`mean`、`reshape` 和 `matmul` 上返回 true。具体形状和选项仍在调用时校验。已有 `supports` 查询前向计算。完整的计划分类见[入口清单](autograd-inventory.md)。

## 生命周期

[节点](../crates/rivet-core/src/autograd/graph.rs) 只指向父节点。加法只需位置边，全量求和额外保存输入形状。乘法按需求保存另一侧的存储与布局。共享底层存储的不同视图仍按独立布局解释。不能保证所有权的存储会被拒绝用于叶子或快照。当前 Rivet CPU 存储由 Rivet 持有。

最后一个结果被释放时迭代拆除不再共享的边，其他分支持有的快照仍然有效。叶子不会因保留梯度槽而反向持有运算结果。长期保存日志值时可用 `loss.detach().item()` 释放对前向图的依赖。
