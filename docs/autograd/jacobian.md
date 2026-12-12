# Jacobian、Hessian 与方向曲率

Rust 开启 `rivet-core/autograd`，Python 从 `rivet.autograd` 导入。支持 CPU F32 和 F64，输入无需预先调用 `require_grad`。这些变换各自只执行一次用户前向，所有基向量复用这一次计算图。

## 选择变换

| 任务 | Rust 单输入 | Rust 多输入 | Python |
| --- | --- | --- | --- |
| 按输出基向量逐行求雅可比矩阵 | `jacrev(f)(&x)` | `jacrev_many(f, &inputs, chunk_size)` | `jacrev(f, argnums=0, chunk_size=16)(x)` |
| 按输入基向量逐列求雅可比矩阵 | `jacfwd(f)(&x)` | `jacfwd_many(f, &inputs, chunk_size)` | `jacfwd(f, argnums=0, chunk_size=16)(x)` |
| 张量或树输出的完整 Hessian | `hessian(f)(&x)` | `hessian_outputs(f, &inputs, chunk_size, max_bytes)` | `hessian(f, argnums=0, chunk_size=16, max_bytes=1 << 30)(x)` |
| 标量目标的 Hessian 向量积 | `hvp(f, &x, &v)` | `hvp_many(f, &inputs, &directions)` | `hvp(f, x, v)` |

设所有输入共有 n 个元素，所有输出共有 m 个元素。`jacrev` 对[多输出反向函数](vjp.md)应用 m 个种子，`jacfwd` 对固定点处的线性映射应用 n 个方向。单次反向和单次前向的成本因算子而异。计算稠密结果至少需要 mn 个元素。只需一个方向时可直接调用 `jvp`、`vjp` 或 `hvp`。

## 轴序与结构

两种 Jacobian 均将输出轴放在输入轴之前。Rust 多输入回调接受 `&[Tensor]` 并返回 `Result<Vec<Tensor>>`。结果中的 `blocks[i][j]` 形状为输出 i 的形状拼接输入 j 的形状。标量不贡献额外轴，长度为零的轴仍保留。按列计算时使用轴置换视图，结果可能不连续。`jacrev` 的每块沿用对应输入的梯度类型，`jacfwd` 沿用对应输出的切向量类型。带 `try_` 前缀的四个多输入接口保留回调错误类型。

Python 的 `argnums` 是整数时返回该参数对应的导数。元组按给定顺序组织各参数的导数。对嵌套输出，每个输出 Tensor 替换为对应的输入梯度结构。

```python
from rivet import Tensor
from rivet.autograd import jacfwd, jacrev

x = Tensor([[2.], [3.]], dtype="float64")
y = Tensor([4., 5., 6.], dtype="float64")
def f(a, b):
    return a * b, a.sum()

for transform in (jacrev, jacfwd):
    (product_x, product_y), (sum_x, sum_y) = transform(
        f, (0, 1), chunk_size=2
    )(x, y)
    assert product_x.shape == (2, 3, 2, 1)
    assert product_y.shape == (2, 3, 3)
    assert sum_x.shape == (2, 1)
    assert sum_y.numpy().tolist() == [0., 0., 0.]
```

## 二阶导数与内存

`jacobian` 与 `jacrev` 等价。Hessian 计算前向套反向，标量输出继续用隐式单位种子，向量和树输出按叶子构造分块 Jacobian，再线性化这个 Jacobian。结果树的最外层采用输出结构，每个浮点叶子替换为两层输入结构。静态输出位置填 None。每个块依次排列输出轴、第一输入轴、第二输入轴，dtype 跟随第一输入。非光滑点沿用各算子的分段约定。

```python
from rivet import Tensor
from rivet.autograd import hessian

x = Tensor([1., 2.], dtype="float64")
h = hessian(lambda t: {"vector": t**3, "total": t.square().sum()})(x)
assert h["vector"].shape == (2, 2, 2)
assert h["vector"][1, 1, 1].item() == 12.
assert h["total"].shape == (2, 2)
```

Rust 的 `hessian` 和 `hessian_many` 接收单个 Tensor 输出。`hessian_outputs` 按 `[output][input_i][input_j]` 返回多个输出，`hessian_tree` 也接受返回 Tree 的函数。

`hvp` 通过外层 VJP 计算 `grad(Σᵢ ⟨gradᵢ(f), vᵢ⟩)`。方向在本次乘积中固定，对外层变换保留依赖，形状、dtype 和设备按输入逐项校验。它计算 Hessian 的转置与方向的乘积，对二阶连续可微的标量函数等于 Hv。该路径无需分配完整 Hessian。

```rust
use rivet_core::{Device, Result, Tensor, autograd::{hessian, hvp}};

fn energy(t: &Tensor) -> Result<Tensor> {
    t.sum_all()?.square()
}

fn main() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2.], 2, &Device::Cpu)?;
    let v = Tensor::from_slice(&[3f64, -1.], 2, &Device::Cpu)?;
    let action = hvp(energy, &x, &v)?;
    let matrix = hessian(energy)(&x)?;
    assert_eq!(matrix.to_vec::<f64>()?, [2.; 4]);
    assert_eq!(matrix.mv(&v)?.to_vec::<f64>()?, action.to_vec::<f64>()?);
    Ok(())
}
```

`chunk_size` 必须为正，默认 16。每块只构造当前输入或输出的矩形单位基片段，其他位置使用零步长视图。块大小控制基向量的临时存储，完整 Jacobian 或 Hessian 仍需常驻结果空间。Hessian 的 `max_bytes` 只限制稠密结果的数据字节，默认 1 GiB，不计追踪图、张量元数据和临时基向量。对于各有 nᵢ 个元素、每个元素占 bᵢ 字节的各输入，输出共有 m 个元素时预算为 `m × (Σ nᵢ) × (Σ nᵢ bᵢ)`。重复输出各计一次。一次前向确定形状后，在分配基向量前检查预算。所有目标为空时直接构造空块。Rust 的单输出 `hessian_many` 还会在调用前预检一个输出元素所需的空间，零字节预算的空输出请使用 `hessian_outputs`。

[Rust 回归](../../crates/rivet-core/tests/autograd/transforms/autograd_jacobian.rs)覆盖方向检查、空轴、轴序、回调及预算边界。[Python 数值回归](../../tests/autograd/validation/test_autograd_jacobian_reference.py)核对 PyTorch、JAX F64、双步长中心差分、Hessian 对称性与嵌套组合。

## 输入与输出规模对计时的影响

[基准脚本](../../bench/autograd/autograd_jacobian.py)测量映射 `f(x) = (A @ x).square()` 的 Jacobian，以及标量目标 `sum(f(x))` 的 Hessian 和 HVP。脚本先验证解析结果，每次计时调用都包含重新执行前向。同一 Release 二进制，CPU 4，Rayon 和 OpenBLAS 各 1 线程，块大小 16，每轮 50 次，表中为 7 轮中位数，单位为微秒。

| dtype | 输入 → 输出 | jacrev | jacfwd | hessian | hvp |
| --- | ---: | ---: | ---: | ---: | ---: |
| F32 | 8 → 64 | 51.307 | 8.549 | 15.267 | 6.161 |
| F32 | 8 → 8 | 7.820 | 8.348 | 13.944 | 5.767 |
| F32 | 64 → 8 | 8.189 | 42.303 | 74.536 | 5.881 |
| F64 | 8 → 64 | 52.117 | 8.308 | 15.047 | 6.033 |
| F64 | 8 → 8 | 7.736 | 8.021 | 13.182 | 5.881 |
| F64 | 64 → 8 | 7.791 | 41.883 | 61.628 | 5.782 |

本例中，输入较少时按列扫描更快，输出较少时按行扫描更快。64 个 F64 输入的完整 Hessian 数据占 32,768 字节，同一目标的 HVP 结果占 512 字节。两者均为返回值的数据大小，不代表整个进程的峰值内存。脚本还输出块大小 1 的对照和各轮时间。

## 输入和输出规模的影响

[基准脚本](../../bench/autograd/autograd_jacobian.py)测量映射 `f(x) = (A @ x).square()` 的 Jacobian，以及标量目标 `sum(f(x))` 的 Hessian 和 HVP。先验证解析结果，每次计时调用均包括一次前向。使用同一 Release 扩展，CPU 4，Rayon 与 OpenBLAS 各 1 线程，块大小 16，每轮 50 次。表中是 7 轮中位数，单位为微秒。

| dtype | 输入 → 输出 | jacrev | jacfwd | hessian | hvp |
| --- | ---: | ---: | ---: | ---: | ---: |
| F32 | 8 → 64 | 51.307 | 8.549 | 15.267 | 6.161 |
| F32 | 8 → 8 | 7.820 | 8.348 | 13.944 | 5.767 |
| F32 | 64 → 8 | 8.189 | 42.303 | 74.536 | 5.881 |
| F64 | 8 → 64 | 52.117 | 8.308 | 15.047 | 6.033 |
| F64 | 8 → 8 | 7.736 | 8.021 | 13.182 | 5.881 |
| F64 | 64 → 8 | 7.791 | 41.883 | 61.628 | 5.782 |

本例中，输入较少时按列扫描更快，输出较少时按行扫描更快。64 个 F64 输入的完整 Hessian 数据占 32,768 字节，同一目标的 HVP 结果占 512 字节。两者均为返回值的数据大小，不代表进程峰值。脚本还输出块大小 1 的对照和各轮时间。

## 矩阵自由算子和高阶方向导数

在同一点反复计算 Ju、Jᵀv、Hu 或 Hᵀv 时，先构造一次算子。两个算子都返回[线性化对象](forward.md)，可跨线程复用。Jacobian 允许张量树输出，Hessian 算子要求标量目标。调用 Hessian 算子得到与参数相同的方向树，单参数直接返回该树。转置总是按位置参数返回元组。

```python
from rivet import Tensor
from rivet.autograd import directional_derivative, hessian_operator, jacobian_operator

x = Tensor([1., 2.], dtype="float64")
d = Tensor([2., -1.], dtype=x.dtype)
j = jacobian_operator(lambda t: t**3, x)
h = hessian_operator(lambda t: (t**3).sum(), x)
assert j(d).numpy().tolist() == [6., -12.]
assert h(d).numpy().tolist() == [12., -12.]
assert h.transpose(d)[0].numpy().tolist() == [12., -12.]
third = directional_derivative(lambda t: t**3, x, d, d, d)
assert third.numpy().tolist() == [48., -6.]
```

```rust
use rivet_core::{Device, Result, Tensor, autograd::{directional_derivative, hessian_operator}};
fn main() -> Result<()> {
    let x = Tensor::full(2f64, (), &Device::Cpu)?;
    let d = Tensor::full(1f64, (), &Device::Cpu)?;
    let h = hessian_operator(|t| t.powf(4.), &x)?;
    assert_eq!(h.apply_one(&d)?.to_scalar::<f64>()?, 48.);
    let third = directional_derivative(|t| t.powf(4.), &x, &[d.clone(), d.clone(), d])?;
    assert_eq!(third.to_scalar::<f64>()?, 48.);
    Ok(())
}
```

Rust 的 `jacobian_operator_many`、`hessian_operator_many`、`directional_many` 按位置传入多个张量，树接口使用 `_tree` 后缀。方向导数的阶数由方向数确定，每个方向均与完整输入同结构。方向固定于本次局部求导，外层仍可对方向求导。该接口不除以阶乘。多层嵌套会增加残差和调用栈占用。
