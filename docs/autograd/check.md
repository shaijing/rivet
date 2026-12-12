# 数值梯度检查

`gradcheck` 用中心差分对照反向传播。`gradgradcheck` 检查反向函数对输入及上游种子的导数。结果为布尔值。数值不一致、非有限斜率或步长太小以致非零方向的扰动舍入为原值，都会返回 false。输入、种子或选项不合法时报告错误。回调异常按原类型传播。

## Python

```python
from rivet import Tensor
from rivet.autograd import gradcheck, gradgradcheck

x = Tensor([0.2, -0.4], dtype="float64")
y = Tensor([1.5, 0.8], dtype="float64")
def f(a, b):
    return (a * b).sin(), (a + b).sum()

u = (Tensor([1., 0.]), Tensor([0., -1.]))
g = (Tensor([1., 2.]), Tensor(0.25))
assert gradcheck(f, (x, y), directions=u, seeds=g)
assert gradgradcheck(f, (x, y), directions=u, seeds=g, step=1e-5)
```

输入为单个 Tensor 时直接传入函数。输入为 tuple 或 list 时按位置展开。种子应与函数结果的 Tensor、tuple、list 或字符串键映射结构一致。所有方向和种子必须逐项匹配设备、dtype 与形状，允许非连续视图。省略 `directions` 或 `seeds` 会逐一检查对应空间的标准基，适合较小的样例。指定投影只验证给定的方向，应覆盖多组线性独立方向。

输入方向为 u，输出种子为 g，步长为 h。检查的解析量为 `⟨Jᵀg, u⟩`，数值量为 `⟨f(x + hu) − f(x − hu), g⟩ / (2h)`。多个 Tensor 的各项内积求和。差分与收缩按逻辑顺序以 F64 计算，前向仍采用原来的 dtype。函数会被调用多次，应保证确定性并避免副作用。若使用随机数，应使各次调用共享同一随机样本。

二阶检查将 `(x, g) → J(x)ᵀg` 作为待检查函数。默认对输入和种子空间分别检查各坐标。显式传入输入方向时，先检查该方向，再独立沿 g 检查种子依赖，避免两条路径的错误互相抵消。检查自定义反向规则时应分别运行两种检查器，错误的一阶公式本身也可能被正确地再次求导。

## 步长、容差与非光滑点

默认 `step=1e-6`、`atol=1e-7`、`rtol=1e-5`，针对条件良好的 F64 样例。误差不能超过 `atol + rtol * abs(数值量)`。F32 可先尝试步长 1e-3，再根据实际舍入与函数尺度确定容差。极小导数应另用零绝对容差检查符号和相对误差。

| Python `nonsmooth` | Rust `NonSmooth` | 规则 |
| --- | --- | --- |
| `"strict"` | `Strict` | 默认。使用 h 和 h/2 的单侧差分外推左右斜率，两侧不一致时失败 |
| `"central"` | `Central` | 仅检查中心差分。例如 abs 在零点能通过，但不代表该点可微 |
| `"subgradient"` | `Subgradient` | 左右斜率不一致时允许解析量落在两侧斜率之间，适用于指定的分段约定 |

## Rust

`autograd` feature 下，回调接收 `&[Tensor]`，返回 `Result<Vec<Tensor>>`。方向和种子的空切片表示自动生成基向量。`try_gradcheck` 和 `try_gradgradcheck` 可保留外部回调的错误类型。

```rust
use rivet_core::{Device, Result, Tensor, autograd::{gradcheck, gradgradcheck}};

fn main() -> Result<()> {
    let args = [Tensor::from_slice(&[0.2f64, 0.7], 2, &Device::Cpu)?];
    let f = |t: &[Tensor]| Ok(vec![t[0].square()?, t[0].sin()?]);
    assert!(gradcheck(f, &args, &[], &[], Default::default())?);
    assert!(gradgradcheck(f, &args, &[], &[], Default::default())?);
    Ok(())
}
```

[Rust 回归](../../crates/rivet-core/tests/autograd/validation/autograd_check.rs)与 [Python 回归](../../tests/autograd/validation/test_autograd_check.py)包括刻意返回错误斜率的自定义 VJP、反向切断种子、非连续种子、非光滑点及参考框架对照。
