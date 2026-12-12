# 用一阶梯度训练线性回归

目标是最小化 `mean(((X @ W + b) - Y)²)`。下例使用三个样本、两个输入特征和两个输出。权重形状为 `[2, 2]`，偏置形状为 `[2]`，同一偏置会用于每个样本。

## Python

```python
from rivet import Tensor
from rivet.autograd import no_grad, value_and_grad

x = Tensor([[1., 2.], [2., -1.], [0., 1.]], dtype="float64")
y = Tensor([[1., 1.], [1., -1.], [2., 0.]], dtype="float64")
w = Tensor([[1., -1.], [2., 0.]], dtype="float64")
b = Tensor([1., -1.], dtype="float64")

def loss(w, b):
    return (x @ w + b - y).square().mean()

evaluate = value_and_grad(loss, argnums=(0, 1))
previous = float("inf")
for step in range(12):
    value, (dw, db) = evaluate(w, b)
    assert value.item() < previous
    previous = value.item()
    with no_grad():
        w = w - 0.05 * dw
        b = b - 0.05 * db
```

按上述 F64 输入和学习率，12 次更新后重新计算的均方误差约为 0.598622，初值约为 6.666667。

也可以用相同的 `loss` 和以下训练循环累积叶子梯度。每次更新后重新创建叶子，新的梯度槽初始为空。若要在多个小批次之间累积梯度，可在更新前让同一对叶子参与多次反传。需要提前清空时调用 `zero_grad()`。

```python
# 接上例，继续训练 12 步。
w, b = w.require_grad(), b.require_grad()
for step in range(12):
    value = loss(w, b)
    value.backward()
    assert value.detach().item() < previous
    previous = value.detach().item()
    with no_grad():
        w = w - 0.05 * w.grad
        b = b - 0.05 * b.grad
    w, b = w.require_grad(), b.require_grad()
```

## Rust

启用 `rivet-core` 的 `autograd` feature。Rust 的 `add` 要求同形，偏置项使用 `broadcast_add`。构造选择器时检查重复和空下标，调用时按指定顺序返回梯度。

```rust
use rivet_core::{Device, Result, Tensor, autograd::{no_grad, value_and_grad_wrt}};

fn main() -> Result<()> {
    let cpu = &Device::Cpu;
    let x = Tensor::from_slice(&[1f64, 2., 2., -1., 0., 1.], [3, 2], cpu)?;
    let y = Tensor::from_slice(&[1f64, 1., 1., -1., 2., 0.], [3, 2], cpu)?;
    let mut params = [
        Tensor::from_slice(&[1f64, -1., 2., 0.], [2, 2], cpu)?,
        Tensor::from_slice(&[1f64, -1.], 2, cpu)?,
    ];
    let loss = |p: &[Tensor]| {
        x.matmul(&p[0])?.broadcast_add(&p[1])?.sub(&y)?.square()?.mean_all()
    };
    let evaluate = value_and_grad_wrt(loss, [0, 1])?;
    let mut previous = f64::INFINITY;
    for _ in 0..12 {
        let (value, gradients) = evaluate(&params)?;
        let current = value.to_scalar::<f64>()?;
        assert!(current < previous);
        previous = current;
        for (p, g) in params.iter_mut().zip(gradients) {
            *p = no_grad(|| p.sub(&g.mul_scalar(0.05f64)?))?;
        }
    }
    Ok(())
}
```

## 如何检查第一步

设残差 `R = X @ W + b - Y`。均值除以全部 6 个输出元素，因此上游梯度为 `G = 2R / 6`。

| 量 | 计算式 | 初始值 |
| --- | --- | --- |
| 损失 | `mean(R²)` | 40 / 6 |
| 权重梯度 | `Xᵀ @ G` | `[[5/3, -7/3], [11/3, -5/3]]` |
| 偏置梯度 | `sum(G, dim=0)` | `[2, -2]` |

[Rust 测试](../../crates/rivet-core/tests/autograd/runtime/autograd_training.rs) 追踪旧参数和损失的弱引用，验证迭代后可以释放。[Python 测试](../../tests/autograd/runtime/test_autograd_training.py) 每步对照 NumPy 解析梯度和两种求导入口。

## 矩阵乘法规则

- Rust `matmul` 支持一维向量与二维矩阵的组合。`broadcast_matmul` 还支持前置批维广播。Python 的 `@`、`Tensor.matmul` 和 `rivet.linalg.matmul` 默认按批维广播，后两者可用 `broadcast=False` 禁用批维。单独使用 `dot`、`mv` 时分别要求向量对向量、矩阵对向量。
- 对矩阵乘积 `A @ B`，上游为 G 时，两侧贡献为 `G @ Bᵀ`、`Aᵀ @ G`。反向只交换最后两个维度。只求一侧时只保存另一侧的数值。
- 两个向量直接点积并返回标量。单个左向量临时增加行轴，右向量增加列轴。形状算子负责逆变换，批广播的反向规则将扩展轴求和一次。输入可以是预先构造的非连续视图，种子可以是不连续张量。
- 求导支持 CPU F32、F64。相关说明见[多输入求导](multi.md)、[广播与四则运算](arithmetic.md)和[归约与视图](shape.md)。

## 对优化过程求导

[五步更新示例](../../examples/differentiable_sgd.py)同时优化初值、学习率、动量和权重衰减的外层目标。内层每次调用 `sgd_step` 返回新参数和新速度，不写原参数的梯度槽。对参数 p、梯度 g、速度 v、学习率 η、动量 μ 和衰减 λ，计算

```text
v_next = g + λ p + μ v
p_next = p − η v_next
```

初始速度可省略，等价于零。省略动量或衰减时相应项为零。传入值为零的标量 Tensor 仍参与求导。超参数是 F32 或 F64 的零维 Tensor，按每个叶子的 dtype 计算。梯度和速度必须逐叶匹配参数的形状、类型和设备。Python 支持参数树，更新后保留静态配置，速度树的静态字段为 None。

```python
from rivet import Tensor
from rivet.autograd import grad, sgd_step

def objective(initial, rate):
    param = initial
    for _ in range(3):
        slope = grad(lambda t: (t - 3.).square())(param)
        param, _ = sgd_step(param, slope, rate)
    return (param - 2.).square()

dw, dr = grad(objective, (0, 1))(Tensor(1.), Tensor(0.125))
```

```rust
use rivet_core::{Device, Result, Tensor, autograd::{grad, grad_wrt, sgd_step}};
fn main() -> Result<()> {
    let outer = grad_wrt(|p| {
        let mut w = p[0].clone();
        let slope = grad(|x| x.sub_scalar(3f64)?.square());
        for _ in 0..3 {
            w = sgd_step(&w, &slope(&w)?, &p[1], None, None, None)?.0;
        }
        w.sub_scalar(2f64)?.square()
    }, [0, 1])?;
    let args = [Tensor::full(1f64, (), &Device::Cpu)?, Tensor::full(0.125f64, (), &Device::Cpu)?];
    let gradients = outer(&args)?;
    assert_eq!(gradients.len(), 2);
    Ok(())
}
```

Rust 的 `sgd_step_many` 按参数位置更新，`sgd_step_tree` 复用参数树的结构校验。共享同一张量的不同位置独立更新，外层求导按真实依赖累加。
