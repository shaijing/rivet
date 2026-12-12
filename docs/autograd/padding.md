# 填充与变长批次的梯度

CPU F32、F64 支持叶子反传、函数式 VJP 和两层函数求导。Rust 开启 `rivet-core/autograd`，Python 调用同一套 Rust 实现。填充宽度、模式、标量填充值、长度和掩码均不求导。

## 填充坐标

[填充接口](../tensor/backends.md#padding)接收末尾若干轴的 `(before, after)` 宽度对，按轴顺序排列。例如矩阵的 `[(1, 2), (2, 1)]` 在上、下、左、右分别加 1、2、2、1 个元素。只给一个宽度对时只填最后一轴。零宽度保留原存储，标量只能接收空列表。

令某轴输入长度为 n，输出位置为 i，局部坐标为 j = i − before。落在输入范围内时直接读取 j。越界时按下表选取来源。

| Rust 与 Python | 越界时的前向值 | 对输入的梯度 |
| --- | --- | --- |
| `PadMode::Zero`、`"zero"`、`"constant"`，以及 `pad_constant`、`pad_with_zeros` | 标量填充值，默认 0 | 裁剪掉填充部分。即使该处种子为 NaN 或 Inf，也不参与求和。 |
| `PadMode::Edge`、`"edge"`、`pad_with_same` | 最近的端点 | 逐项累加到首、尾元素。该模式对应 PyTorch 的 `replicate`。 |
| `PadMode::Reflect`、`"reflect"` | 左侧用 −j，右侧用 2(n−1)−j，不重复端点 | 加到被镜像的内部元素。每侧宽度必须小于 n。 |
| `PadMode::Circular`、`"circular"` | 取 j 对 n 的非负余数 | 加到周期对应位置。单边宽度可以超过 n，支持多个完整周期。 |

常量填充可扩展空轴。其他模式若要对某轴添加元素，该轴必须非空。未填充的空轴使输出仍为空。`pad_with_same` 延续已有约定，非零填充要求整个输入非空。多轴边界同时映射，角点的每次重复都会贡献梯度。

## 变长序列与不同形状的样本

- [pad_sequence](../tensor/data.md) 对齐第一个轴，其他轴形状必须一致。设最长长度为 L，当前长度为 n。右填充取种子中该样本的前 n 行，左填充取从 L−n 开始的 n 行。空样本收到同形空梯度。I64 长度和 `lengths_to_mask` 的 U8 掩码不带历史。
- [stack_padded](../tensor/parity.md) 将每个样本放在对应切片的原点，并在各轴末尾补齐到指定形状。反传沿每个轴截取该样本原始范围。多次使用同一张量时，各位置先独立裁剪，再累加到共同的父节点。

批次节点只记录原始维度和填充方向，偏移由批次形状推导。常量填充和批次反传使用视图裁剪，保留返回的梯度视图也可能延长种子存储的寿命。其他模式直接累加到输入形状的独占缓冲区，复用前向坐标映射。对反传种子再求导时，常量区域的方向为零，其他边界模式重放相同的填充规则。

## 示例

```python
import numpy as np
from rivet import Tensor
from rivet.autograd import grad

x = Tensor([1., 2., 3.], dtype="float64")
assert x.pad([(1, 2)], "circular").numpy().tolist() == [3., 1., 2., 3., 1., 2.]
df = grad(lambda t: t.pad([(1, 2)], "circular").square().sum())
np.testing.assert_array_equal(df(x).numpy(), [4., 8., 12.])
np.testing.assert_array_equal(grad(lambda t: df(t).sum())(x).numpy(), [4., 4., 4.])

def loss(t):
    batch, lengths = Tensor.pad_sequence(
        [t, t[:1], t[:0]], padding_side="left", return_lengths=True
    )
    assert not lengths.requires_grad
    return batch.sum()

np.testing.assert_array_equal(grad(loss)(x).numpy(), [2., 1., 1.])
```

```rust
use rivet_core::{Device, PadMode, PaddingSide, Result, Tensor, autograd::grad};

fn main() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2., 3.], 3, &Device::Cpu)?;
    let dx = grad(|t| t.pad(&[(1, 2)], PadMode::Circular)?.sum_all())(&x)?;
    assert_eq!(dx.to_vec::<f64>()?, [2., 2., 2.]);
    let dx = grad(|t| {
        let short = t.narrow(0, 0, 1)?;
        let (batch, _) = Tensor::pad_sequence(&[t, &short], 0f64, PaddingSide::Left)?;
        batch.sum_all()
    })(&x)?;
    assert_eq!(dx.to_vec::<f64>()?, [2., 1., 1.]);
    Ok(())
}
```

[Rust 测试](../../crates/rivet-core/tests/autograd/operators/autograd_padding.rs)覆盖多周期回绕、角点累加、空轴、复用和释放。[Python 测试](../../tests/autograd/operators/test_autograd_padding.py)检查非连续布局、广播、左右填充和重复样本，用 F64 中心差分、PyTorch 反向求导和 JAX x64 的 `jvp(grad(...))` 核对一阶梯度与 Hessian 向量积。
