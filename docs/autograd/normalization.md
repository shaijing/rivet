# 特征归一化的梯度

[LayerNorm 与 RMSNorm](../tensor/contractions.md) 支持 CPU F32、F64 输入的反向传播。Rust 需开启 `rivet-core/autograd`，Python 直接调用同一个 Rust 算子。使用 `x.supports_backward("layer_norm")` 或 `x.supports_backward("rms_norm")` 查询能力。

## 分组和参数

- `normalized_shape` 必须精确匹配输入末尾的一组非空维度。每个前置索引对应一组独立的统计量。前置批维可以为空，输入梯度保留相同空形状，参与运算的权重和偏置收到同形零梯度。
- `weight` 和 LayerNorm 的 `bias` 需与输入同 dtype、同设备，且能广播到特征形状。缺少权重等效于 1，缺少偏置等效于 0。
- `eps` 是有限正浮点常量，加到方差或均方值上以后再开平方。其本身没有求导位置。LayerNorm 使用总体方差，每组除以特征总数。

## 反向公式

下式中的 mean 仅沿特征轴求均值并保留维度。设 LayerNorm 的 u 为 `x - mean(x)`，RMSNorm 的 u 为 x。两个算子共用 `r = 1 / sqrt(mean(u²) + eps)` 和 `z = u * r`。给定输出梯度 g，令 `h = g * weight`。

| 输入 | 梯度 |
| --- | --- |
| LayerNorm 的 x | `r * (h - mean(h) - z * mean(h * z))` |
| RMSNorm 的 x | `r * (h - z * mean(h * z))` |
| 权重 | 将 `g * z` 求和还原到权重形状 |
| 偏置 | 将 g 求和还原到偏置形状 |

[融合规则](../../crates/rivet-core/src/autograd/rules/normalization.rs) 与前向共用缩放后的 F64 分组统计量计算，避免极大输入直接平方溢出。只求偏置梯度时无需保存任何输入数值。求权重梯度时从输入重新计算 z，允许权重为零。仅在输入需要梯度时保存可选权重值。每个参数的广播维度只还原一次。

```python
from rivet import Tensor
from rivet.autograd import value_and_grad

x = Tensor([[1., 3.], [2., 4.]], dtype="float64")
w = Tensor([2., 3.], dtype="float64")
b = Tensor([1.], dtype="float64")

def loss(x, w, b):
    return x.layer_norm(2, weight=w, bias=b, eps=3.).sum()

value, (dx, dw, db) = value_and_grad(loss, argnums=(0, 1, 2))(x, w, b)
assert value.item() == 5.
assert dx.numpy().tolist() == [[-0.1875, 0.1875], [-0.1875, 0.1875]]
assert dw.numpy().tolist() == [-1., 1.]
assert db.numpy().tolist() == [4.]
```

```rust
use rivet_core::{Device, Result, Tensor};

fn main() -> Result<()> {
    let x = Tensor::zeros([2, 3], rivet_core::DType::F64, &Device::Cpu)?.require_grad()?;
    x.rms_norm(&[3], None, 0.25)?.sum_all()?.backward()?;
    assert_eq!(x.grad()?.expect("x").to_vec::<f64>()?, [2.; 6]);
    Ok(())
}
```

## 混合偏导

记中心化数据为 c，RMSNorm 直接取 c=x。令 r 为逆标准差，z=c·r，m 为特征数。对 r 的上游标量 h，输入贡献为 −h·z·r²/m。嵌套求导把 F32 输入、权重和种子可微地提升为 F64，返回时还原 dtype。内层使用相同的缩放统计量恢复 r，反传乘积按数量级缩放，避免常量行遇到极小 eps 时计算出 0×∞。权重通过逐元素乘法和广播归约参与混合偏导，偏置仅经种子起作用。见 [方向差分](../../tests/autograd/validation/test_autograd_adjoint.py)。
