# 低精度输入与 F32 梯度

## 范围与数学约定

Rust 开启 `rivet-core/autograd` 后，CPU F16 与 BF16 数据可通过 `x.require_grad_f32()` 显式提升为独立的 F32 叶子。Python 扩展启用同一接口。转换按输入逻辑顺序读取，输出连续、保持形状，包含切片、转置、广播和空轴。普通的 `require_grad()` 仍接受 F32 和 F64。对半精度原值查询 `supports_backward` 仍为 false。

记半精度中实际存下的值为 q，令 `p = float32(q)`。有限的 q 在 F32 中均可精确表示。反传计算 `∂loss(p)/∂p`，即对提升后的实数参数求导。原始 q 不接收梯度。每次显式提升分配独立叶子，重复反传应持有同一个 p。使用函数式求导时，把 p 作为参数传给 `grad`。需要半精度副本时可以在更新后对脱离历史的值显式转换。训练时可组合 [CPU 自动混合精度](mixed-precision.md)和[固定或动态损失缩放](scaler.md)。显式 `require_grad_f32` 仍会创建新叶子，整数或量化数据没有隐式直通梯度。

## 显式提升和自动混合精度

只需要稳定归约和完整 F32 运算时，使用 `require_grad_f32()`。需要在不同运算之间切换精度时，使用 `MixedPrecision("bfloat16").master_parameter(x)` 配合 `autocast`。在 CPU 上，普通矩阵乘法的输入和输出按 F16 或 BF16 舍入，返回 F32 训练值，乘数快照以低精度保存。融合乘加和卷积使用低精度舍入后的乘数与 F32 内核，归约和梯度保留 F32。F64 路径不自动降级。具体算子和累积规则见[精度策略表](mixed-precision.md)。

F32 转 BF16 现在直接对原始 F32 尾数做最近偶数舍入。旧转换经由 F64 进入会先截断低位的转换函数，对略高于中点的输入可能误判为精确中点。例如 F32 位模式 `0x3f808001` 应舍入到 1.0078125，旧路径返回 1。连续、切片和转置输入使用相同规则。[布局回归](../../crates/rivet-core/tests/tensor/tensor_bfloat_rounding.rs)在关闭或开启 autograd 时均会运行。

## 计算精度与内存基线

下表描述未启用自动混合精度时的行为。

| 路径 | F16 | BF16 | 显式提升后 |
| --- | --- | --- | --- |
| 输入值有效位数（含隐含位） | 11 | 8 | 24，保留输入已有的舍入 |
| 逐元素乘法结果 | F16 | BF16 | F32 |
| sum 顺序累积及输出 | F16 | BF16 | F32 |
| mean 浮点累积与输出 | F64 → F16 | F64 → BF16 | F64 → F32 |
| 叶子梯度、跨次累加与函数式返回 | 无 | 无 | F32 |

依据 [CPU 归约实现](../../crates/rivet-core/src/cpu_backend/utils.rs) 与 [多轴归约实现](../../crates/rivet-core/src/cpu_backend/reductions.rs)。半精度的 sum 会在每次相加后舍入，例如顺序累加 4096 个 1，F16 可能停在 2048，BF16 可能停在 256。训练应在归约前提升输入。

对 N 个元素，连续半精度源数据占 2N 字节，新的叶子独立占 4N 字节。若保留源数据、叶子和一份稠密 F32 梯度，三者数据量合计 10N 字节。该预算不计图节点、对齐开销、临时缓冲和额外快照。广播梯度实际存储可能更小。源数据若为切片，按其底层分配另计。

## 误差预算与极值

- F64 参考先读取已存储的 q，再评估 `mean(p²)` 和 `2p/N`。对有限、良态、幅度在 0.1 到 4 之间的测试样本，损失和梯度采用 `rtol=2e-6`、`atol=1e-8`。原始实数写入半精度时的舍入独立核对。
- F16 的 256 平方超出 F16 范围，提升后可在 F32 中表示。F16 的 2⁻¹⁴ 平方在 F16 中下溢为零，提升后仍可表示。
- BF16 和 F32 的指数位数相同。BF16 的 2⁶⁴ 平方即便提升后也会溢出，2⁻⁸⁰ 平方也会在 F32 中下溢。显式提升能保留较小的次正规结果，例如 2⁻⁶⁸ 的平方。极值用精确值或零、无穷分类验证。提升无法还原输入写入时已丢失的值。
- [Rust 测试](../../crates/rivet-core/tests/autograd/precision/autograd_precision.rs) 和 [Python 测试](../../tests/autograd/precision/test_autograd_precision.py) 验证前向、归约、梯度精度和存储。

在本机用 `[0.101, -0.333, 1.124, -3.81, -0.8]` 写入两种格式，并对存下的 q 计算平方均值。后三列的参考为相同 q 上的 F64 损失与梯度。样例用于复现舍入路径，其他数据的误差取决于尺度与条件数。

| 格式 | 最大输入舍入误差 | 直接半精度损失绝对误差 | 提升后损失绝对误差 | 提升后梯度最大绝对误差 |
| --- | ---: | ---: | ---: | ---: |
| F16 | 5.47e-4 | 1.65e-3 | 1.27e-8 | 4.77e-8 |
| BF16 | 2.50e-3 | 1.48e-6 | 4.77e-8 | 2.38e-8 |

## 示例

```python
from rivet import Tensor

q = Tensor([256., -3.], dtype="float32").astype("float16")
p = q.require_grad_f32()
loss = p.square().sum()
loss.backward()
assert loss.detach().item() == 65545.
assert p.grad.dtype == "float32" and q.grad is None
assert p.grad.numpy().tolist() == [512., -6.]
```

```rust
use rivet_core::{DType, Device, Result, Tensor};

fn main() -> Result<()> {
    let q = Tensor::from_slice(&[256f32, -3.], 2, &Device::Cpu)?.to_dtype(DType::F16)?;
    let p = q.require_grad_f32()?;
    let loss = p.square()?.sum_all()?;
    loss.backward()?;
    assert_eq!(loss.detach().to_scalar::<f32>()?, 65545.);
    assert_eq!(p.grad()?.expect("leaf gradient").to_vec::<f32>()?, [512., -6.]);
    assert!(q.grad()?.is_none());
    Ok(())
}
```
