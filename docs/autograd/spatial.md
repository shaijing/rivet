# 卷积与池化的梯度

在 Rust 中启用 `rivet-core/autograd`，Python 已默认启用。沿用[空间算子的前向约定](../tensor/spatial.md)。本阶段范围为 CPU F32、F64 的 `conv1d`、`conv2d`、`conv_transpose1d`、`conv_transpose2d`、`avg_pool2d`、`max_pool2d` 及两种自适应池化。这些操作支持二阶函数变换。另见[网格采样](grid.md)和[插值、折叠](interpolation.md)。

## 数学与边界

- 普通卷积使用互相关。每个空间轴满足 `i = o * stride + k * dilation - padding`。转置卷积交换输入输出坐标的角色，满足 `o = i * stride + k * dilation - padding`。只处理组内通道和落在有效范围内的坐标对。转置卷积的 output_padding 只决定末端输出尺寸。
- 给定输出梯度 g，对每个有效的坐标对，将 `g * weight` 加到该输入的梯度，将 `g * input` 加到该权重的梯度。重叠部分累加。每个偏置梯度为对应输出通道上所有批次与空间位置的 g 之和，即使某个输出未覆盖任何输入，也要计入该偏置梯度。
- 1D 使用高度 1 的 2D 规则，普通权重为 `[Cout, Cin/groups, ...]`，转置权重为 `[Cin, Cout/groups, ...]`。输入可带或省略批维。通道前置、通道后置及非连续视图遵循相同的逻辑坐标映射，形状规则将梯度还原到原布局。
- 平均池化把 g 除以前向分母，向窗口内的每个有效位置累加。固定窗口的 `count_include_pad` 决定分母是否包含补零区域，补零位置不接收梯度。自适应窗口沿用前向的向下取整起点和向上取整终点，允许重叠。
- 最大池化按行优先扫描窗口。有限最大值并列时只传给第一个位置。窗口含 NaN 时遵循前向的覆盖顺序，将梯度给最后一个 NaN。边界补零不参与竞争。

## 数值预算与内存基线

以小型、有限且尺度接近 1 的确定性输入和任意非连续种子作对照。CPU F64 对 PyTorch 的相对和绝对容差均为 1e-10，F32 均为 2e-5。平滑点另用 F64 中心差分，步长 1e-6，误差预算 1e-6。池化并列、NaN 与空批次按上述离散约定单独检查。

每份输入、权重或种子有 N 个元素时，连续数据本身占 4N 或 8N 字节。反向只为所需的卷积输入梯度保留权重快照，为权重梯度保留输入快照。仅求偏置梯度时不保存输入、权重或偏置值。平均池化只记录形状和窗口参数。最大池化共享输入存储，反传重算获胜位置。共享视图可能延长原分配寿命。反向按请求的梯度直接写入最终分配，不展开 im2col 张量。窗口坐标、元数据和计算图管理的额外开销另计。

## Rust

```rust
use rivet_core::{ConvOptions, Device, Result, Tensor};

fn main() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2., 3.], [1, 3], &Device::Cpu)?.require_grad()?;
    let w = Tensor::from_slice(&[2f64, 3.], [1, 1, 2], &Device::Cpu)?.require_grad()?;
    x.conv1d(&w, None, ConvOptions::default())?.sum_all()?.backward()?;
    assert_eq!(x.grad()?.expect("dx").to_vec::<f64>()?, [2., 5., 3.]);
    assert_eq!(w.grad()?.expect("dw").to_vec::<f64>()?, [3., 5.]);
    Ok(())
}
```

## Python

```python
from rivet import Tensor
from rivet.autograd import value_and_grad

x = Tensor([[1., 2., 3.]], dtype="float64")
w = Tensor([[[2., 3.]]], dtype="float64")

def loss(x, w):
    return x.conv1d(w).sum()

value, (dx, dw) = value_and_grad(loss, argnums=(0, 1))(x, w)
assert value.item() == 21.
assert dx.numpy().tolist() == [[2., 5., 3.]]
assert dw.numpy().tolist() == [[[3., 5.]]]
```

[卷积与池化内核](../../crates/rivet-core/src/cpu_backend/spatial) 与 [梯度规则](../../crates/rivet-core/src/autograd/rules/spatial.rs) 的验收包含 [Rust 分量差分测试](../../crates/rivet-core/tests/autograd/operators/autograd_spatial.rs) 和 [Python 对照测试](../../tests/autograd/operators/test_autograd_spatial.py)。

## 二阶规则

卷积 B(x,w) 对两个输入分别线性。将输入梯度沿方向 h 投影后，对种子的导数是 B(h,w)，对 w 的导数是以 h 代替 x 的权重反传。交换角色可得另一混合偏导。偏置只需在空间和批次轴上求和。反传内核统一使用 NCHW，外围置换恢复用户的通道顺序。

平均池化散射再求导使用原窗口和相同的除数。最大池化固定前向位置，有限并列取首个，存在 NaN 时取最后一个 NaN。对种子的导数在这些位置读取方向。对输入本身，固定种子和选点下的二阶导数取零，切换边界处不保证经典二阶导数存在。
