# 插值与窗口折叠的反向传播

[空间算子](../tensor/spatial.md)中的插值、上采样与窗口折叠在 CPU F32、F64 上支持一阶反传和两层函数变换。Rust 需开启 `autograd`。Python 使用相同的 Rust 核心。尺寸、步幅、填充、膨胀、采样模式和布局选项均为常量。每次应用 VJP 时使用输出形状的种子。

## 插值

`interpolate1d` 在信号上增加一个长度为 1 的空间轴，和 `interpolate2d` 共用采样规则。`upsample_nearest1d`、`upsample_nearest2d` 和 `upsample_bilinear2d` 使用相同的反向实现。带批次和不带批次、通道在前和通道在后的输入都返回原始逻辑形状的梯度。

令 I、O 分别为一条轴的输入长度和输出长度，j 为输出坐标。

| 模式 | 输入坐标 | 反向贡献 |
| --- | --- | --- |
| nearest | floor(j I / O) | 选中位置接收完整种子，多个输出选中同一位置时相加 |
| nearest-exact | floor((j + 0.5) I / O) | 同上，按像素中心选择 |
| linear、bilinear | (j + 0.5) I / O − 0.5 | 按前向三角核的归一化权重分配 |

`align_corners=True` 时，线性坐标改为 j(I−1)/(O−1)，O 为 1 时取 0。`antialias=True` 时，三角核半径扩展到 max(1, I/O)，只允许像素中心坐标。边界处先裁除范围外的样本，再按剩余权重归一化。二维权重是两轴归一化权重的乘积。零权重位置不读取种子。

反向节点只保存输入尺寸和选项，无需保留像素。反传复用前向坐标函数，沿每个轴收集各输入位置对应的输出坐标和权重。紧凑的两张表在批次和通道之间共享。每个位置使用 F64 累加后写入最终 dtype，不需要逐像素的原子操作。空批次和零通道直接返回对应的空张量，空间尺寸必须为正。

## 折叠

- `fold(dim, output_size, step)` 将输入末轴上的窗口按步幅相加。其反向等价于对种子执行 `unfold(dim, window_size, step)`。重叠位置的种子会出现在多个窗口中，间隙的种子不会被读取。窗口宽度为零时，输入梯度仍为空。
- `fold2d` 接受形状为 `[N, C*KH*KW, L]` 或 `[C*KH*KW, L]` 的列张量。反向把图像种子提取成相同顺序的列。第 (oy, ox) 个窗口内的 (ky, kx) 对应图像坐标 (oy × sy + ky × dy − py, ox × sx + kx × dx − px)，其中 s 表示步幅，d 表示膨胀，p 表示填充。越界元素直接写零。所有窗口共用源视图，无需分配带填充的图像。

以上算子对数据都是线性映射 A。对固定种子 g，Aᵀg 与原输入值无关。对 g 再求导时沿用 A。平方和损失的 Hessian 向量积为 2AᵀAv，包含重叠和重复采样的贡献。

## 示例

```python
import numpy as np
from rivet import Tensor
from rivet.autograd import grad

x = Tensor([[1., 3.]], dtype="float64")
dx = grad(lambda t: t.interpolate1d(4, mode="linear").sum())(x)
np.testing.assert_array_equal(dx.numpy(), [[2., 2.]])

columns = Tensor.ones((4, 4), dtype="float64")
df = grad(lambda t: t.fold2d((3, 3), (2, 2)).square().sum())
hv = grad(lambda t: df(t).sum())(columns)
np.testing.assert_array_equal(hv.numpy()[0], [2., 4., 4., 8.])
```

```rust
use rivet_core::{Device, Result, Tensor, autograd::vjp};

fn main() -> Result<()> {
    let x = Tensor::arange(1f64, 6., &Device::Cpu)?;
    let windows = x.unfold(0, 3, 1)?;
    let (_, pb) = vjp(|t| t.fold(0, 5, 1), &windows)?;
    assert_eq!(pb.apply(&x)?.to_vec::<f64>()?, windows.to_vec::<f64>()?);
    Ok(())
}
```

[Rust 测试](../../crates/rivet-core/tests/autograd/operators/autograd_interpolation.rs)检查实内积恒等式、伴随再取伴随、空维和输入存储释放。[Python 测试](../../tests/autograd/operators/test_autograd_interpolation.py)使用非连续种子、F64 中心差分、PyTorch 和 JAX x64 对照。JAX 对照中使用 nearest 对应 Rivet 的 nearest-exact，用 `conv_general_dilated_patches` 及其线性转置核对窗口提取和折叠。
