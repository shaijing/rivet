# 频域算子的一阶伴随

## 范围、误差与内存预算

[频域前向接口](tensor-spectral.md)的 CPU F32 与 F64 支持一阶反传。Rust 启用 `rivet-core/autograd`，Python 复用相同的 Rust 调用。复数用末轴的两个实数表示，内积是对应实部与虚部乘积之和。求导输入包括信号和可选的 STFT 窗口，变换长度、轴、归一化方式与帧选项均为常量。

- 在小规模、有界、良态输入上用实内积恒等式和中心差分验证。F64 伴随测试的绝对及相对容差为 1e-10，差分测试取步长 1e-6、绝对及相对容差 1e-7。F32 参考误差预算为 5e-5。长序列与大量帧重叠可能增加累计舍入误差。
- 基线是每次前向的一份 RustFFT 计划、长度 n 的复数缓冲区以及计划指定的临时空间。反传在各通道和各帧间复用同规模工作区，直接写入最终梯度。帧梯度按需累加，避免分配完整的时域帧矩阵。
- FFT 家族是线性算子，记录形状、轴、长度、方向和缩放方式即可。STFT 对信号与窗口分别线性，求信号梯度需要窗口，求窗口梯度需要信号。快照共享底层存储，保留非连续布局。两个位置都要梯度时分别执行其伴随。

## 从变换到伴随

设 F 是未缩放的离散傅里叶变换，F* 为未缩放的反向变换，满足 F* F = n I。伴随使用原算子的缩放因子并交换变换方向。对 RustFFT 的正反向计划，`backward` 与 `forward` 的缩放约定互换，`ortho` 保持不变。

| 前向 | 上游种子 g 对输入的贡献（省略缩放） |
| --- | --- |
| `fft` | 取 F* g 的实部 |
| `fft_complex` | F* g，保留两分量 |
| `ifft` | F g，保留两分量 |
| `rfft` | 未返回的频率填零，再取 F* g 的实部 |
| `irfft` | 取 F g 的单边部分，内部频率乘 2，直流及偶数长度的 Nyquist 频率仅保留实部且不加倍 |

奇数长度的末个单边频率仍有共轭伙伴。长度为 1 或 2 时没有内部频率。前向裁剪的输入位置梯度补零，前向补零的位置在反向时丢弃，返回形状始终匹配原始逻辑输入。

## STFT

对每帧按 `onesided` 选择 `rfft` 或 `fft` 的伴随，得到实序列 q。设 p 为信号两侧的填充宽度，o 为短窗口在帧内的起点。第 m 帧、窗口位置 i 对应信号位置 j = m × hop_length + o + i − p。只有有效的 j 才参与累加。

- 信号梯度在 j 处累加 q[o+i] × window[i]。默认矩形窗口取 1。
- 窗口梯度在 i 处累加 q[o+i] × signal[j]，合并所有批次和重叠帧。
- 未覆盖的尾部、帧间空隙与零帧输入的梯度为零。不会按覆盖次数额外平均。

## 用法与验收

```python
import numpy as np
from rivet import Tensor
from rivet.autograd import grad

x = Tensor([1., 2., 3., 4., 5.], dtype="float64")
# 每个样本的梯度等于覆盖它的帧数。
df = grad(lambda t: t.stft(3, 1, center=False)[0, :, 0].sum())
np.testing.assert_array_equal(df(x).numpy(), [1., 2., 3., 2., 1.])
```

```rust
use rivet_core::{Device, FftNorm, Result, Tensor, autograd::grad};

fn main() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2., 3., 4., 5.], 5, &Device::Cpu)?;
    let energy = |t: &Tensor| {
        t.rfft(-1, None, FftNorm::Ortho)?
            .irfft(-1, Some(5), FftNorm::Ortho)?.square()?.sum_all()
    };
    let dx = grad(energy)(&x)?;
    for (g, v) in dx.to_vec::<f64>()?.into_iter().zip(x.to_vec::<f64>()?) {
        assert!((g - 2. * v).abs() < 1e-10);
    }
    Ok(())
}
```

[Rust 测试](../crates/rivet-core/tests/autograd_spectral.rs)验证各变换的实内积恒等式、退化长度、空帧、相同底层值与快照释放。[Python 测试](../tests/test_autograd_spectral.py)使用 NumPy 中心差分验证窗口和信号，并在安装 PyTorch 后核对频域变换的种子反传。对奇数长度的单边谱往返，`irfft` 需要显式指定原始长度。
