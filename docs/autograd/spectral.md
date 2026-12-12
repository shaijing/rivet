# 频域算子的一阶伴随与二阶求导

## 范围、误差与内存预算

[频域前向接口](../tensor/spectral.md)的 CPU F32 与 F64 支持一阶反传和两层函数求导。Rust 启用 `rivet-core/autograd`，Python 复用相同的 Rust 调用。复数用末轴的两个实数表示，内积是对应实部与虚部乘积之和。求导输入包括信号和可选的 STFT 窗口，变换长度、轴、归一化方式与帧选项均为常量。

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

## 伴随的反传

对于任一 FFT 变换 A，内层 VJP 为 A* g。在外层用方向 u 对该结果作实内积，对 g 的梯度为 A u。这里沿用原变换的轴、长度和归一化方式，裁剪、补零和单边频谱也遵守原变换约定。固定 g 时，VJP 对原输入的二阶导数为零。若 g 随原输入而变，例如频谱平方和的梯度，就要沿 g 的历史继续反传。

记 STFT 为 S(x, w)。对信号求导后再与方向 u 作内积，得到 ⟨g, S(u, w)⟩。对窗口求导后再与方向 v 作内积，得到 ⟨g, S(x, v)⟩。

- 对 g 求导时，分别计算 S(u, w) 和 S(x, v)。默认矩形窗口和固定窗口同样适用。
- 对 w 或 x 求混合偏导时，保留频域种子 g，把 u 作为信号或 v 作为窗口，调用对应的窗口或信号伴随。所有重叠和批次仍按原帧位置累加。
- 外层只在需要求相应偏导时保留种子或另一操作数的快照。空信号和零帧返回同形零贡献。显式 `backward` 的叶子槽仍保存无历史梯度。

## 用法与验收

```python
import numpy as np
from rivet import Tensor
from rivet.autograd import grad

x = Tensor([1., 2., 3., 4., 5.], dtype="float64")
# 每个样本的梯度等于覆盖它的帧数。
df = grad(lambda t: t.stft(3, 1, center=False)[0, :, 0].sum())
np.testing.assert_array_equal(df(x).numpy(), [1., 2., 3., 2., 1.])

# 单帧的正交全谱能量为 sum((x * w)**2)。
w = Tensor([2., 1., 0., -1., -2.], dtype="float64")
def energy(t, window):
    y = t.stft(5, 1, window, center=False, onesided=False, norm="ortho")
    return y.square().sum()

dx = grad(energy, argnums=0)
mixed = grad(lambda t, w: dx(t, w).sum(), argnums=1)(x, w)
np.testing.assert_allclose(mixed.numpy(), 4 * x.numpy() * w.numpy(), atol=1e-10)
```

```rust
use rivet_core::{Device, FftNorm, Result, Tensor, autograd::grad};

fn main() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2., 3., 4., 5.], 5, &Device::Cpu)?;
    let energy = |t: &Tensor| {
        t.rfft(-1, None, FftNorm::Ortho)?
            .irfft(-1, Some(5), FftNorm::Ortho)?.square()?.sum_all()
    };
    let df = grad(energy);
    let dx = df(&x)?;
    let hv = grad(|t| df(t)?.sum_all())(&x)?;
    for value in hv.to_vec::<f64>()? {
        assert!((value - 2.).abs() < 1e-10);
    }
    for (g, v) in dx.to_vec::<f64>()?.into_iter().zip(x.to_vec::<f64>()?) {
        assert!((g - 2. * v).abs() < 1e-10);
    }
    Ok(())
}
```

[Rust 测试](../../crates/rivet-core/tests/autograd/operators/autograd_spectral.rs)验证各变换的实内积恒等式、退化长度、空帧、相同底层值与快照释放。[Python 测试](../../tests/autograd/operators/test_autograd_spectral.py)使用 NumPy 中心差分验证窗口和信号，并在安装 PyTorch 后核对频域变换的种子反传。对奇数长度的单边谱往返，`irfft` 需要显式指定原始长度。

二阶测试检查了每个 FFT 入口的伴随再取伴随、非连续种子、退化长度、单双边 STFT、共享窗口与快照释放。F64 Hessian 向量积对照步长 1e-5 和 1e-6 的中心差分，绝对和相对容差均为 1e-7。安装 PyTorch 后可用两次反向求导对照 FFT 与 STFT。安装 JAX 后另用 x64 的 `jvp(grad(...))` 验证 FFT 家族与 STFT 信号、窗口的联合 Hessian 向量积，框架对照的绝对和相对容差均为 1e-10。
