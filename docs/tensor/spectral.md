# FFT and short-time spectra

Spectral operations support F32 and F64 CPU tensors. Each complex number
occupies two positions on a trailing axis, ordered real then imaginary.
This keeps the same floating dtype in Rust and Python. Signed transform
axes exclude the pair axis, so `dim=-1` always targets the last signal
axis. Leading and trailing batch axes retain their order.

| Operation | Input | Output for transform length n |
| --- | --- | --- |
| `fft` | Real | n complex bins |
| `fft_complex` | Complex | n complex bins |
| `ifft` | Complex | n complex samples |
| `rfft` | Real | floor(n / 2) + 1 complex bins |
| `irfft` | One-sided complex | n real samples |

An explicit positive `n` crops or zero-pads the input along the transform
axis. For `irfft` this adjusts the number of one-sided bins, sets the DC
and even-length Nyquist imaginary components to zero and restores conjugate
symmetry. The default length is the input axis size, except for `irfft`
which assumes `2 * (bins - 1)`. Pass the original length for odd signals.

| Python norm | Rust FftNorm | Forward factor | Inverse factor |
| --- | --- | --- | --- |
| `"backward"` (default) | `Backward` | 1 | 1 / n |
| `"forward"` | `Forward` | 1 / n | 1 |
| `"ortho"` | `Ortho` | 1 / sqrt(n) | 1 / sqrt(n) |

```python
import numpy as np
from rivet import Tensor

signal = Tensor([0., 1., 0., -1., 0.], dtype="float64")
spectrum = signal.rfft(norm="ortho")
assert spectrum.shape == (3, 2)
restored = spectrum.irfft(n=5, norm="ortho")
np.testing.assert_allclose(restored.numpy(), signal.numpy(), atol=1e-12)
```

## Short-time Fourier transform

`stft` processes the final real input axis in frames of `n_fft` samples.
The default hop is `max(1, n_fft // 4)`. Centering adds `n_fft // 2` zeros
on both ends. Set `center=False` for unpadded frames. Incomplete trailing
frames are dropped. A signal shorter than one frame after padding yields
zero frames. The default rectangular window covers the entire frame.
Supply a one-dimensional window in the input dtype for other weightings.
Shorter windows are padded with zeros on both sides, with any extra zero
on the right.

Output shape is `[..., bins, frames, 2]`. One-sided output is the default.
Set `onesided=False` for all frequencies. The scaling factor follows the
forward FFT convention for each frame.

```rust
use rivet_core::{Device, StftOptions, Tensor};

let signal = Tensor::from_slice(&[1f32, 2., 3., 4.], [4], &Device::Cpu)?;
let mut options = StftOptions::new(4);
options.center = false;
let frames = signal.stft(options, None)?;
assert_eq!(frames.dims(), [3, 1, 2]);
```

These transforms share the RustFFT implementation already used by Rivet's
image and volume operators. One plan and workspace serve all lanes or
frames within a call, including strided input views.
