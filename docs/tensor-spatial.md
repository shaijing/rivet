# Tensor pooling, resampling, convolution and folding

The [Rust Tensor methods](../crates/rivet-core/src/tensor/ops/spatial.rs) and
[Python bindings](../crates/rivet-python/src/tensor/spatial.rs) use the same
[CPU kernels](../crates/rivet-core/src/backend/native/kernels/spatial/mod.rs). They read
strided views directly and return contiguous results of the input dtype.
Batch dimensions are optional. Empty batches are supported. Input spatial
dimensions must be positive.

| Rust `SpatialLayout` | Python image layouts | Python signal layouts |
| --- | --- | --- |
| `ChannelsFirst` (default) | `nchw`, `chw` | `ncw`, `cw` |
| `ChannelsLast` | `nhwc`, `hwc` | `nwc`, `wc` |

Python also accepts `channels_first` and `channels_last`. Spatial parameters
use height then width in either layout. Python accepts an integer for both
dimensions or a pair. Rust uses arrays. Maximum pooling, nearest resizing
and folding accept all numeric dtypes. The remaining operations require
F16, BF16, F32 or F64. Weights, bias and grids must match the input device
and dtype. Averages, weighted interpolation and convolutions accumulate in
F64 before casting to the output dtype.

## Pooling

`Pool2dOptions::new([kh, kw])` sets stride to the kernel size, with no padding.
Each output window starts at `index * stride - padding`. Only complete windows
within the symmetrically padded extent are emitted. Padding cannot exceed
half the kernel on either axis. `max_pool2d` skips padding and propagates
NaNs. `avg_pool2d` treats padding as zero by default in Python. Set
`count_include_pad=False` to divide by the in-bounds count.

`adaptive_avg_pool2d` and `adaptive_max_pool2d` take a positive output size.
For input length I and output length O, bin j covers the half-open range
`[floor(j I / O), ceil((j + 1) I / O))`. Bins can overlap.

## Resizing and grids

`interpolate1d` and `interpolate2d` take an output size and `ResizeOptions`.
The short forms `upsample_nearest1d`, `upsample_nearest2d` and
`upsample_bilinear2d` use the same rules.

| Python mode | Rust `ResizeMode` | Source index or coordinate |
| --- | --- | --- |
| `nearest` (default) | `Nearest` | `floor(j I / O)` |
| `nearest-exact` | `NearestExact` | `floor((j + 0.5) I / O)` |
| `linear` for signals, `bilinear` for images | `Linear` | `(j + 0.5) I / O - 0.5` |

Linear interpolation clips the triangular filter at the boundary and
renormalizes its weights. With `align_corners=True`, the coordinate becomes
`j (I - 1) / (O - 1)`, or zero when O equals one. With `antialias=True`, the
filter radius grows to `max(1, I / O)`. Antialiasing requires pixel-center
coordinates. Both flags default to false and are valid only for linear modes.

`grid_sample_2d` takes a grid of shape `[N, OH, OW, 2]` or `[OH, OW, 2]`.
The last dimension is normalized (x, y). `GridSampleOptions` defaults to
bilinear sampling with zero padding. Nearest uses ties-to-even rounding.
For coordinate g, the source position is `((g + 1) I - 1) / 2`, or
`(g + 1) (I - 1) / 2` with aligned corners. NaN coordinates map to −1.
`padding_mode` selects `zeros` for missing samples, `border` for clamping
or `reflection` for repeated reflection at −1 and 1 followed by clamping.

## Convolution and folding

`conv1d` and `conv2d` compute cross-correlation using weights shaped
`[Cout, Cin/groups, ...kernel]`. `conv_transpose1d` and `conv_transpose2d`
use `[Cin, Cout/groups, ...kernel]`. Layout does not change the weight axes.
Optional bias has shape `[Cout]`. Each group connects matching contiguous
blocks of input and output channels. Both counts must be divisible by groups.

Rust uses `ConvOptions<1>` or `ConvOptions<2>`. Stride s, dilation d and groups
default to one. Symmetric zero padding p and trailing output padding a
default to zero. For effective kernel extent `E = d (k - 1) + 1`, forward
output length is `floor((I + 2p - E) / s) + 1`. Transposed output length is
`(I - 1) s - 2p + E + a`, where a must be less than `max(s, d)`.
Only transposed convolutions accept nonzero output padding.

`fold(dim, output_size, step)` sums aligned windows back onto a single axis.
The last input axis holds the window contents. Python negative dimensions
refer to the folded operation's input including this last axis. `unfold`
continues to share input storage. Overlap increases the sum and uncovered
locations remain zero. Integer sums wrap in the original dtype.

```python
from rivet import Tensor

x = Tensor([1, 2, 3, 4, 5], dtype="int32")
windows = x.unfold(0, 3, 1)
assert windows.fold(0, 5, 1).numpy().tolist() == [1, 4, 9, 8, 5]
```

`fold2d(output_size, kernel_size, ...)` applies the same sum rule to columns
of shape `[N, C * KH * KW, L]` or `[C * KH * KW, L]`. Locations L follow the
row-major order of the forward windows. Rust uses `ConvOptions<2>` with
one group and zero output padding. The requested layout applies to the result.

## Relation to rivet-vision

The existing [RGB resize](../crates/rivet-vision/src/transforms/spatial/resize.rs)
implements Pillow-style U8 resampling with 22-bit fixed-point coefficients
and clipping between passes. Its nearest path increments pixel-center
coordinates. Tensor `nearest-exact` computes the centered index directly,
so floating-point ties can differ. Linear antialiasing shares the widening
rule and rounds only on output. Use the vision transform for Pillow parity.

The [structured mask geometry](../crates/rivet-vision/src/structured/geometry.rs)
also uses normalized pixel centers and nearest ties-to-even. Keep image
and annotation handling in vision. Pooling, grouped convolutions and folding
operate on arbitrary channel counts and belong in core. No existing vision
kernel provides these operations or requires a change to the transform pipeline.
