# Scalar operands and PJRT specialization

The logical primitive schema records the Rust call signature. Its `param_rule`
specifies which parts of the non-tensor payload become device inputs when an
eager call is compiled. Rust can inspect
`OpId::AddScalar.primitive().param_rule.tensor_op()`. Python exposes the same
classification through `rv.Primitive("add_scalar").param_kind` and
`.tensor_op`. The corresponding `.param_rule` gives the operand side.
`rv.Tensor.op_info(name)` also exposes all three fields.

## Registry and cache key

| Registration in `define_ops!` | Eager execution |
| --- | --- |
| omitted | `Static` preserves structural options, including an empty payload |
| `param(Right BroadcastAdd)` | `Dynamic` appends a scalar and selects the binary primitive |
| `param(Left BroadcastSub)` | `Dynamic` prepends a scalar for reverse arithmetic |
| `param(Dynamic)` | Keep a specialized lowering with rank-zero operands |
| `param(Mixed)` | Pass scalar data separately and specialize on the remaining options |

The executable key retains the target, normalized operation, input specs,
physical layout and static options. For example, an i64 XOR mask is passed as
a rank-zero i64 input, preserving every bit even above 2⁵³. A second mask of
the same type shares the executable with the equivalent tensor call. A change
in dtype or broadcast structure may still require another compilation.

A literal inside a traced function stays in the recorded program so XLA can
fold it. A changing JIT argument should be supplied as a scalar argument or
rank-zero tensor. The Rust tensor APIs include `broadcast_mul`,
`affine_tensor`, `clamp_tensor`, `elu_tensor` and `leaky_relu_tensor`.
In Python these are available through normal arithmetic and the corresponding
`affine`, `clamp`, `elu` and `leaky_relu` methods. For example,

```python
@rv.jit
def scale(x, gain, bias):
    return x.affine(gain, bias).mul_scalar(0.25)
```

Here `0.25` is a literal. Changing `gain` and `bias` within their scalar
types reuses the compiled program. Use `static_argnums` or `static_argnames`
for a Python argument used to choose the graph or determine shapes.

## OpParams audit

The following groups cover the parameter variants. The classification
applies to compiled eager operations. Factories, mutation, host-only
operations and graph captures may bypass that cache entirely.

| Payload | Treatment |
| --- | --- |
| Scalar | Arithmetic, reverse sub/div, min/max, single-bound clamp, comparisons, atan2, hypot, remainder, fmod, floor division, shifts, bitwise operations and floating powers use binary operations. ELU, leaky ReLU, full-like and mask fill use rank-zero operands in their own lowering. |
| Clamp, Affine, Power | Dynamic bounds, multiplier and bias, or unsigned exponent. Power preserves the full u32 domain and multiplication order. Signed tensor exponents retain the separate powi contract. |
| OneHotFill, SliceFill, PadConstant, StackPadded, PadSequence | Dynamic fill values. Class count, ignored index, slice, extents, sample shape and side remain structural. |
| Close, NanToNum | Dynamic tolerances and replacement values. Equal-NaN policy and the presence of optional replacements remain structural. |
| None, Device, DType, Dim, Dims, DimKeep, DimsKeep, Shape, Factory, GridIndexing | Static signatures, axes, placement and shape. |
| Pad, PadAxis, SliceScatter, ScatterNd, SplitSizes, MoveDim, MoveDims, Roll, RollDims, Advanced, Repeats, Narrow, Index, GetOnDim, Unfold, Count, Offset, Diagonal, Slice, Split | Static layout and indexing choices. Dynamic slice starts, gather indices and scatter indices use tensor inputs. |
| OneHotAs, LengthsToMask, MaskedReduction, Histogram, BinCount, Quantile, Percentile, Descending, Sort, TopK, Stats, Correction, Decimals | Static outputs, selection, reduction and rounding policies, including histogram range and interpolation positions. |
| RngFloat, RngInteger, Multinomial, RandPerm, RandInt | Shape, bounds, sample count and replacement policy select the stream algorithm. The explicit RNG state is a tensor. |
| VectorNorm, Normalize, CosineSimilarity, FeatureNorm, Quantize, Dequantize | Static norm order, epsilon, axes, result type and feature shape. Quantization scale and zero point use tensor inputs. |
| Full, Arange, Eye, Linspace, Logspace, TriangleMask | Factory or capture parameters, including literals and values that determine shape. |
| Alpha, Exponent, NegativeSlope, Rotation | Mutation or auxiliary schema parameters. Floating activation and power codecs emit Scalar. |
| Tensordot, Equation, Transpose, Coefficients, BatchAddmv, Upper, Triangle, RankUpdate, GramUpdate, Symmetric, Triangular, MatrixCopy | Static contraction and linear algebra options. Coefficient specializations can omit operands when a zero factor suppresses a term. |
| Fft, Stft, MaxPool, AvgPool, Size1d, Size2d, Bilinear, Resize1d, Resize2d, Grid, Conv1d, Conv2d, Fold, Fold2d | Static transform, convolution, window and resampling configuration. |

The isolated `parameter_operands` integration test checks exact cache counts,
full-width integer values, mixed options and runtime errors. It also verifies
that a registered binary target accepts two operands.
