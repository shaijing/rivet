//! Convert registry arguments to the same operands used by named calls.
use super::{
    execute::{self, invalid_params},
    with_op_scalar,
};
use crate::{
    ExclusiveOperand, ExclusiveTensor, Generator, OpParams, OpScalar, PrimitiveId, PrimitiveOp,
    Result, Tensor, bind, primitives,
};

pub(crate) trait Decode: PrimitiveId + Sized {
    type Output: execute::CheckedOutput + Into<crate::OpResult>;

    // Some backend kernel contracts also accept erased parameters. They have
    // already passed bind, so share the decoder without binding again.
    fn decode<const BIND: bool>(self, xs: &[&Tensor], p: &OpParams) -> Result<Self::Output>;

    fn apply(self, xs: &[&Tensor], p: &OpParams) -> Result<Self::Output> {
        self.decode::<true>(xs, p)
    }
}

pub(crate) struct Call<const BIND: bool>;

impl<const BIND: bool> Call<BIND> {
    #[inline]
    pub(crate) fn run<I, P, O: PrimitiveOp<I, P>>(self, op: O, xs: I, p: P) -> Result<O::Output> {
        if BIND {
            bind(op, xs, p)
        } else {
            op.eager(xs, p)
        }
    }
}

pub(crate) trait Random {
    fn draw(self, xs: &[&Tensor], p: &OpParams, rng: &mut Generator) -> Result<Tensor>;
}

pub(crate) trait Mutate {
    fn apply(
        self,
        dest: &mut ExclusiveTensor,
        other: ExclusiveOperand<'_>,
        p: &OpParams,
    ) -> Result<()>;
}

// Forwarded operations do their actual work without special::output. Keep
// metadata validation for them here. Kernel-backed calls validate in eager.
macro_rules! decode {
    (@check forward) => {
        fn apply(self, xs: &[&Tensor], p: &OpParams) -> Result<Self::Output> {
            self.id().primitive().checked_output(xs, p, |_| self.decode::<true>(xs, p))
        }
    };
    (@check kernel) => {};
    ($mode:ident; $($($id:ident)|+ => $out:ident, |$op:ident, $call:ident, $xs:pat_param, $params:pat_param| $body:expr;)+) => {
        $($(
            impl Decode for primitives::$id {
                type Output = super::special::declare!(@output $out);
                decode!(@check $mode);
                fn decode<const BIND: bool>(self, inputs: &[&Tensor], params: &OpParams) -> Result<Self::Output> {
                    let $op = self;
                    let $call = Call::<BIND>;
                    match (inputs, params) {
                        ($xs, $params) => $body,
                        _ => Err(invalid_params(self.id())),
                    }
                }
            }
        )+)+
    };
}

macro_rules! mutations {
    ($($($id:ident)|+ => |$dst:ident, $other:pat_param, $params:pat_param| ($inputs:expr, $args:expr);)+) => {
        $($(
            impl Mutate for primitives::$id {
                fn apply(self, $dst: &mut ExclusiveTensor, other: ExclusiveOperand<'_>, p: &OpParams) -> Result<()> {
                    match (other, p) {
                        ($other, $params) => bind(self, $inputs, $args),
                        (other, _) => {
                            // Preserve metadata errors before reporting invalid access.
                            $dst.validate_mutation(self.id(), &other, p)?;
                            Err(crate::Error::InvalidArgument {
                                op: self.id().name(),
                                reason: "incompatible operation parameters or operand access",
                            })
                        }
                    }
                }
            }
        )+)+
    };
}

macro_rules! random {
    ($($($id:ident)|+ => |$xs:pat_param, $params:pat_param, $rng:ident| ($inputs:expr, $args:expr);)+) => {
        $($(
            impl Random for primitives::$id {
                fn draw(self, xs: &[&Tensor], p: &OpParams, $rng: &mut Generator) -> Result<Tensor> {
                    match (xs, p) {
                        ($xs, $params) => bind(self, $inputs, $args),
                        _ => Err(invalid_params(self.id())),
                    }
                }
            }
        )+)+
    };
}

random! {
    Rand | Randn => |[], OpParams::Factory {shape,dtype,device}, rng| ((), (shape, *dtype, device, rng));
    RandLike | RandnLike => |[x], OpParams::None, rng| ([*x], rng);
    RandInt => |[], OpParams::RandInt {low, high, shape, dtype, device}, rng| ((), (*low, *high, shape, *dtype, device, rng));
    RandPerm => |[], OpParams::RandPerm {n, device}, rng| ((), (*n, device, rng));
    Multinomial => |[x], OpParams::Multinomial {samples, replacement}, rng| ([*x], (*samples,*replacement,rng));
}

use ExclusiveOperand::{Read, Write};

mutations! {
    Scale => |d, Read([]), OpParams::Alpha(a)| (d, *a);
    Axpy => |d, Read([x]), OpParams::Alpha(a)| ((d,*x), *a);
    Axpby => |d, Read([x]), OpParams::Coefficients {alpha,beta}| ((d,*x), (*alpha,*beta));
    CopyFrom => |d, Read([x]), OpParams::None| ((d,*x), ());
    Swap => |d, Write(y), OpParams::None| ((d,y), ());
    Rotate => |d, Write(y), OpParams::Rotation {c,s}| ((d,y), (*c,*s));
    AddmmInPlace | AddmvInPlace | AddrInPlace | BaddbmmInPlace | AddbmmInPlace =>
        |d, Read([x,y]), OpParams::Coefficients {alpha,beta}| ((d,*x,*y), (*alpha,*beta));
    GramInPlace => |d, Read([x]), OpParams::Transpose(t)| ((d,*x), *t);
    GramUpdateInPlace => |d, Read([x]), OpParams::GramUpdate {transpose,alpha,beta,upper}| ((d,*x), (*transpose,*alpha,*beta,*upper));
    SymmetricRank2kUpdateInPlace => |d, Read([x,y]), OpParams::GramUpdate {transpose,alpha,beta,upper}| ((d,*x,*y), (*transpose,*alpha,*beta,*upper));
    SymmetricRank1UpdateInPlace => |d, Read([x]), OpParams::RankUpdate {alpha,beta,upper}| ((d,*x), (*alpha,*beta,*upper));
    SymmetricRank2UpdateInPlace => |d, Read([x,y]), OpParams::RankUpdate {alpha,beta,upper}| ((d,*x,*y), (*alpha,*beta,*upper));
    BatchAddmvInPlace => |d, Read([x,y]), OpParams::BatchAddmv {alpha,beta,transpose}| ((d,*x,*y), (*alpha,*beta,*transpose));
    BatchTriangularSolveInPlace | BatchTriangularSolveVectorInPlace =>
        |d, Read([x]), OpParams::Triangular {options}| ((d,*x), *options);
}
// Match all endpoints together, without converting through f64.
macro_rules! endpoints {
    ($id:expr,$a:expr,$b:expr,$step:expr,|$x:ident,$y:ident,$z:ident|$body:expr) => {{
        macro_rules! attempt {
            ($ty:ty,$v:ident) => {
                if let (OpScalar::$v($x), OpScalar::$v($y)) = ($a, $b) {
                    let $z = match $step {
                        Some(OpScalar::$v(v)) => Some(v),
                        Some(_) => return Err(invalid_params($id)),
                        None => None::<$ty>,
                    };
                    return $body;
                }
            };
        }
        use half::{bf16, f16};
        crate::tensor::for_each_dtype!(attempt);
        Err(invalid_params($id))
    }};
}

fn one_hot_fill<const BIND: bool>(
    call: Call<BIND>,
    x: &Tensor,
    classes: usize,
    dim: isize,
    on: OpScalar,
    off: OpScalar,
    ignore: Option<i64>,
) -> Result<Tensor> {
    macro_rules! pair {
        ($ty:ty,$v:ident) => {
            if let (OpScalar::$v(a), OpScalar::$v(b)) = (on, off) {
                return call.run(primitives::OneHotFill, [x], (classes, dim, a, b, ignore));
            }
        };
    }
    crate::tensor::for_each_dtype!(pair);
    Err(crate::Error::DTypeMismatch {
        lhs: on.dtype(),
        rhs: off.dtype(),
    })
}

decode! { forward;
    SliceAssign => Tensor, |op, call, &[x, src], OpParams::Slice(indices)|
        call.run(op, [x, src], indices);
    SliceFill => Tensor, |op, call, &[x], OpParams::SliceFill { indices, value }|
        with_op_scalar!(*value, |v|
        call.run(op, [x], (indices, v)));
    GatherNd | LogicalAnd | LogicalOr | LogicalXor | MaskSelect => Tensor, |op, call, xs @ [_, _], p|
        execute::binary(call, op, xs, p);
    ScatterNd => Tensor, |op, call, &[x, indices, src], OpParams::ScatterNd { add }|
        call.run(op, [x, indices, src], *add);
    SelectAssign => Tensor, |op, call, xs @ [_, _, _], p| execute::triple_axis(call, op, xs, p);
    RepeatInterleaveCounts => Tensor, |op, call, xs @ [_, _], p|
        execute::pair_axis(call, op, xs, p);
    Full => Tensor, |op, call, &[], OpParams::Full { value, shape, device }|
        with_op_scalar!(*value, |v|
        call.run(op, (), (v, shape, device)));
    Arange => Tensor, |op, call, &[], OpParams::Arange { start, end, step: None, device }| endpoints!(op.id(), *start, *end, None::<OpScalar>, |a, b, _s|
        call.run(op, (), (a, b, device)));
    Zeros | Ones => Tensor, |op, call, &[], OpParams::Factory { shape, dtype, device }|
        call.run(op, (), (shape, *dtype, device));
    ZerosLike | OnesLike => Tensor, |op, call, &[x], OpParams::None| call.run(op, [x], ());
    ArangeStep => Tensor, |op, call, &[], OpParams::Arange { start, end, step: Some(step), device }| endpoints!(op.id(), *start, *end, Some(*step), |a, b, s|
        call.run(op, (), (a, b, s.ok_or_else(|| invalid_params(op.id()))?, device)));
    Tensordot => Tensor, |op, call, &[x, y], OpParams::Tensordot { left, right }|
        call.run(op, [x, y], (left, right));
    LayerNorm => Tensor, |op, call, xs @ [_, ..], OpParams::FeatureNorm { normalized_shape, eps }|
        call.run(op, (xs[0], xs.get(1).copied(), xs.get(2).copied()), (normalized_shape, *eps));
    RmsNorm => Tensor, |op, call, xs @ [_, ..], OpParams::FeatureNorm { normalized_shape, eps }|
        call.run(op, (xs[0], xs.get(1).copied()), (normalized_shape, *eps));
    Copy | Contiguous | ForceContiguous | LogicalNot | Any | All | IsNan | IsInf | IsFinite | Argwhere | ToMask => Tensor, |op, call, xs @ [_], p|
        execute::unary(call, op, xs, p);
    Cast => Tensor, |op, call, xs @ [_], p| execute::cast(call, op, xs, p);
    CopyManyTo => List, |op, call, xs, OpParams::Device(device)| call.run(op, xs, device);
    ToDevice | CopyTo => Tensor, |op, call, &[x], OpParams::Device(device)|
        call.run(op, [x], device);
    Histogram => Pair, |op, call, xs @ [_, ..], OpParams::Histogram { bins, range }|
        call.run(op, (xs[0], xs.get(1).copied()), (*bins, *range));
    UniqueWithCounts => Pair, |op, call, xs @ [_], p| execute::unary(call, op, xs, p);
    BinCount => Tensor, |op, call, xs @ [_, ..], OpParams::BinCount { minlength, max_bins }|
        call.run(op, (xs[0], xs.get(1).copied()), (*minlength, *max_bins));
    FullLike => Tensor, |op, call, &[x], OpParams::Scalar(v)|
        with_op_scalar!(*v, |v|
        call.run(op, [x], v));
    Eye => Tensor, |op, call, &[], OpParams::Eye { rows, cols, diagonal, dtype, device }|
        call.run(op, (), (*rows, *cols, *diagonal, *dtype, device));
    Linspace => Tensor, |op, call, &[], OpParams::Linspace { start, end, steps, endpoint, device }| endpoints!(op.id(), *start, *end, None::<OpScalar>, |a, b, _s|
        call.run(op, (), (a, b, *steps, *endpoint, device)));
    Logspace => Tensor, |op, call, &[], OpParams::Logspace { start, end, steps, base, endpoint, dtype, device }|
        call.run(op, (), (*start, *end, *steps, *base, *endpoint, *dtype, device));
    SliceScatter => Tensor, |op, call, &[x, src], OpParams::SliceScatter { dim, start }|
        call.run(op, [x, src], (x.normalize_axis(*dim)?, *start));
    Tril | Triu => Tensor, |op, call, &[x], OpParams::Offset(d)| call.run(op, [x], *d);
    TrilMask | TriuMask => Tensor, |op, call, &[], OpParams::TriangleMask { shape, diagonal, device }|
        call.run(op, (), (shape, *diagonal, device));
    Cross => Tensor, |op, call, &[x, y], OpParams::Dim(dim)|
        call.run(op, [x, y], crate::tensor::resolve_axis(*dim, x.rank().max(y.rank()))?);
    VectorNorm => Tensor, |op, call, &[x], OpParams::VectorNorm { dim, p, keepdim }|
        call.run(op, [x], (x.normalize_axis(*dim)?, *p, *keepdim));
    Normalize => Tensor, |op, call, &[x], OpParams::Normalize { dim, p, eps }|
        call.run(op, [x], (x.normalize_axis(*dim)?, *p, *eps));
    CosineSimilarity => Tensor, |op, call, &[x, y], OpParams::CosineSimilarity { dim, eps }|
        call.run(op, [x, y], (crate::tensor::resolve_axis(*dim, x.rank().max(y.rank()))?, *eps));
    Cov => Tensor, |op, call, xs @ [_], p| execute::correction(call, op, xs, p);
    OneHot => Tensor, |op, call, &[x], OpParams::Count(n)| call.run(op, [x], *n);
    OneHotFill => Tensor, |_op, call, &[x], OpParams::OneHotFill { num_classes, dim, on_value, off_value, ignore_index }| one_hot_fill(call,x, *num_classes, *dim, *on_value, *off_value, *ignore_index);
    ContainsNan => Bool, |op, call, xs @ [_], p| execute::unary(call, op, xs, p);
    NanToNum => Tensor, |op, call, &[x], OpParams::NanToNum { nan, posinf, neginf }|
        call.run(op, [x], (*nan, *posinf, *neginf));
    IsClose => Tensor, |op, call, &[x, y], OpParams::Close { rtol, atol, equal_nan }|
        call.run(op, [x, y], (*rtol, *atol, *equal_nan));
    AllClose => Bool, |op, call, &[x, y], OpParams::Close { rtol, atol, equal_nan }|
        call.run(op, [x, y], (*rtol, *atol, *equal_nan));
    OneHotAs => Tensor, |op, call, &[x], OpParams::OneHotAs { num_classes, dim, dtype, ignore_index }|
        call.run(op, [x], (*num_classes, *dim, *dtype, *ignore_index));
    AnyDim | AllDim | Median | NanMin | NanMax | NanSum | NanMean => Tensor, |op, call, xs @ [_], p|
        execute::axis_keep(call, op, xs, p);
    Argsort | Sort => Tensor, |op, call, xs @ [_], p| execute::sort(call, op, xs, p);
    SortWithIndices => Pair, |op, call, xs @ [_], p| execute::sort(call, op, xs, p);
    TopK | ArgTopK => Tensor, |op, call, xs @ [_], p| execute::top_k(call, op, xs, p);
    TopKWithIndices => Pair, |op, call, xs @ [_], p| execute::top_k(call, op, xs, p);
    MinWithIndices | MaxWithIndices | MedianWithIndices => Pair, |op, call, xs @ [_], p|
        execute::axis_keep(call, op, xs, p);
    Quantile => Tensor, |op, call, &[x], OpParams::Quantile { q, dim, keepdim }|
        call.run(op, [x], (*q, x.normalize_axis(*dim)?, *keepdim));
    Percentile => Tensor, |op, call, &[x], OpParams::Percentile { p, dim, keepdim }|
        call.run(op, [x], (*p, x.normalize_axis(*dim)?, *keepdim));
    ArgsortLastDim => Tensor, |op, call, &[x], OpParams::Descending(descending)|
        call.run(op, [x], *descending);
    MaskFill => Tensor, |op, call, &[x, mask], OpParams::Scalar(value)|
        with_op_scalar!(*value, |v|
        call.run(op, [x, mask], v));
    Pad => Tensor, |op, call, &[x], OpParams::Pad { padding, mode }|
        call.run(op, [x], (padding, *mode));
    StackPadded => Tensor, |op, call, xs, OpParams::StackPadded { sample_shape, fill }|
        with_op_scalar!(*fill, |v|
        call.run(op, xs, (sample_shape, v)));
    PadConstant => Tensor, |op, call, &[x], OpParams::PadConstant { padding, value }|
        with_op_scalar!(*value, |v|
        call.run(op, [x], (padding, v)));
    PadWithSame | PadWithZeros => Tensor, |op, call, &[x], OpParams::PadAxis { dim, left, right }|
        call.run(op, [x], (x.normalize_axis(*dim)?, *left, *right));
    Quantize => Tensor, |op, call, &[x, scale, zero], OpParams::Quantize { axis }|
        call.run(op, [x, scale, zero], *axis);
    QuantizeDynamic => Triple, |op, call, xs @ [_], p| execute::optional_axis(call, op, xs, p);
    Dequantize => Tensor, |op, call, &[x, scale, zero], OpParams::Dequantize { axis, dtype }|
        call.run(op, [x, scale, zero], (*axis, *dtype));
    PadSequence => Pair, |op, call, xs, OpParams::PadSequence { fill, side }|
        with_op_scalar!(*fill, |v|
        call.run(op, xs, (v, *side)));
    MaskedSum | MaskedMean => Tensor, |op, call, &[x, mask], OpParams::MaskedReduction { dims, keepdim }|
        call.run(op, [x, mask], (dims.as_deref(), *keepdim));
    LengthsToMask => Tensor, |op, call, &[x], OpParams::LengthsToMask { max_len, side }|
        call.run(op, [x], (*max_len, *side));
}

decode! { kernel;
    IndexSelect | Gather => Tensor, |op, call, &[x, y], OpParams::Dim(d)|
        call.run(op, [x, y], x.normalize_axis(*d)?);
    Scatter | ScatterAdd | IndexAdd => Tensor, |op, call, &[x, y, z], OpParams::Dim(d)|
        call.run(op, [x, y, z], x.normalize_axis(*d)?);
    Embedding | Solve => Tensor, |op, call, &[x, y], OpParams::None| call.run(op, [x, y], ());
    Flip => Tensor, |op, call, &[x], OpParams::Dims(d)|
        call.run(op, [x], &execute::normalized_axes(x,d)?[..]);
    Addmm | Addmv | Addr | Baddbmm | Addbmm => Tensor, |op, call, &[x, y, z], OpParams::Coefficients { alpha, beta }|
        call.run(op, [x, y, z], (*alpha, *beta));
    Gram => Tensor, |op, call, &[x], OpParams::Transpose(transpose)| call.run(op, [x], *transpose);
    SymmetricMatmul | SymmetricMv => Tensor, |op, call, &[x, y], OpParams::Upper { upper }|
        call.run(op, [x, y], *upper);
    TriangularSolve | TriangularMatmul | TriangularMv => Tensor, |op, call, &[x, y], OpParams::Triangle { upper, unit_diagonal }|
        call.run(op, [x, y], (*upper, *unit_diagonal));
    SymmetricRank1Update => Tensor, |op, call, &[x, y], OpParams::RankUpdate { alpha, beta, upper }|
        call.run(op, [x, y], (*alpha, *beta, *upper));
    SymmetricRank2Update => Tensor, |op, call, &[x, y, z], OpParams::RankUpdate { alpha, beta, upper }|
        call.run(op, [x, y, z], (*alpha, *beta, *upper));
    GramUpdate => Tensor, |op, call, &[x, y], OpParams::GramUpdate { transpose, alpha, beta, upper }|
        call.run(op, [x, y], (*transpose, *alpha, *beta, *upper));
    SymmetricRank2kUpdate => Tensor, |op, call, &[x, y, z], OpParams::GramUpdate { transpose, alpha, beta, upper }|
        call.run(op, [x, y, z], (*transpose, *alpha, *beta, *upper));
    SymmetricMatmulWithSide => Tensor, |op, call, &[x, y], OpParams::Symmetric { upper, side }|
        call.run(op, [x, y], (*upper, *side));
    TriangularMatmulWithOptions | TriangularSolveWithOptions | BatchTriangularSolve | BatchTriangularSolveVector => Tensor, |op, call, &[x, y], OpParams::Triangular { options }|
        call.run(op, [x, y], *options);
    MatrixCopy => Tensor, |op, call, &[x], OpParams::MatrixCopy { transpose, alpha }|
        call.run(op, [x], (*transpose, *alpha));
    ArgMaxAbs => Index, |op, call, &[x], OpParams::None| call.run(op, [x], ());
    BatchMv => Tensor, |op, call, &[x, y], OpParams::Transpose(transpose)|
        call.run(op, [x, y], *transpose);
    BatchAddmv => Tensor, |op, call, &[x, y, z], OpParams::BatchAddmv { alpha, beta, transpose }|
        call.run(op, [x, y, z], (*alpha, *beta, *transpose));
    Inv | Det | Cholesky => Tensor, |op, call, &[x], OpParams::None| call.run(op, [x], ());
    Qr | Eigh => Pair, |op, call, &[x], OpParams::None| call.run(op, [x], ());
    Svd => Triple, |op, call, &[x], OpParams::None| call.run(op, [x], ());
    MaxPool2d => Tensor, |op, call, &[x], OpParams::MaxPool { options }|
        call.run(op, [x], *options);
    AdaptiveMaxPool2d | AdaptiveAvgPool2d => Tensor, |op, call, &[x], OpParams::Size2d { size, layout }|
        call.run(op, [x], (*size, *layout));
    Interpolate1d => Tensor, |op, call, &[x], OpParams::Resize1d { size, options }|
        call.run(op, [x], (*size, *options));
    Interpolate2d => Tensor, |op, call, &[x], OpParams::Resize2d { size, options }|
        call.run(op, [x], (*size, *options));
    Fold => Tensor, |op, call, &[x], OpParams::Fold { dim, output_size, step }|
        call.run(op, [x], (crate::tensor::resolve_axis(*dim, x.rank().saturating_sub(1))?, *output_size, *step));
    Fold2d => Tensor, |op, call, &[x], OpParams::Fold2d { output_size, kernel_size, options }|
        call.run(op, [x], (*output_size, *kernel_size, *options));
    AvgPool2d => Tensor, |op, call, &[x], OpParams::AvgPool { options, count_include_pad }|
        call.run(op, [x], (*options, *count_include_pad));
    GridSample2d => Tensor, |op, call, &[x, y], OpParams::Grid { options }|
        call.run(op, [x, y], *options);
    Conv1d | ConvTranspose1d => Tensor, |op, call, xs @ [_, _, ..], OpParams::Conv1d { options }|
        call.run(op, (xs[0], xs[1], xs.get(2).copied()), *options);
    Conv2d | ConvTranspose2d => Tensor, |op, call, xs @ [_, _, ..], OpParams::Conv2d { options }|
        call.run(op, (xs[0], xs[1], xs.get(2).copied()), *options);
    Fft | FftComplex | Ifft | Rfft | Irfft => Tensor, |op, call, &[x], OpParams::Fft { dim, n, norm }|
        call.run(op, [x], (*dim, *n, *norm));
    Stft => Tensor, |op, call, xs @ [_, ..], OpParams::Stft { options }|
        call.run(op, (xs[0], xs.get(1).copied()), *options);
}
