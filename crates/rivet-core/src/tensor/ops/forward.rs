//! Statically selected backend kernels that forward to a typed eager implementation.
use super::{output::invalid_params, with_op_scalar};
use crate::{OpParams, OpScalar, PrimitiveId, PrimitiveOp, Result, Tensor, primitives};

pub(crate) trait Forward: PrimitiveId {
    type Output;
    fn forward(self, inputs: &[&Tensor], params: &OpParams) -> Result<Self::Output>;
}

macro_rules! forward {
    ($($($id:ident)|+ => $out:ident, |$op:ident, $xs:pat_param, $params:pat_param| $body:expr;)+) => {
        $($(
            impl Forward for primitives::$id {
                type Output = super::special::declare!(@output $out);
                fn forward(self, inputs: &[&Tensor], params: &OpParams) -> Result<Self::Output> {
                    let $op = self;
                    match (inputs, params) {
                        ($xs, $params) => $body,
                        _ => Err(invalid_params(self.id())),
                    }
                }
            }
        )+)+
    };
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

fn one_hot_fill(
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
                return primitives::OneHotFill.eager([x], (classes, dim, a, b, ignore));
            }
        };
    }
    crate::tensor::for_each_dtype!(pair);
    Err(crate::Error::DTypeMismatch {
        lhs: on.dtype(),
        rhs: off.dtype(),
    })
}

forward! {
    SliceAssign => Tensor, |op, &[x, src], OpParams::Slice(indices)|
        op.eager([x, src], indices);
    SliceFill => Tensor, |op, &[x], OpParams::SliceFill { indices, value }|
        with_op_scalar!(*value, |v|
        op.eager([x], (indices, v)));
    GatherNd | LogicalAnd | LogicalOr | LogicalXor | MaskSelect => Tensor, |op, x @ [_, _], OpParams::None|
        op.eager([x[0], x[1]], ());
    ScatterNd => Tensor, |op, &[x, indices, src], OpParams::ScatterNd { add }|
        op.eager([x, indices, src], *add);
    SelectAssign => Tensor, |op, x @ [_, _, _], OpParams::Dim(d)|
        op.eager([x[0], x[1], x[2]], x[0].normalize_axis(*d)?);
    RepeatInterleaveCounts => Tensor, |op, x @ [_, _], OpParams::Dim(d)|
        op.eager([x[0], x[1]], x[0].normalize_axis(*d)?);
    Full => Tensor, |op, &[], OpParams::Full { value, shape, device }|
        with_op_scalar!(*value, |v|
        op.eager((), (v, shape, device)));
    Arange => Tensor, |op, &[], OpParams::Arange { start, end, step: None, device }| endpoints!(op.id(), *start, *end, None::<OpScalar>, |a, b, _s|
        op.eager((), (a, b, device)));
    Zeros | Ones => Tensor, |op, &[], OpParams::Factory { shape, dtype, device }|
        op.eager((), (shape, *dtype, device));
    ZerosLike | OnesLike => Tensor, |op, &[x], OpParams::None| op.eager([x], ());
    ArangeStep => Tensor, |op, &[], OpParams::Arange { start, end, step: Some(step), device }| endpoints!(op.id(), *start, *end, Some(*step), |a, b, s|
        op.eager((), (a, b, s.ok_or_else(|| invalid_params(op.id()))?, device)));
    Tensordot => Tensor, |op, &[x, y], OpParams::Tensordot { left, right }|
        op.eager([x, y], (left, right));
    LayerNorm => Tensor, |op, xs @ [_, ..], OpParams::FeatureNorm { normalized_shape, eps, bias_only }|
        if *bias_only { op.eager((xs[0], None, xs.get(1).copied()), (normalized_shape, *eps)) } else { op.eager((xs[0], xs.get(1).copied(), xs.get(2).copied()), (normalized_shape, *eps)) };
    RmsNorm => Tensor, |op, xs @ [_, ..], OpParams::FeatureNorm { normalized_shape, eps, .. }|
        op.eager((xs[0], xs.get(1).copied()), (normalized_shape, *eps));
    Copy | Contiguous | ForceContiguous | LogicalNot | Any | All | IsNan | IsInf | IsFinite | Argwhere | ToMask => Tensor, |op, x @ [_], OpParams::None|
        op.eager([x[0]], ());
    Cast => Tensor, |op, x @ [_], OpParams::DType(t)|
        op.eager([x[0]], *t);
    CopyManyTo => List, |op, xs, OpParams::Device(device)| op.eager(xs, device);
    ToDevice | CopyTo => Tensor, |op, &[x], OpParams::Device(device)|
        op.eager([x], device);
    Histogram => Pair, |op, xs @ [_, ..], OpParams::Histogram { bins, range }|
        op.eager((xs[0], xs.get(1).copied()), (*bins, *range));
    UniqueWithCounts => Pair, |op, x @ [_], OpParams::None|
        op.eager([x[0]], ());
    BinCount => Tensor, |op, xs @ [_, ..], OpParams::BinCount { minlength, max_bins }|
        op.eager((xs[0], xs.get(1).copied()), (*minlength, *max_bins));
    FullLike => Tensor, |op, &[x], OpParams::Scalar(v)|
        with_op_scalar!(*v, |v|
        op.eager([x], v));
    Eye => Tensor, |op, &[], OpParams::Eye { rows, cols, diagonal, dtype, device }|
        op.eager((), (*rows, *cols, *diagonal, *dtype, device));
    Linspace => Tensor, |op, &[], OpParams::Linspace { start, end, steps, endpoint, device }| endpoints!(op.id(), *start, *end, None::<OpScalar>, |a, b, _s|
        op.eager((), (a, b, *steps, *endpoint, device)));
    Logspace => Tensor, |op, &[], OpParams::Logspace { start, end, steps, base, endpoint, dtype, device }|
        op.eager((), (*start, *end, *steps, *base, *endpoint, *dtype, device));
    SliceScatter => Tensor, |op, &[x, src], OpParams::SliceScatter { dim, start }|
        op.eager([x, src], (x.normalize_axis(*dim)?, *start));
    Tril | Triu => Tensor, |op, &[x], OpParams::Offset(d)| op.eager([x], *d);
    TrilMask | TriuMask => Tensor, |op, &[], OpParams::TriangleMask { shape, diagonal, device }|
        op.eager((), (shape, *diagonal, device));
    Cross => Tensor, |op, &[x, y], OpParams::Dim(dim)|
        op.eager([x, y], crate::tensor::resolve_axis(*dim, x.rank().max(y.rank()))?);
    VectorNorm => Tensor, |op, &[x], OpParams::VectorNorm { dim, p, keepdim }|
        op.eager([x], (x.normalize_axis(*dim)?, *p, *keepdim));
    Normalize => Tensor, |op, &[x], OpParams::Normalize { dim, p, eps }|
        op.eager([x], (x.normalize_axis(*dim)?, *p, *eps));
    CosineSimilarity => Tensor, |op, &[x, y], OpParams::CosineSimilarity { dim, eps }|
        op.eager([x, y], (crate::tensor::resolve_axis(*dim, x.rank().max(y.rank()))?, *eps));
    Cov => Tensor, |op, x @ [_], OpParams::Correction{dim, correction}|
        op.eager([x[0]], (x[0].normalize_axis(*dim)?, *correction));
    OneHot => Tensor, |op, &[x], OpParams::Count(n)| op.eager([x], *n);
    OneHotFill => Tensor, |_op, &[x], OpParams::OneHotFill { num_classes, dim, on_value, off_value, ignore_index }| one_hot_fill(x, *num_classes, *dim, *on_value, *off_value, *ignore_index);
    ContainsNan => Bool, |op, x @ [_], OpParams::None|
        op.eager([x[0]], ());
    NanToNum => Tensor, |op, &[x], OpParams::NanToNum { nan, posinf, neginf }|
        op.eager([x], (*nan, *posinf, *neginf));
    IsClose => Tensor, |op, &[x, y], OpParams::Close { rtol, atol, equal_nan }|
        op.eager([x, y], (*rtol, *atol, *equal_nan));
    AllClose => Bool, |op, &[x, y], OpParams::Close { rtol, atol, equal_nan }|
        op.eager([x, y], (*rtol, *atol, *equal_nan));
    OneHotAs => Tensor, |op, &[x], OpParams::OneHotAs { num_classes, dim, dtype, ignore_index }|
        op.eager([x], (*num_classes, *dim, *dtype, *ignore_index));
    AnyDim | AllDim | Median | NanMin | NanMax | NanSum | NanMean => Tensor, |op, x @ [_], OpParams::DimKeep{dim, keepdim}|
        op.eager([x[0]], (x[0].normalize_axis(*dim)?, *keepdim));
    Argsort | Sort => Tensor, |op, x @ [_], OpParams::Sort{dim, descending}|
        op.eager([x[0]], (x[0].normalize_axis(*dim)?, *descending));
    SortWithIndices => Pair, |op, x @ [_], OpParams::Sort{dim, descending}|
        op.eager([x[0]], (x[0].normalize_axis(*dim)?, *descending));
    TopK | ArgTopK => Tensor, |op, x @ [_], OpParams::TopK{k, dim, largest, sorted}|
        op.eager([x[0]], (*k, x[0].normalize_axis(*dim)?, *largest, *sorted));
    TopKWithIndices => Pair, |op, x @ [_], OpParams::TopK{k, dim, largest, sorted}|
        op.eager([x[0]], (*k, x[0].normalize_axis(*dim)?, *largest, *sorted));
    MinWithIndices | MaxWithIndices | MedianWithIndices => Pair, |op, x @ [_], OpParams::DimKeep{dim, keepdim}|
        op.eager([x[0]], (x[0].normalize_axis(*dim)?, *keepdim));
    Quantile => Tensor, |op, &[x], OpParams::Quantile { q, dim, keepdim }|
        op.eager([x], (*q, x.normalize_axis(*dim)?, *keepdim));
    Percentile => Tensor, |op, &[x], OpParams::Percentile { p, dim, keepdim }|
        op.eager([x], (*p, x.normalize_axis(*dim)?, *keepdim));
    ArgsortLastDim => Tensor, |op, &[x], OpParams::Descending(descending)|
        op.eager([x], *descending);
    MaskFill => Tensor, |op, &[x, mask], OpParams::Scalar(value)|
        with_op_scalar!(*value, |v|
        op.eager([x, mask], v));
    Pad => Tensor, |op, &[x], OpParams::Pad { padding, mode }|
        op.eager([x], (padding, *mode));
    StackPadded => Tensor, |op, xs, OpParams::StackPadded { sample_shape, fill }|
        with_op_scalar!(*fill, |v|
        op.eager(xs, (sample_shape, v)));
    PadConstant => Tensor, |op, &[x], OpParams::PadConstant { padding, value }|
        with_op_scalar!(*value, |v|
        op.eager([x], (padding, v)));
    PadWithSame | PadWithZeros => Tensor, |op, &[x], OpParams::PadAxis { dim, left, right }|
        op.eager([x], (x.normalize_axis(*dim)?, *left, *right));
    Quantize => Tensor, |op, &[x, scale, zero], OpParams::Quantize { axis }|
        op.eager([x, scale, zero], *axis);
    QuantizeDynamic => Triple, |op, &[x], p| op.eager([x], match p { OpParams::Dim(d) => Some(*d), OpParams::None => None, _ => return Err(invalid_params(op.id())) });
    Dequantize => Tensor, |op, &[x, scale, zero], OpParams::Dequantize { axis, dtype }|
        op.eager([x, scale, zero], (*axis, *dtype));
    PadSequence => Pair, |op, xs, OpParams::PadSequence { fill, side }|
        with_op_scalar!(*fill, |v|
        op.eager(xs, (v, *side)));
    MaskedSum | MaskedMean => Tensor, |op, &[x, mask], OpParams::MaskedReduction { dims, keepdim }|
        op.eager([x, mask], (dims.as_deref(), *keepdim));
    LengthsToMask => Tensor, |op, &[x], OpParams::LengthsToMask { max_len, side }|
        op.eager([x], (*max_len, *side));
}
