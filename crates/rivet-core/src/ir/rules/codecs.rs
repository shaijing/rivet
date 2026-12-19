//! Typed bind parameters ↔ owned instruction parameters. Each declaration
//! gives the bind argument order, including signed vs normalized axes.

use crate::ir::rules::*;
use crate::{
    ConvOptions, DType, Device, FftNorm, GridSampleOptions, MatrixSide, PadMode, PaddingSide,
    Pool2dOptions, ResizeOptions, SpatialLayout, StftOptions, TensorIndex,
};

macro_rules! mapping {
    ($name:ident, $ty:ty, |$p:ident| $encode:expr, $pat:pat => $decode:expr) => {
        codec!($name, $ty, |$p| $encode);
        impl $name {
            pub(crate) fn decode(params: &OpParams) -> Result<$ty> {
                let $pat = params else {
                    return Err(invalid(concat!(
                        "expected ",
                        stringify!($name),
                        " parameters"
                    )));
                };
                Ok($decode)
            }
        }
    };
}

macro_rules! fields {
    ($($name:ident { $($field:ident: $ty:ty $([$mode:ident])?),+ });+ $(;)?) => {$(
        mapping!($name, fields!(@tuple $($ty),+), |p| {
            let fields!(@tuple $($field),+) = p;
            OpParams::$name { $($field: fields!(@store $field $($mode)?)),+ }
        }, OpParams::$name { $($field),+ } => fields!(@tuple $((fields!(@load $field $($mode)?))),+));
    )+};
    (@tuple $single:tt) => { $single };
    (@tuple $($x:tt),+) => { ($($x),+) };
    (@store $x:ident axis) => {axis($x)?};
    (@load $x:ident axis) => {usize::try_from(*$x).map_err(|_| invalid("negative normalized axis"))?};
    (@store $x:ident slice) => {$x.to_vec()};
    (@load $x:ident slice) => {$x.as_slice()};
    (@store $x:ident) => {$x};
    (@load $x:ident) => {*$x};
}

fields! {
    RngFloat { shape: &[usize] [slice], dtype: DType };
    RngInteger { low: i128, high: i128, shape: &[usize] [slice], dtype: DType };
    Multinomial { samples: usize, replacement: bool };
    OneHotAs { num_classes: usize, dim: isize, dtype: DType, ignore_index: Option<i64> };
    Pad { padding: &[(usize,usize)] [slice], mode: PadMode };
    SliceScatter { dim: usize [axis], start: usize };
    NanToNum { nan: f64, posinf: Option<f64>, neginf: Option<f64> };
    Close { rtol: f64, atol: f64, equal_nan: bool };
    Sort { dim: usize [axis], descending: bool };
    TopK { k: usize, dim: usize [axis], largest: bool, sorted: bool };
    DimKeep { dim: usize [axis], keepdim: bool };
    Quantile { q: f64, dim: usize [axis], keepdim: bool };
    Percentile { p: f64, dim: usize [axis], keepdim: bool };
    Split { size: usize, dim: usize [axis] };
    SplitSizes { sizes: &[usize] [slice], dim: usize [axis] };
    MoveDim { source: isize, destination: isize };
    MoveDims { source: &[isize] [slice], destination: &[isize] [slice] };
    ScatterNd { add: bool };
    Roll { shift: i32, dim: usize [axis] };
    RollDims { shifts: &[i32] [slice], dims: &[isize] [slice] };
    BinCount { minlength: usize, max_bins: usize };
    Histogram { bins: usize, range: Option<(f64,f64)> };
    LengthsToMask { max_len: Option<usize>, side: PaddingSide };
    Diagonal { offset: isize, dim1: usize [axis], dim2: usize [axis] };
    MaxPool { options: Pool2dOptions };
    AvgPool { options: Pool2dOptions, count_include_pad: bool };
    Size2d { size: [usize;2], layout: SpatialLayout };
    Size1d { size: usize, layout: SpatialLayout };
    Resize1d { size: usize, options: ResizeOptions };
    Resize2d { size: [usize;2], options: ResizeOptions };
    Fold { dim: usize [axis], output_size: usize, step: usize };
    Fold2d { output_size: [usize;2], kernel_size: [usize;2], options: ConvOptions<2> };
    VectorNorm { dim: usize [axis], p: f64, keepdim: bool };
    Normalize { dim: usize [axis], p: f64, eps: f64 };
    CosineSimilarity { dim: usize [axis], eps: f64 };
    Correction { dim: usize [axis], correction: usize };
    Tensordot { left: &[isize] [slice], right: &[isize] [slice] };
    Bilinear { size: [usize;2], align_corners: bool, layout: SpatialLayout };
    Grid { options: GridSampleOptions };
    Conv1d { options: ConvOptions<1> };
    Conv2d { options: ConvOptions<2> };
    Quantize { axis: Option<isize> };
    Dequantize { axis: Option<isize>, dtype: DType };
    Fft { dim: isize, n: Option<usize>, norm: FftNorm };
    Stft { options: StftOptions };
    Unfold { dim: usize [axis], size: usize, step: usize };
    GetOnDim { dim: usize [axis], index: usize };
    Coefficients { alpha: f64, beta: f64 };
    Upper { upper: bool };
    RankUpdate { alpha: f64, beta: f64, upper: bool };
    GramUpdate { transpose: bool, alpha: f64, beta: f64, upper: bool };
    Symmetric { upper: bool, side: MatrixSide };
    MatrixCopy { transpose: bool, alpha: f64 };
    BatchAddmv { alpha: f64, beta: f64, transpose: bool };
}

macro_rules! single {
    ($($name:ident: $ty:ty),+) => {$(
        mapping!($name,$ty,|p| OpParams::$name(p),OpParams::$name(v) => *v);
    )+}
}
single!(Count:usize, Index:usize, Decimals:i32, Power:u32, Transpose:bool, Descending:bool, GridIndexing:crate::GridIndexing);

mapping!(Placement,&Device,|p|OpParams::Device(p.clone()),OpParams::Device(d)=>d);
mapping!(Equation,&str,|p|OpParams::Equation(p.into()),OpParams::Equation(s)=>s);
mapping!(SignedDims,&[isize],|p|OpParams::Dims(p.to_vec()),OpParams::Dims(d)=>d);
mapping!(Slice,&[TensorIndex],|p|OpParams::Slice(p.to_vec()),OpParams::Slice(d)=>d);
mapping!(RepeatDim,(usize,usize),|p|OpParams::Split{dim:axis(p.0)?,size:p.1},OpParams::Split{dim,size} => (*dim as usize,*size));
mapping!(MaskedReduction,(Option<&[isize]>,bool),|p|OpParams::MaskedReduction{dims:p.0.map(<[_]>::to_vec),keepdim:p.1},OpParams::MaskedReduction{dims,keepdim} => (dims.as_deref(),*keepdim));
mapping!(FeatureNorm,(&[usize],f64),|p|OpParams::FeatureNorm{normalized_shape:p.0.to_vec(),eps:p.1,bias_only:false},OpParams::FeatureNorm{normalized_shape,eps,..} => (normalized_shape,*eps));
pub(crate) type LayerNorm = FeatureNorm;
pub(crate) type Advanced = Plain;

pub(crate) struct Repeats;
impl<S: Into<Shape>> Encode<S> for Repeats {
    fn encode(p: S) -> Result<OpParams> {
        Ok(OpParams::Repeats(p.into().dims().to_vec()))
    }
}
impl Repeats {
    pub(crate) fn decode(p: &OpParams) -> Result<&[usize]> {
        let OpParams::Repeats(r) = p else {
            return Err(invalid("expected repeats"));
        };
        Ok(r)
    }
}

macro_rules! generic {
    ($name:ident,$ty:ty,|$p:ident|$body:expr) => {
        pub(crate) struct $name;
        impl<T: TensorElement> Encode<$ty> for $name {
            fn encode($p: $ty) -> Result<OpParams> {
                Ok($body)
            }
        }
    };
}
generic!(Clamp, (T, T), |p| OpParams::Clamp {
    min: OpScalar::new(p.0)?,
    max: OpScalar::new(p.1)?
});
generic!(OneHotFill, (usize, isize, T, T, Option<i64>), |p| {
    OpParams::OneHotFill {
        num_classes: p.0,
        dim: p.1,
        on_value: OpScalar::new(p.2)?,
        off_value: OpScalar::new(p.3)?,
        ignore_index: p.4,
    }
});
generic!(PadConstant, (&[(usize, usize)], T), |p| {
    OpParams::PadConstant {
        padding: p.0.to_vec(),
        value: OpScalar::new(p.1)?,
    }
});
generic!(SliceFill, (&[TensorIndex], T), |p| OpParams::SliceFill {
    indices: p.0.to_vec(),
    value: OpScalar::new(p.1)?
});
generic!(PadSequence, (T, PaddingSide), |p| OpParams::PadSequence {
    fill: OpScalar::new(p.0)?,
    side: p.1
});
generic!(StackPadded, (&[usize], T), |p| OpParams::StackPadded {
    sample_shape: p.0.to_vec(),
    fill: OpScalar::new(p.1)?
});

macro_rules! pair {
    ($a:expr,$b:expr,|$x:ident,$y:ident|$body:expr) => {{
        'pair: {
            macro_rules! attempt {
                ($ty:ident,$v:ident) => {
                    if let (crate::OpScalar::$v($x), crate::OpScalar::$v($y)) = ($a, $b) {
                        break 'pair $body;
                    }
                };
            }
            crate::tensor::for_each_dtype!(attempt);
            Err(crate::ir::invalid("scalar dtype mismatch"))
        }
    }};
}
pub(crate) use pair;
