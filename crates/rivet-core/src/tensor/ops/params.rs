use super::{
    ConvOptions, GridSampleOptions, InferOptions, MatrixSide, Pool2dOptions, ResizeOptions,
    SpatialLayout, StftOptions, TriangularOptions,
};
use crate::{DType, Device, FftNorm, Shape, TensorIndex};

/// A scalar in its exact storage dtype. No integer-to-float conversion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OpScalar {
    U8(u8),
    U32(u32),
    I16(i16),
    I32(i32),
    I64(i64),
    BF16(half::bf16),
    F16(half::f16),
    F32(f32),
    F64(f64),
}

macro_rules! with_op_scalar {
    ($scalar:expr, |$v:ident| $body:expr) => {{
        use crate::OpScalar::*;
        match $scalar {
            U8($v) => $body,
            U32($v) => $body,
            I16($v) => $body,
            I32($v) => $body,
            I64($v) => $body,
            BF16($v) => $body,
            F16($v) => $body,
            F32($v) => $body,
            F64($v) => $body,
        }
    }};
}
pub(crate) use with_op_scalar;

impl OpScalar {
    pub fn new<T: crate::TensorElement>(value: T) -> crate::Result<Self> {
        use half::{bf16, f16};
        let value = &value as &dyn std::any::Any;
        macro_rules! convert {
            ($ty:ty,$variant:ident) => {
                if let Some(v) = value.downcast_ref::<$ty>() {
                    return Ok(Self::$variant(*v));
                }
            };
        }
        crate::tensor::for_each_dtype!(convert);
        Err(crate::Error::InvalidArgument {
            op: "scalar",
            reason: "unsupported scalar type",
        })
    }
    pub fn dtype(self) -> DType {
        fn dtype_of<T: crate::TensorElement>(_: T) -> DType {
            T::DTYPE
        }
        with_op_scalar!(self, |v| dtype_of(v))
    }
}

/// Typed parameters for the shared-input execution interface.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub enum OpParams {
    #[default]
    None,
    Scalar(OpScalar),
    Clamp {
        min: OpScalar,
        max: OpScalar,
    },
    Affine {
        mul: f64,
        add: f64,
    },
    Exponent(f64),
    Alpha(f64),
    NegativeSlope(f64),
    Decimals(i32),
    Dim(isize),
    Dims(Vec<isize>),
    Shape(Vec<i128>),
    DType(DType),
    Factory {
        shape: Shape,
        dtype: DType,
        device: Device,
    },
    DimKeep {
        dim: isize,
        keepdim: bool,
    },
    DimsKeep {
        dims: Vec<isize>,
        keepdim: bool,
    },
    Stats {
        dims: Vec<isize>,
        keepdim: bool,
        correction: usize,
    },
    Correction {
        dim: isize,
        correction: usize,
    },
    Sort {
        dim: isize,
        descending: bool,
    },
    TopK {
        k: usize,
        dim: isize,
        largest: bool,
        sorted: bool,
    },
    Split {
        dim: isize,
        size: usize,
    },
    Fft {
        dim: isize,
        n: Option<usize>,
        norm: FftNorm,
    },
    Slice(Vec<TensorIndex>),
    Equation(String),
    Transpose(bool),
    Coefficients {
        alpha: f64,
        beta: f64,
    },
    BatchAddmv {
        alpha: f64,
        beta: f64,
        transpose: bool,
    },
    Upper {
        upper: bool,
    },
    Triangle {
        upper: bool,
        unit_diagonal: bool,
    },
    RankUpdate {
        alpha: f64,
        beta: f64,
        upper: bool,
    },
    GramUpdate {
        transpose: bool,
        alpha: f64,
        beta: f64,
        upper: bool,
    },
    Symmetric {
        upper: bool,
        side: MatrixSide,
    },
    Triangular {
        options: TriangularOptions,
    },
    MatrixCopy {
        transpose: bool,
        alpha: f64,
    },
    Stft {
        options: StftOptions,
    },
    MaxPool {
        options: Pool2dOptions,
    },
    AvgPool {
        options: Pool2dOptions,
        count_include_pad: bool,
    },
    Size1d {
        size: usize,
        layout: SpatialLayout,
    },
    Size2d {
        size: [usize; 2],
        layout: SpatialLayout,
    },
    Bilinear {
        size: [usize; 2],
        align_corners: bool,
        layout: SpatialLayout,
    },
    Resize1d {
        size: usize,
        options: ResizeOptions,
    },
    Resize2d {
        size: [usize; 2],
        options: ResizeOptions,
    },
    Grid {
        options: GridSampleOptions,
    },
    Conv1d {
        options: ConvOptions<1>,
    },
    Conv2d {
        options: ConvOptions<2>,
    },
    Fold {
        dim: isize,
        output_size: usize,
        step: usize,
    },
    Fold2d {
        output_size: [usize; 2],
        kernel_size: [usize; 2],
        options: ConvOptions<2>,
    },
}

impl OpParams {
    pub(super) fn options(&self) -> InferOptions {
        use OpParams::*;
        let mut p = InferOptions::default();
        match self {
            None
            | Scalar(_)
            | Clamp { .. }
            | Affine { .. }
            | Exponent(_)
            | Alpha(_)
            | NegativeSlope(_)
            | Decimals(_) => (),
            Dim(i) => p.dim = Some(*i),
            Dims(a) => p.dims = Some(a.clone()),
            Shape(s) => p.shape = Some(s.clone()),
            DType(t) => p.dtype = Some(*t),
            Factory { shape, dtype, .. } => {
                p.shape = Some(shape.dims().iter().map(|&n| n as i128).collect());
                p.dtype = Some(*dtype);
            }
            DimKeep { dim, keepdim } => {
                p.dim = Some(*dim);
                p.keepdim = *keepdim;
            }
            DimsKeep { dims, keepdim } | Stats { dims, keepdim, .. } => {
                p.dims = Some(dims.clone());
                p.keepdim = *keepdim;
                if let Stats { correction, .. } = self {
                    p.correction = Some(*correction);
                }
            }
            Correction { dim, correction } => {
                p.dim = Some(*dim);
                p.correction = Some(*correction);
            }
            Sort { dim, .. } => p.dim = Some(*dim),
            TopK { k, dim, .. } => {
                p.dim = Some(*dim);
                p.k = Some(*k);
            }
            Split { dim, size } => {
                p.dim = Some(*dim);
                p.size = vec![*size];
            }
            Fft { dim, n, .. } => {
                p.dim = Some(*dim);
                p.n = *n;
            }
            Slice(indices) => p.indices = indices.clone(),
            Equation(eq) => p.equation = eq.clone(),
            Coefficients { .. } | Upper { .. } | Triangle { .. } | RankUpdate { .. } => (),
            Transpose(flag)
            | BatchAddmv {
                transpose: flag, ..
            }
            | GramUpdate {
                transpose: flag, ..
            }
            | MatrixCopy {
                transpose: flag, ..
            } => p.transpose = *flag,
            Symmetric { side, .. } => p.right_side = *side == MatrixSide::Right,
            Triangular { options } => {
                p.right_side = options.side == MatrixSide::Right;
                p.transpose = options.transpose;
            }
            Stft { options } => {
                p.n = Some(options.n_fft);
                p.step = Some(options.hop_length);
                p.center = Some(options.center);
                p.onesided = Some(options.onesided);
            }
            MaxPool { options } | AvgPool { options, .. } => {
                p.kernel = options.kernel_size.to_vec();
                p.stride = options.stride.to_vec();
                p.padding = options.padding.map(|n| (n, n)).to_vec();
                p.channels_last = options.layout == SpatialLayout::ChannelsLast;
            }
            Size1d { size, layout }
            | Resize1d {
                size,
                options: ResizeOptions { layout, .. },
            } => {
                p.size = vec![*size];
                p.channels_last = *layout == SpatialLayout::ChannelsLast;
            }
            Size2d { size, layout }
            | Bilinear { size, layout, .. }
            | Resize2d {
                size,
                options: ResizeOptions { layout, .. },
            } => {
                p.size = size.to_vec();
                p.channels_last = *layout == SpatialLayout::ChannelsLast;
            }
            Grid { options } => p.channels_last = options.layout == SpatialLayout::ChannelsLast,
            Conv1d { options } => conv_options(&mut p, options),
            Conv2d { options } => conv_options(&mut p, options),
            Fold {
                dim,
                output_size,
                step,
            } => {
                p.dim = Some(*dim);
                p.size = vec![*output_size];
                p.step = Some(*step);
            }
            Fold2d {
                output_size,
                kernel_size,
                options,
            } => {
                p.size = output_size.to_vec();
                p.kernel = kernel_size.to_vec();
                conv_options(&mut p, options);
            }
        }
        p
    }
}

fn conv_options<const N: usize>(p: &mut InferOptions, o: &ConvOptions<N>) {
    p.stride = o.stride.to_vec();
    p.padding = o.padding.map(|n| (n, n)).to_vec();
    p.dilation = o.dilation.to_vec();
    p.output_padding = o.output_padding.to_vec();
    p.groups = Some(o.groups);
    p.channels_last = o.layout == SpatialLayout::ChannelsLast;
}
