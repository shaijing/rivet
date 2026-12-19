use crate::tensor::ops::{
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
    /// Preserve the storage bits, including NaN payloads and signed zero.
    pub fn to_tensor(self, device: &Device) -> crate::Result<crate::Tensor> {
        with_op_scalar!(self, |v| crate::Tensor::from_slice(&[v], (), device))
    }

    pub(crate) fn coefficient(v: f64, dtype: DType) -> Self {
        use half::{bf16, f16};
        match dtype {
            DType::U8 => Self::U8(v as u8),
            DType::U32 => Self::U32(v as u32),
            DType::I16 => Self::I16(v as i16),
            DType::I32 => Self::I32(v as i32),
            DType::I64 => Self::I64(v as i64),
            DType::F16 => Self::F16(f16::from_f64(v)),
            DType::BF16 => Self::BF16(bf16::from_f64(v)),
            DType::F32 => Self::F32(v as f32),
            DType::F64 => Self::F64(v),
        }
    }

    pub(crate) fn integer(self) -> Option<i64> {
        Some(match self {
            Self::U8(x) => x.into(),
            Self::U32(x) => x.into(),
            Self::I16(x) => x.into(),
            Self::I32(x) => x.into(),
            Self::I64(x) => x,
            _ => return None,
        })
    }

    pub fn dtype(self) -> DType {
        fn dtype_of<T: crate::TensorElement>(_: T) -> DType {
            T::DTYPE
        }
        with_op_scalar!(self, |v| dtype_of(v))
    }
}

/// Parameters shared by metadata inference and specialized kernel contracts.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub enum OpParams {
    #[default]
    None,
    Scalar(OpScalar),
    OneHotAs {
        num_classes: usize,
        dim: isize,
        dtype: DType,
        ignore_index: Option<i64>,
    },
    OneHotFill {
        num_classes: usize,
        dim: isize,
        on_value: OpScalar,
        off_value: OpScalar,
        ignore_index: Option<i64>,
    },
    NanToNum {
        nan: f64,
        posinf: Option<f64>,
        neginf: Option<f64>,
    },
    Close {
        rtol: f64,
        atol: f64,
        equal_nan: bool,
    },
    Pad {
        padding: Vec<(usize, usize)>,
        mode: crate::PadMode,
    },
    PadConstant {
        padding: Vec<(usize, usize)>,
        value: OpScalar,
    },
    PadAxis {
        dim: isize,
        left: usize,
        right: usize,
    },
    StackPadded {
        sample_shape: Vec<usize>,
        fill: OpScalar,
    },
    SliceScatter {
        dim: isize,
        start: usize,
    },
    SliceFill {
        indices: Vec<TensorIndex>,
        value: OpScalar,
    },
    ScatterNd {
        add: bool,
    },
    Quantile {
        q: f64,
        dim: isize,
        keepdim: bool,
    },
    Percentile {
        p: f64,
        dim: isize,
        keepdim: bool,
    },
    Descending(bool),
    PadSequence {
        fill: OpScalar,
        side: crate::PaddingSide,
    },
    LengthsToMask {
        max_len: Option<usize>,
        side: crate::PaddingSide,
    },
    MaskedReduction {
        dims: Option<Vec<isize>>,
        keepdim: bool,
    },
    Histogram {
        bins: usize,
        range: Option<(f64, f64)>,
    },
    BinCount {
        minlength: usize,
        max_bins: usize,
    },
    RngFloat {
        shape: Vec<usize>,
        dtype: DType,
    },
    RngInteger {
        low: i128,
        high: i128,
        shape: Vec<usize>,
        dtype: DType,
    },
    Multinomial {
        samples: usize,
        replacement: bool,
    },
    VectorNorm {
        dim: isize,
        p: f64,
        keepdim: bool,
    },
    Normalize {
        dim: isize,
        p: f64,
        eps: f64,
    },
    CosineSimilarity {
        dim: isize,
        eps: f64,
    },
    Tensordot {
        left: Vec<isize>,
        right: Vec<isize>,
    },
    FeatureNorm {
        bias_only: bool,
        normalized_shape: Vec<usize>,
        eps: f64,
    },
    Quantize {
        axis: Option<isize>,
    },
    Dequantize {
        axis: Option<isize>,
        dtype: DType,
    },
    Device(Device),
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
    SplitSizes {
        sizes: Vec<usize>,
        dim: isize,
    },
    MoveDim {
        source: isize,
        destination: isize,
    },
    MoveDims {
        source: Vec<isize>,
        destination: Vec<isize>,
    },
    Roll {
        shift: i32,
        dim: isize,
    },
    RollDims {
        shifts: Vec<i32>,
        dims: Vec<isize>,
    },
    Advanced {
        indices: Vec<TensorIndex>,
        array_positions: Vec<usize>,
    },
    Repeats(Vec<usize>),
    Narrow {
        dim: isize,
        start: usize,
        len: usize,
    },
    Index(usize),
    GetOnDim {
        dim: isize,
        index: usize,
    },
    Unfold {
        dim: isize,
        size: usize,
        step: usize,
    },
    Count(usize),
    Power(u32),
    Offset(isize),
    Diagonal {
        offset: isize,
        dim1: isize,
        dim2: isize,
    },
    GridIndexing(super::GridIndexing),
    Full {
        value: OpScalar,
        shape: Shape,
        device: Device,
    },
    Arange {
        start: OpScalar,
        end: OpScalar,
        step: Option<OpScalar>,
        device: Device,
    },
    Eye {
        rows: usize,
        cols: usize,
        diagonal: isize,
        dtype: DType,
        device: Device,
    },
    Linspace {
        start: OpScalar,
        end: OpScalar,
        steps: usize,
        endpoint: bool,
        device: Device,
    },
    Logspace {
        start: f64,
        end: f64,
        steps: usize,
        base: f64,
        endpoint: bool,
        dtype: DType,
        device: Device,
    },
    TriangleMask {
        shape: Shape,
        diagonal: isize,
        device: Device,
    },
    RandPerm {
        n: usize,
        device: Device,
    },
    RandInt {
        low: i128,
        high: i128,
        shape: Shape,
        dtype: DType,
        device: Device,
    },
    Rotation {
        c: f64,
        s: f64,
    },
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
    /// Project execution arguments onto the metadata used by Primitive::infer.
    pub fn infer_options(&self) -> InferOptions {
        use crate::OpParams::*;
        let mut p = InferOptions::default();
        if let Device(device)
        | Factory { device, .. }
        | Full { device, .. }
        | Arange { device, .. }
        | Eye { device, .. }
        | Linspace { device, .. }
        | Logspace { device, .. }
        | TriangleMask { device, .. }
        | RandPerm { device, .. }
        | RandInt { device, .. } = self
        {
            p.device = Some(device.clone());
        }
        match self {
            None
            | Scalar(_)
            | Clamp { .. }
            | Affine { .. }
            | Exponent(_)
            | Alpha(_)
            | NegativeSlope(_)
            | Decimals(_)
            | NanToNum { .. }
            | Close { .. }
            | ScatterNd { .. }
            | Descending(_)
            | PadSequence { .. }
            | Device(_) => (),
            BinCount {
                minlength,
                max_bins,
            } => p.bin_bounds = Some((*minlength, *max_bins)),
            OneHotAs {
                num_classes,
                dim,
                dtype,
                ..
            } => {
                p.n = Some(*num_classes);
                p.dim = Some(*dim);
                p.dtype = Some(*dtype);
            }
            OneHotFill {
                num_classes,
                dim,
                on_value,
                ..
            } => {
                p.n = Some(*num_classes);
                p.dim = Some(*dim);
                p.dtype = Some(on_value.dtype());
            }
            Pad { padding, .. } | PadConstant { padding, .. } => p.padding = padding.clone(),
            PadAxis { dim, left, right } => {
                p.dim = Some(*dim);
                p.padding.push((*left, *right));
            }
            StackPadded {
                sample_shape: sizes,
                ..
            }
            | FeatureNorm {
                normalized_shape: sizes,
                ..
            } => {
                p.shape = Some(sizes.iter().map(|&n| n as i128).collect());
            }
            SliceScatter { dim, start } => {
                p.dim = Some(*dim);
                p.start = *start;
            }
            SliceFill { indices, .. } => p.indices = indices.clone(),
            Quantile { dim, keepdim, .. }
            | Percentile { dim, keepdim, .. }
            | VectorNorm { dim, keepdim, .. } => {
                p.dim = Some(*dim);
                p.keepdim = *keepdim;
            }
            Normalize { dim, .. } | CosineSimilarity { dim, .. } => p.dim = Some(*dim),
            MaskedReduction { dims, keepdim } => {
                p.dims = dims.clone();
                p.keepdim = *keepdim;
            }
            Histogram { bins, .. } => p.n = Some(*bins),
            RngFloat { shape, dtype } | RngInteger { shape, dtype, .. } => {
                p.shape = Some(shape.iter().map(|&n| n as i128).collect());
                p.dtype = Some(*dtype);
            }
            Multinomial { samples, .. } => p.n = Some(*samples),
            LengthsToMask { max_len, .. } => p.n = *max_len,
            Tensordot { left, right } => {
                p.source = left.clone();
                p.destination = right.clone();
            }
            Quantize { axis } => p.dim = *axis,
            Dequantize { axis, dtype } => {
                p.dim = *axis;
                p.dtype = Some(*dtype);
            }
            SplitSizes { sizes, dim } => {
                p.size = sizes.clone();
                p.dim = Some(*dim);
            }
            MoveDim {
                source,
                destination,
            } => {
                p.source = vec![*source];
                p.destination = vec![*destination];
            }
            MoveDims {
                source,
                destination,
            } => {
                p.source = source.clone();
                p.destination = destination.clone();
            }
            Roll { dim, .. } => p.dim = Some(*dim),
            RollDims { dims, .. } => p.dims = Some(dims.clone()),
            Advanced {
                indices,
                array_positions,
            } => {
                p.indices = indices.clone();
                p.array_positions = array_positions.clone();
            }
            Repeats(sizes) => p.size = sizes.clone(),
            Narrow { dim, start, len } => {
                p.dim = Some(*dim);
                p.start = *start;
                p.size = vec![*len];
            }
            Index(index) => p.start = *index,
            GetOnDim { dim, index } => {
                p.dim = Some(*dim);
                p.start = *index;
            }
            Unfold { dim, size, step } => {
                p.dim = Some(*dim);
                p.size = vec![*size];
                p.step = Some(*step);
            }
            Count(n) | RandPerm { n, .. } => p.n = Some(*n),
            Offset(offset) => p.offset = *offset,
            Diagonal { offset, dim1, dim2 } => {
                p.offset = *offset;
                p.dims = Some(vec![*dim1, *dim2]);
            }
            GridIndexing(indexing) => p.xy = *indexing == super::GridIndexing::XY,
            Power(_) | Rotation { .. } => (),
            Eye {
                rows, cols, dtype, ..
            } => {
                p.size = vec![*rows, *cols];
                p.dtype = Some(*dtype);
            }
            Arange {
                start, end, step, ..
            } => {
                p.dtype = Some(start.dtype());
                if let (Some(a), Some(b), Some(s)) = (
                    start.integer(),
                    end.integer(),
                    step.unwrap_or(OpScalar::I64(1)).integer(),
                ) {
                    p.range = Some((a, b, s));
                }
            }
            Linspace { start, steps, .. } => {
                p.dtype = Some(start.dtype());
                p.n = Some(*steps);
            }
            Logspace { dtype, steps, .. } => {
                p.dtype = Some(*dtype);
                p.n = Some(*steps);
            }
            Full { shape, value, .. } => {
                p.shape = Some(shape.dims().iter().map(|&n| n as i128).collect());
                p.dtype = Some(value.dtype());
            }
            TriangleMask { shape, .. } => {
                p.shape = Some(shape.dims().iter().map(|&n| n as i128).collect())
            }
            Dim(i) => p.dim = Some(*i),
            Dims(a) => p.dims = Some(a.clone()),
            Shape(s) => p.shape = Some(s.clone()),
            DType(t) => p.dtype = Some(*t),
            RandInt { shape, dtype, .. } | Factory { shape, dtype, .. } => {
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
