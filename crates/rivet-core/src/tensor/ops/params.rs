use super::InferOptions;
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
            Transpose(flag) => p.transpose = *flag,
        }
        p
    }
}
