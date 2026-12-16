use super::InferOptions;
use crate::{DType, Device, FftNorm, Shape, TensorIndex};

/// Typed parameters for the shared-input execution interface.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub enum OpParams {
    #[default]
    None,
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
            None => (),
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
