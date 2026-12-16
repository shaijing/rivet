//! Backend-independent operation parameters and reduction plans.
mod linalg;
mod spatial;
mod spectral;

pub use linalg::{MatrixSide, TriangularOptions};
pub use spatial::{
    ConvOptions, GridPadding, GridSampleOptions, Pool2dOptions, ResizeMode, ResizeOptions,
    SpatialLayout,
};
pub use spectral::{FftNorm, StftOptions};

/// Boundary rules for [`crate::Tensor::pad`]. For a typed nonzero fill use
/// [`crate::Tensor::pad_constant`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PadMode {
    Zero,
    /// Repeat the nearest boundary element.
    Edge,
    /// Mirror the interior without repeating the boundary element.
    Reflect,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GridIndexing {
    /// Matrix indexing, preserving input axis order.
    #[default]
    IJ,
    /// Cartesian indexing exchanges the first two output axes.
    XY,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PaddingSide {
    Left,
    #[default]
    Right,
}
#[derive(Clone, Copy)]
pub(crate) enum Aggregate {
    Sum,
    Min,
    Max,
    Product,
    Mean,
    Variance,
    Std,
}

#[derive(Clone, Copy)]
pub(crate) enum Scan {
    Sum,
    Product,
    Min,
    Max,
}

pub(crate) struct Reduction {
    pub op: Aggregate,
    pub width: usize,
    pub count: usize,
    pub correction: usize,
    pub include_mean: bool,
}

#[derive(Clone, Copy)]
pub(crate) enum Unary {
    Sigmoid,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Asinh,
    Acosh,
    Atanh,
    Erf,
    Deg2Rad,
    Rad2Deg,
    Relu,
    Silu,
    Gelu,
    GeluErf,
    LeakyRelu(f64),
    Softplus,
    BitwiseNot,
}

#[derive(Clone, Copy)]
pub(crate) enum Pair {
    Atan2,
    Hypot,
    Remainder,
    Fmod,
    FloorDivide,
    Powi,
    And,
    Or,
    Xor,
    LeftShift,
    RightShift,
}

#[derive(Clone, Copy)]
pub(crate) enum Outputs {
    Values,
    Indices,
    Both,
}

#[derive(Clone, Copy)]
pub(crate) enum Order {
    Select {
        k: usize,
        descending: bool,
        sorted: bool,
    },
    Extreme {
        min: bool,
    },
    Median,
    Quantile(f64),
    NanExtreme {
        min: bool,
    },
    NanSum,
    NanMean,
}

#[derive(Clone, Copy)]
pub(crate) struct Tolerance {
    pub rtol: f64,
    pub atol: f64,
    pub equal_nan: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Transform {
    Real,
    Complex,
    Inverse,
    OneSided,
    InverseReal,
}

impl Transform {
    pub(crate) fn name(self) -> &'static str {
        use crate::OpId;
        match self {
            Self::Real => OpId::Fft,
            Self::Complex => OpId::FftComplex,
            Self::Inverse => OpId::Ifft,
            Self::OneSided => OpId::Rfft,
            Self::InverseReal => OpId::Irfft,
        }
        .name()
    }

    pub(crate) fn complex_input(self) -> bool {
        matches!(self, Self::Complex | Self::Inverse | Self::InverseReal)
    }
}

#[derive(Clone, Copy)]
pub(crate) enum RankUpdate {
    One,
    Two,
    Gram,
    TwoK,
}

#[derive(Clone, Copy)]
pub(crate) struct RankOptions {
    pub kind: RankUpdate,
    pub transpose: bool,
    pub upper: bool,
    pub alpha: f64,
    pub beta: f64,
}
