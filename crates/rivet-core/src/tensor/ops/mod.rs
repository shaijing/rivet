//! Tensor operations, their parameters and the shared operation registry.

pub(super) mod access;
mod advanced;
mod basic;
pub(super) mod construction;
pub(crate) mod contractions;
mod convert;
mod counts;
pub(crate) mod definition;

mod elementwise;
mod weak;

pub(crate) use crate::tensor::ops::params::with_op_scalar;
pub use crate::tensor::ops::params::{OpParams, OpScalar};
mod factories;
mod index;
mod inputs;
pub(crate) use crate::tensor::ops::inputs::PrimitiveInputs;
pub(crate) use crate::tensor::ops::primitive::Eager;
pub(crate) mod infer;

mod join;
mod linalg;
mod linear;
mod masks;
mod matmul;
mod numerics;
mod ordering;
mod padding;
mod params;
mod primitive;
mod quantization;
mod reductions;
mod registry;
mod sampling;
mod schema;
mod sequence;
pub(super) mod slice;
mod spatial;
mod spec;
pub(crate) mod special;
mod spectral;

mod view;

pub use crate::tensor::ops::advanced::{AdvancedIndex, TensorDimIter};
pub use crate::tensor::ops::definition::OpInfo;
pub(crate) use crate::tensor::ops::definition::define_ops;
pub use crate::tensor::ops::elementwise::{BinaryOp, CmpOp, UnaryOp};
pub use crate::tensor::ops::factories::{GridIndexing, LinspaceElement};
pub use crate::tensor::ops::linalg::{MatrixSide, TriangularOptions, givens_rotation};
pub use crate::tensor::ops::padding::PadMode;
pub use crate::tensor::ops::primitive::{
    JetKind, JvpKind, ParamKind, ParamRule, Primitive, PrimitiveId, PrimitiveOp, bind,
};
pub use crate::tensor::ops::reductions::ReduceOp;
pub use crate::tensor::ops::registry::{OpId, PRIMITIVES, primitives};
pub use crate::tensor::ops::schema::{OpArity, OpFamily, OpKind, OpOutput, OpSchema};
pub use crate::tensor::ops::sequence::PaddingSide;
pub use crate::tensor::ops::spatial::{
    ConvOptions, GridPadding, GridSampleOptions, Pool2dOptions, ResizeMode, ResizeOptions,
    SpatialLayout,
};
pub use crate::tensor::ops::spec::{InferOptions, OutputSpec};
pub use crate::tensor::ops::spectral::{FftNorm, StftOptions};

pub(crate) use crate::tensor::ops::linalg::{RankOptions, RankUpdate};
pub(crate) use crate::tensor::ops::spatial::window_len;
pub(crate) use crate::tensor::ops::spectral::Transform;
