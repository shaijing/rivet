//! Tensor operations, their parameters and the shared operation registry.

pub(super) mod access;
mod advanced;
mod basic;
pub(super) mod construction;
pub(crate) mod contractions;
mod convert;
mod counts;
pub(crate) mod definition;
pub mod element;
mod elementwise;
pub(crate) mod forward;
mod output;
pub(crate) use params::with_op_scalar;
pub use params::{OpParams, OpScalar};
mod factories;
mod index;
mod inputs;
pub(crate) use inputs::PrimitiveInputs;
pub(crate) use primitive::Eager;
pub(crate) mod infer;
pub(crate) mod internal_kernel;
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
pub(crate) mod typed;
mod view;

pub use advanced::{AdvancedIndex, TensorDimIter};
pub use definition::OpInfo;
pub(crate) use definition::define_ops;
pub use elementwise::{BinaryOp, CmpOp, UnaryOp};
pub use factories::{GridIndexing, LinspaceElement};
pub use linalg::{MatrixSide, TriangularOptions, givens_rotation};
pub use padding::PadMode;
pub use primitive::{JetKind, JvpKind, Primitive, PrimitiveId, PrimitiveOp, bind};
pub use reductions::ReduceOp;
pub use registry::{OpId, PRIMITIVES, primitives};
pub use schema::{OpArity, OpFamily, OpKind, OpOutput, OpSchema};
pub use sequence::PaddingSide;
pub use spatial::{
    ConvOptions, GridPadding, GridSampleOptions, Pool2dOptions, ResizeMode, ResizeOptions,
    SpatialLayout,
};
pub use spec::{InferOptions, OutputSpec};
pub use spectral::{FftNorm, StftOptions};

pub(crate) use linalg::{RankOptions, RankUpdate};
pub(crate) use masks::Tolerance;
pub(crate) use numerics::{Pair, Unary};
pub(crate) use ordering::{Order, Outputs};
pub(crate) use reductions::{Aggregate, Reduction, Scan};
pub(crate) use spectral::Transform;

pub(crate) use spatial::{forward_len, window_len};
