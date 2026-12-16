//! Public tensor operations grouped by kernel family.
mod advanced;
mod basic;
mod contractions;
mod counts;
mod elementwise;
mod factories;
mod join;
mod linalg;
mod linear;
mod masks;
mod matmul;
mod numerics;
mod ordering;
mod padding;
mod quantization;
mod reductions;
mod sampling;
mod sequence;
mod spatial;
mod spectral;

pub use advanced::{AdvancedIndex, TensorDimIter};
pub use factories::LinspaceElement;
pub use linalg::givens_rotation;
