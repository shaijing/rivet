//! Metadata for registered operation inference.

use crate::tensor::ops::OpOutput;
use crate::{DType, Device, InferredTensor, TensorIndex};

/// Tensor results in return order. Iterators describe one item and its count.
/// Bool, index and unit results have no tensor entries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputSpec {
    pub output: OpOutput,
    pub tensors: Vec<InferredTensor>,
    pub iterator_len: Option<usize>,
}

/// Metadata arguments only. Axis lists are signed and use the input rank,
/// or the output rank for insertions. Size vectors follow spatial axis order.
#[derive(Clone, Debug, Default)]
pub struct InferOptions {
    /// Explicit destination for factories and device transfers.
    pub device: Option<Device>,
    pub dtype: Option<DType>,
    pub shape: Option<Vec<i128>>,
    pub dim: Option<isize>,
    pub dims: Option<Vec<isize>>,
    pub keepdim: bool,
    pub correction: Option<usize>,
    pub transpose: bool,
    pub right_side: bool,
    pub offset: isize,
    pub size: Vec<usize>,
    pub start: usize,
    pub step: Option<usize>,
    pub k: Option<usize>,
    pub n: Option<usize>,
    /// Inclusive lower and upper limits for the dense bincount output.
    pub bin_bounds: Option<(usize, usize)>,
    /// Integer range bounds and signed step, for arange and arange_step.
    pub range: Option<(i64, i64, i64)>,
    pub padding: Vec<(usize, usize)>,
    pub indices: Vec<TensorIndex>,
    pub array_positions: Vec<usize>,
    pub source: Vec<isize>,
    pub destination: Vec<isize>,
    pub equation: String,
    pub xy: bool,
    pub channels_last: bool,
    pub kernel: Vec<usize>,
    pub stride: Vec<usize>,
    pub dilation: Vec<usize>,
    pub output_padding: Vec<usize>,
    pub groups: Option<usize>,
    pub center: Option<bool>,
    pub onesided: Option<bool>,
}
