use super::{native_input, native_output};
use crate::backend::native::kernels::spectral;
use crate::ops::attributes::Transform;
use crate::{FftNorm, Result, StftOptions, Storage, Tensor};

pub(in crate::tensor) fn transform(
    x: &Tensor,
    shape: Vec<usize>,
    axis: usize,
    n: usize,
    norm: FftNorm,
    kind: Transform,
) -> Result<Tensor> {
    match x.storage() {
        Storage::Cpu(_) => {
            spectral::transform(native_input(x), shape, axis, n, norm, kind).and_then(native_output)
        }
    }
}

pub(in crate::tensor) fn frames(
    x: &Tensor,
    shape: Vec<usize>,
    options: StftOptions,
    window: Option<&Tensor>,
) -> Result<Tensor> {
    match x.storage() {
        Storage::Cpu(_) => {
            spectral::frames(native_input(x), shape, options, window.map(native_input))
                .and_then(native_output)
        }
    }
}
