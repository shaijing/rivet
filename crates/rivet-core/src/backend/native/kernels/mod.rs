//! Typed CPU kernels and dtype pointwise.

use super::{CpuStorage, CpuStorageRef, buffer, storage};

pub(crate) mod advanced;
#[cfg(feature = "blas")]
mod blas;
pub(crate) mod contractions;
mod counts;
mod elementwise;
mod factory;
mod index;
mod join;
pub(crate) mod linalg;
mod linear;
pub(crate) mod masks;
mod math;
pub(crate) mod matmul;
pub(crate) mod numerics;
pub(crate) mod ordering;
pub(crate) mod padding;
mod pointwise;
mod quantization;
#[cfg(target_arch = "x86_64")]
mod reduce_simd;
pub(crate) mod reductions;
mod sampling;
mod sequence;
pub(crate) mod spatial;
pub(crate) mod spectral;
pub(crate) mod utils;

pub(super) const FAMILIES: &[&[super::registry::Registration]] = &[
    advanced::KERNELS,
    contractions::KERNELS,
    counts::KERNELS,
    pointwise::KERNELS,
    elementwise::KERNELS,
    factory::KERNELS,
    index::KERNELS,
    join::KERNELS,
    linalg::KERNELS,
    linear::KERNELS,
    masks::KERNELS,
    matmul::KERNELS,
    numerics::KERNELS,
    ordering::KERNELS,
    padding::KERNELS,
    quantization::KERNELS,
    reductions::KERNELS,
    sampling::KERNELS,
    sequence::KERNELS,
    spatial::KERNELS,
    spectral::KERNELS,
];
