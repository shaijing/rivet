//! Typed CPU kernels and dtype dispatch.

use super::{CpuStorage, CpuStorageRef, buffer, storage};

pub(crate) mod advanced;
#[cfg(feature = "blas")]
mod blas;
pub(crate) mod contractions;
mod dispatch;
mod elementwise;
mod factory;
mod index;
mod join;
pub(crate) mod linalg;
pub(crate) mod masks;
mod math;
pub(crate) mod matmul;
pub(crate) mod numerics;
pub(crate) mod ordering;
pub(crate) mod padding;
#[cfg(target_arch = "x86_64")]
mod reduce_simd;
pub(crate) mod reductions;
pub(crate) mod spatial;
pub(crate) mod spectral;
pub(crate) mod utils;

pub(super) const FAMILIES: &[&[super::registry::Registration]] = &[
    advanced::KERNELS,
    contractions::KERNELS,
    dispatch::KERNELS,
    elementwise::KERNELS,
    factory::KERNELS,
    index::KERNELS,
    join::KERNELS,
    linalg::KERNELS,
    masks::KERNELS,
    matmul::KERNELS,
    numerics::KERNELS,
    ordering::KERNELS,
    padding::KERNELS,
    reductions::KERNELS,
    spatial::KERNELS,
    spectral::KERNELS,
];
