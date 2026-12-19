//! Host implementations grouped by operator family.
use super::registry::Registration;

mod creation;
mod elementwise;
use rivet_kernels::float;
mod indexing;
pub(crate) use indexing::masks::count_hits;
mod layout;
pub(crate) mod linalg;
mod reduction;
mod spatial;
mod spectral;

pub(super) const FAMILIES: &[&[Registration]] = &[
    creation::factory::KERNELS,
    creation::sampling::KERNELS,
    elementwise::pointwise::KERNELS,
    elementwise::unary::KERNELS,
    elementwise::numerics::KERNELS,
    elementwise::quantization::KERNELS,
    indexing::advanced::KERNELS,
    indexing::gather_scatter::KERNELS,
    indexing::masks::KERNELS,
    layout::join::KERNELS,
    layout::padding::KERNELS,
    layout::sequence::KERNELS,
    layout::transfer::KERNELS,
    linalg::bindings::KERNELS,
    linalg::basic::KERNELS,
    linalg::lapack::KERNELS,
    linalg::matmul::KERNELS,
    linalg::contractions::KERNELS,
    reduction::counts::KERNELS,
    reduction::ordering::KERNELS,
    reduction::reduce::KERNELS,
    spatial::KERNELS,
    spectral::KERNELS,
];
