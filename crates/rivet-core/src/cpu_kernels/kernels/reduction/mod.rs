//! Axis reductions, scans, ordering and counts.
mod argsort;
mod axis;
pub(super) mod counts;
mod element;
mod log_sum_exp;
pub(super) mod ordering;
pub(super) mod reduce;
#[cfg(target_arch = "x86_64")]
mod simd;
