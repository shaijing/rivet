//! Dataset, sample and operator identities for deterministic pipeline draws.
//! The underlying generator and seed mixing live in rivet-core.

mod context;
mod key;

/// Version of the semantic seed derivation used by Rivet pipelines.
pub const RNG_ALGORITHM_VERSION: u32 = 1;

pub use crate::random::context::{
    DOMAIN_SAMPLER, DOMAIN_TENSOR, DOMAIN_TRANSFORM, RandomContext, RandomDomain,
};
pub use crate::random::key::{OpKey, SampleKey};
