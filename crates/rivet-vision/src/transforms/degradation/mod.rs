//! Noise, weather, and visual artifacts.

pub(in crate::transforms) mod artifacts;
pub(in crate::transforms) mod flare;
pub(in crate::transforms) mod fog;
pub(crate) mod frequency;
pub use crate::transforms::degradation::flare::{LensFlareConfig, RandomSunFlareConfig};
pub(crate) mod noise;
pub(in crate::transforms) mod weather;

pub use crate::transforms::degradation::artifacts::{AnnotationArtifactsConfig, ArtifactElement};
pub use crate::transforms::degradation::fog::{
    AtmosphericFogConfig, FogDepthMode, RandomFogConfig,
};
pub use crate::transforms::degradation::noise::{
    AdditiveDistribution, AdditiveNoiseConfig, NoiseSharing, gaussian_noise, shot_noise,
};
pub use crate::transforms::degradation::weather::{
    RainType, RandomGravelConfig, RandomRainConfig, RandomSnowConfig, SnowMethod, SpatterConfig,
    SpatterMode,
};
