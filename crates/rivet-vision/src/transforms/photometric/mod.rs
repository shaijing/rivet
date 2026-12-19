//! Color, intensity, and color distribution transforms.

pub mod color;
pub use crate::transforms::photometric::local_color::{
    IlluminationEffect, IlluminationMode, RandomShadowConfig,
};
pub(in crate::transforms) mod distribution;
pub(in crate::transforms) mod fda;
pub(in crate::transforms) mod histogram_match;
pub(in crate::transforms) mod local_color;
pub(in crate::transforms) mod pca;
pub(in crate::transforms) mod stain;
pub(in crate::transforms) mod u8_color;

pub use crate::transforms::photometric::color::{
    AutocontrastConfig, BrightnessConfig, ColorJitterConfig, ColorJitterParams, ColorizeConfig,
    ContrastConfig, EqualizeConfig, GammaConfig, GrayscaleConfig, HueConfig, InvertConfig,
    PosterizeConfig, RandomGrayscaleConfig, SaturationConfig, SharpnessConfig, SolarizeConfig,
};
pub use crate::transforms::photometric::distribution::{
    DistributionMode, PixelDistributionAdaptationConfig,
};
pub use crate::transforms::photometric::fda::FdaConfig;
pub use crate::transforms::photometric::histogram_match::{
    HistogramMatchingConfig, ReferenceImages,
};
pub use crate::transforms::photometric::stain::{HEStainConfig, StainBasis, StainResidual};
