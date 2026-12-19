//! Decoded volumes use DHW or DHWC. Masks are DHW class/instance IDs,
//! and keypoints are stored as [N, 3] in X, Y, Z pixel-center coordinates.

mod bias;
mod callback;
mod crop_pad;
mod dropout;
mod elastic;
mod intensity;
mod motion;
mod reorient;
mod resample;
mod sample;
mod spectral;
mod warp;

pub use crate::volume::bias::BiasFieldConfig;
pub use crate::volume::crop_pad::{
    Crop3DConfig, Pad3DConfig, PadIfNeeded3DConfig, RandomResizedCrop3DConfig,
};
pub use crate::volume::dropout::CoarseDropout3DConfig;
pub use crate::volume::elastic::ElasticTransform3DConfig;
pub use crate::volume::motion::MotionArtifactConfig;
pub use crate::volume::reorient::volume_axis_mask;
pub use crate::volume::resample::{Anisotropy3DConfig, Resize3DConfig, VolumeInterpolation};
pub use crate::volume::sample::VolumeSample;
pub use crate::volume::spectral::{
    GhostingArtifactConfig, GibbsRingingConfig, KSpaceSpikeNoiseConfig,
};
pub use crate::volume::warp::{Affine3DConfig, VolumeBorder};
