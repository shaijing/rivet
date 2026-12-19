//! Image geometry, coordinate remapping, interpolation, and padding.

pub(in crate::transforms) mod advanced_geometry;
pub(in crate::transforms) mod border_crop;
pub(in crate::transforms) mod crop;
pub(in crate::transforms) mod crop_pad;
pub(in crate::transforms) mod elastic_map;
pub(in crate::transforms) mod flip;
pub(in crate::transforms) mod grid_shuffle;
pub(in crate::transforms) mod letterbox;
pub(in crate::transforms) mod longest_size;
pub(in crate::transforms) mod multi_crop;
pub(in crate::transforms) mod pad;
pub(in crate::transforms) mod pad_needed;
pub(in crate::transforms) mod piecewise;
pub(in crate::transforms) mod random_rotation;
pub(crate) mod remap;
pub(in crate::transforms) mod resize;
pub(in crate::transforms) mod resized_crop;
pub(in crate::transforms) mod rotate;
pub(in crate::transforms) mod sized_crop;
pub(in crate::transforms) mod thin_plate;
pub(in crate::transforms) mod water;

pub use crate::transforms::spatial::advanced_geometry::{
    AffineConfig, ArbitraryRotateConfig, ElasticTransformConfig, PerspectiveConfig, Point2,
    RandomAffineConfig, RandomPerspectiveConfig, SafeRotateConfig,
};
pub(crate) use crate::transforms::spatial::advanced_geometry::{
    homography, pillow_affine_map, rotation_inverse,
};
pub(crate) use crate::transforms::spatial::border_crop::sample_border_crop;
pub use crate::transforms::spatial::crop::{CenterCropConfig, CropConfig, RandomCropConfig};
pub use crate::transforms::spatial::crop_pad::{CropAndPadConfig, CropPadAmounts};
pub use crate::transforms::spatial::flip::{FlipConfig, FlipDirection, RandomHorizontalFlipConfig};
pub use crate::transforms::spatial::grid_shuffle::RandomGridShuffleConfig;
pub use crate::transforms::spatial::letterbox::LetterBoxConfig;
pub(crate) use crate::transforms::spatial::longest_size::sample_scale;
pub use crate::transforms::spatial::longest_size::{LongestMaxSizeConfig, LongestSizeLimit};
pub use crate::transforms::spatial::multi_crop::{FiveCropConfig, TenCropConfig};
pub use crate::transforms::spatial::pad::PadConfig;
pub use crate::transforms::spatial::pad_needed::{PadIfNeededConfig, PadPosition};
pub use crate::transforms::spatial::piecewise::{GridElasticDeformConfig, PiecewiseAffineConfig};
pub use crate::transforms::spatial::random_rotation::RandomRotationConfig;
pub use crate::transforms::spatial::remap::{
    GridDistortionConfig, OpticalDistortionConfig, OpticalDistortionMode,
};
pub use crate::transforms::spatial::resize::{InterpolationMode, ResizeConfig};
pub use crate::transforms::spatial::resized_crop::{CropRegion, RandomResizedCropConfig};
pub use crate::transforms::spatial::rotate::SquareSymmetry;
pub(crate) use crate::transforms::spatial::rotate::quarter_turn;
pub use crate::transforms::spatial::rotate::{RotateConfig, RotationAngle};
pub use crate::transforms::spatial::sized_crop::RandomSizedCropConfig;
pub use crate::transforms::spatial::thin_plate::ThinPlateSplineConfig;
pub use crate::transforms::spatial::water::WaterRefractionConfig;

/// Padding semantics shared by geometry transforms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaddingMode {
    Constant,
    Edge,
    Reflect,
    Symmetric,
}
