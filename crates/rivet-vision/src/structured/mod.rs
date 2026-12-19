//! Structured detection/segmentation samples, isolated from the classification
//! fast path. All instance fields share the first dimension.
mod annotations;
mod bbox_safe;
mod bbox_subset;
pub use crate::structured::bbox_safe::BBoxSafeRandomCropConfig;
pub use crate::structured::bbox_subset::BBoxSubsetSafeRandomCropConfig;
mod constrained_dropout;
pub use crate::structured::constrained_dropout::ConstrainedCoarseDropoutConfig;
mod copy_paste;
pub use crate::structured::copy_paste::{CopyAndPasteConfig, CopyPasteDonor};
mod dispatch;
mod geometry;
mod guided_dropout;
pub use crate::structured::guided_dropout::GuidedCoarseDropoutConfig;
mod mask_crop;
mod mask_dropout;
pub use crate::structured::mask_crop::CropNonEmptyMaskConfig;
pub use crate::structured::mask_dropout::MaskDropoutConfig;
mod mosaic;
pub use crate::structured::mosaic::{MosaicConfig, MosaicFit};
mod near_bbox;
mod overlay;
pub use crate::structured::overlay::{OverlayElement, OverlayElementsConfig};
mod pipeline;
mod spatial_dropout;
pub use crate::structured::annotations::{
    AtLeastOneBBoxRandomCropConfig, BoxFormat, RandomIoUCropConfig, StructuredSample,
};
pub use crate::structured::near_bbox::RandomCropNearBBoxConfig;
pub use crate::structured::pipeline::{
    StructuredBatch, StructuredLoader, StructuredOp, StructuredPipeline,
};
pub use crate::structured::spatial_dropout::{SpatialDropout, StructuredDropoutConfig};
