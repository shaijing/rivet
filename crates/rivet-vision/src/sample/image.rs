use arrow_buffer::Buffer;

use rivet_core::Tensor;

use crate::errors::{VisionResult, invalid_argument};

/// Semantic image axis order. The tensor itself remains the source of truth
/// for shape, dtype, strides, and storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageAxisOrder {
    Hwc,
    Chw,
}

impl ImageAxisOrder {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hwc => "HWC",
            Self::Chw => "CHW",
        }
    }

    pub fn batch_as_str(self) -> &'static str {
        match self {
            Self::Hwc => "NHWC",
            Self::Chw => "NCHW",
        }
    }
}

/// An encoded (still compressed) image sample.
///
/// `Buffer::clone()` retains the Arrow buffer allocation, so encoded sources
/// remain zero-copy at the persistence boundary.
#[derive(Clone, Debug)]
pub struct EncodedImageSample {
    pub image: Buffer,
    pub label: i64,
}

#[derive(Clone, Debug)]
pub struct DecodedSample {
    pub image: Tensor,
    pub label: i64,
}

#[derive(Clone, Debug)]
pub struct ImageBatch {
    pub images: Tensor,
    pub labels: Tensor,
    /// Semantic order of the image dimensions after the batch dimension.
    pub axis_order: ImageAxisOrder,
}

impl ImageBatch {
    /// Transfer both tensors once, after worker transforms and batching.
    pub fn to_device(&self, device: &rivet_core::Device) -> VisionResult<Self> {
        Ok(Self {
            images: self.images.to_device(device)?,
            labels: self.labels.to_device(device)?,
            axis_order: self.axis_order,
        })
    }
}

#[derive(Clone, Debug)]
pub enum ImageSample {
    Encoded(EncodedImageSample),
    Decoded(DecodedSample),
}

impl ImageSample {
    pub fn into_decoded(self) -> VisionResult<DecodedSample> {
        match self {
            Self::Decoded(sample) => Ok(sample),
            Self::Encoded(_) => Err(invalid_argument("image must be decoded before batching")),
        }
    }
}
