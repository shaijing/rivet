use rivet_core::{Device, Error, Tensor, TensorElement};

use crate::errors::{VisionResult, invalid_argument, invalid_shape};
use crate::sample::image::{DecodedSample, ImageAxisOrder, ImageBatch};

#[derive(Clone, Debug)]
pub struct PaddedImageBatch {
    pub batch: ImageBatch,
    /// An NHW uint8 tensor with 1 for source pixels and 0 for padding.
    pub valid_mask: Tensor,
}

/// Collate differently sized images by padding at the bottom and right.
/// `multiple` rounds the output height and width up independently.
pub fn pad_image_batch<T: TensorElement>(
    samples: &[DecodedSample],
    axis_order: ImageAxisOrder,
    multiple: usize,
    fill: T,
) -> VisionResult<PaddedImageBatch> {
    let first = samples
        .first()
        .ok_or_else(|| invalid_argument("expected at least one image"))?;
    if multiple == 0 {
        return Err(invalid_argument("padding multiple must be positive"));
    }
    let (h, w, c) = match axis_order {
        ImageAxisOrder::Hwc => (0, 1, 2),
        ImageAxisOrder::Chw => (1, 2, 0),
    };
    let channels = first.image.dim(c)?;
    let mut height = 0;
    let mut width = 0;
    for sample in samples {
        let dims = sample.image.dims();
        if dims.len() != 3 || dims[c] != channels {
            return Err(invalid_shape(
                "expected rank-3 images with the same channel count",
            ));
        }
        height = height.max(dims[h]);
        width = width.max(dims[w]);
    }
    let round = |size: usize| {
        size.div_ceil(multiple)
            .checked_mul(multiple)
            .ok_or(Error::ShapeElementCountOverflow)
    };
    let (height, width) = (round(height)?, round(width)?);
    let shape = match axis_order {
        ImageAxisOrder::Hwc => [height, width, channels],
        ImageAxisOrder::Chw => [channels, height, width],
    };
    let images: Vec<_> = samples.iter().map(|sample| &sample.image).collect();
    let images = Tensor::stack_padded(&images, &shape, fill)?;
    let labels = Tensor::from_exact_iter(
        samples.iter().map(|sample| sample.label),
        [samples.len()],
        &Device::Host,
    )?;
    let valid_mask =
        Tensor::from_exact_writer([samples.len(), height, width], &Device::Host, |out| {
            for sample in samples {
                let dims = sample.image.dims();
                for _ in 0..dims[h] {
                    out.extend_repeated(1u8, dims[w])?;
                    out.extend_repeated(0u8, width - dims[w])?;
                }
                out.extend_repeated(0u8, (height - dims[h]) * width)?;
            }
            Ok(())
        })?;
    Ok(PaddedImageBatch {
        batch: ImageBatch {
            images,
            labels,
            axis_order,
        },
        valid_mask,
    })
}
