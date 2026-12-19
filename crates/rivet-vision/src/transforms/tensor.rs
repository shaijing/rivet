//! Traceable image transforms for HWC/CHW images and NHWC/NCHW batches.
//! All data-dependent parameters are tensors. Sizes and layouts are static.
use super::{FlipDirection, NormalizeConfig, representation::normalize::affine_params};
use crate::sample::ImageAxisOrder;
use ImageAxisOrder::{Chw, Hwc};
use rivet_core::{DType, Error, Result, Tensor};

fn invalid(reason: &'static str) -> Error {
    Error::InvalidArgument {
        op: "image transform",
        reason,
    }
}

fn batch_axes(x: &Tensor) -> Result<usize> {
    match x.rank() {
        3 => Ok(0),
        4 => Ok(1),
        _ => Err(invalid("expected a rank-3 image or rank-4 batch")),
    }
}

/// Change channel order while keeping any leading batch axis.
pub fn layout(x: &Tensor, from: ImageAxisOrder, to: ImageAxisOrder) -> Result<Tensor> {
    let batch = batch_axes(x)?;
    let axes: &[usize] = match (batch, from, to) {
        (0, Hwc, Chw) => &[2, 0, 1],
        (0, Chw, Hwc) => &[1, 2, 0],
        (1, Hwc, Chw) => &[0, 3, 1, 2],
        (1, Chw, Hwc) => &[0, 2, 3, 1],
        _ => return Ok(x.clone()),
    };
    x.permute(axes)
}

/// Crop at [top,left] or per-image [B,2] origins in the zero-padded image.
/// Out-of-range origins clamp to the closest window that fits.
pub fn crop(
    x: &Tensor,
    origins: &Tensor,
    size: [usize; 2],
    padding: usize,
    order: ImageAxisOrder,
) -> Result<Tensor> {
    let batch = batch_axes(x)?;
    if size.contains(&0) {
        return Err(invalid("crop dimensions must be positive"));
    }
    let mut image = layout(x, order, Hwc)?;
    if padding != 0 {
        for axis in batch..batch + 2 {
            image = image.pad_with_zeros(axis, padding, padding)?;
        }
    }
    let result = if batch == 0 {
        image.dynamic_slice(origins, &size)?
    } else {
        let starts = if origins.dims() == [2] {
            origins.broadcast_as((x.dims()[0], 2))?
        } else {
            origins.clone()
        };
        image.batch_dynamic_slice(&starts, &size)?
    };
    layout(&result, Hwc, order)
}

/// Reverse one spatial axis, optionally selecting images with a U8 scalar or [B] mask.
pub fn flip(
    x: &Tensor,
    direction: FlipDirection,
    mask: Option<&Tensor>,
    order: ImageAxisOrder,
) -> Result<Tensor> {
    let batch = batch_axes(x)?;
    let axis = batch
        + usize::from(order == Chw)
        + usize::from(matches!(direction, FlipDirection::Horizontal));
    let Some(mask) = mask else {
        return x.flip(&[axis]);
    };
    if mask.dtype() != DType::U8
        || !(mask.rank() == 0 || batch == 1 && mask.dims() == [x.dims()[0]])
    {
        return Err(invalid(
            "flip mask must be a uint8 scalar or [batch] vector",
        ));
    }
    let mut shape = vec![1; x.rank()];
    if mask.rank() == 1 {
        shape[0] = x.dims()[0];
    }
    let condition = mask.reshape(shape)?.broadcast_as(x.dims())?;
    condition.where_cond(&x.flip(&[axis])?, x)
}

/// Convert byte images to channel-first F32 in [0,1]. F32 input keeps its scale.
pub fn to_tensor(x: &Tensor, order: ImageAxisOrder) -> Result<Tensor> {
    let y = layout(x, order, Chw)?;
    match y.dtype() {
        DType::U8 => y.to_dtype(DType::F32)?.div_scalar(255f32),
        DType::F32 => Ok(y),
        _ => Err(invalid("to_tensor expects uint8 or float32")),
    }
}

/// Normalize U8 with the same affine coefficients as the direct Host kernel.
/// For F32, subtract the mean and divide by the standard deviation.
pub fn normalize(x: &Tensor, config: &NormalizeConfig, order: ImageAxisOrder) -> Result<Tensor> {
    let batch = batch_axes(x)?;
    let axis = if order == Hwc { x.rank() - 1 } else { batch };
    config
        .validate()
        .and_then(|_| config.validate_channel_count(x.dims()[axis]))
        .map_err(|e| Error::KernelArgument(e.to_string()))?;
    let constant = |v: &[f32]| {
        let mut dims = vec![1; x.rank()];
        dims[axis] = v.len();
        Tensor::from_slice(v, dims, x.device())
    };
    match x.dtype() {
        DType::U8 => {
            let (scale, bias) = affine_params(&config.mean, &config.std, config.mean.len());
            Ok(x.to_dtype(DType::F32)?
                .broadcast_mul(&constant(&scale)?)?
                .broadcast_add(&constant(&bias)?)?)
        }
        DType::F32 => Ok(x
            .broadcast_sub(&constant(&config.mean)?)?
            .broadcast_div(&constant(&config.std)?)?),
        _ => Err(invalid("normalize expects uint8 or float32")),
    }
}
