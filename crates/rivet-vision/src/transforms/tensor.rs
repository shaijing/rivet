//! Image transforms use HWC/CHW sample axes. The public NHWC/NCHW
//! convenience paths map the same functions over the leading dimension.

use rivet_core::{DType, Error, Result, Tensor, vmap};

use crate::sample::ImageAxisOrder;
use crate::sample::ImageAxisOrder::{Chw, Hwc};
use crate::transforms::{FlipDirection, NormalizeConfig, representation::normalize::affine_params};

fn invalid(reason: &'static str) -> Error {
    Error::InvalidArgument {
        op: "image transform",
        reason,
    }
}

fn map_image(x: &Tensor, sample: impl FnOnce(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
    match x.rank() {
        3 => sample(x),
        4 => vmap(sample, x),
        _ => Err(invalid("expected a rank-3 image or rank-4 batch")),
    }
}

// A parameter with its sample rank is shared. An extra leading axis maps
// together with the images, and vmap checks that both batch sizes agree.
fn map_parameter(
    x: &Tensor,
    parameter: &Tensor,
    sample_rank: usize,
    sample: impl FnOnce(&Tensor, &Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    if x.rank() == 4 && parameter.rank() == sample_rank + 1 {
        vmap(
            |(image, p)| sample(image, p),
            &(x.clone(), parameter.clone()),
        )
    } else {
        map_image(x, |image| sample(image, parameter))
    }
}

fn sample_layout(x: &Tensor, from: ImageAxisOrder, to: ImageAxisOrder) -> Result<Tensor> {
    match (from, to) {
        (Hwc, Chw) => x.permute(&[2, 0, 1]),
        (Chw, Hwc) => x.permute(&[1, 2, 0]),
        _ => Ok(x.clone()),
    }
}

/// Change channel order while keeping any leading batch axis.
pub fn layout(x: &Tensor, from: ImageAxisOrder, to: ImageAxisOrder) -> Result<Tensor> {
    map_image(x, |image| sample_layout(image, from, to))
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
    if size.contains(&0) {
        return Err(invalid("crop dimensions must be positive"));
    }
    map_parameter(x, origins, 1, |image, origin| {
        let mut image = sample_layout(image, order, Hwc)?;
        if padding != 0 {
            image = image
                .pad_with_zeros(0, padding, padding)?
                .pad_with_zeros(1, padding, padding)?;
        }
        sample_layout(&image.dynamic_slice(origin, &size)?, Hwc, order)
    })
}

/// Reverse one spatial axis, optionally selecting images with a U8 scalar or [B] mask.
pub fn flip(
    x: &Tensor,
    direction: FlipDirection,
    mask: Option<&Tensor>,
    order: ImageAxisOrder,
) -> Result<Tensor> {
    let axis =
        usize::from(order == Chw) + usize::from(matches!(direction, FlipDirection::Horizontal));
    let reverse = |image: &Tensor| image.flip(&[axis]);
    match mask {
        None => map_image(x, reverse),
        Some(mask) => map_parameter(x, mask, 0, |image, flag| {
            if flag.dtype() != DType::U8 || flag.rank() != 0 {
                return Err(invalid(
                    "flip mask must be a uint8 scalar or [batch] vector",
                ));
            }
            flag.where_cond(&reverse(image)?, image)
        }),
    }
}

/// Convert byte images to channel-first F32 in [0,1]. F32 input keeps its scale.
pub fn to_tensor(x: &Tensor, order: ImageAxisOrder) -> Result<Tensor> {
    map_image(x, |image| {
        let y = sample_layout(image, order, Chw)?;
        to_float(&y)
    })
}

pub(crate) fn to_float(y: &Tensor) -> Result<Tensor> {
    match y.dtype() {
        DType::U8 => y.to_dtype(DType::F32)?.div_scalar(255f32),
        DType::F32 => Ok(y.clone()),
        _ => Err(invalid("to_tensor expects uint8 or float32")),
    }
}

/// Normalize U8 with the same affine coefficients as the direct Host kernel.
/// For F32, subtract the mean and divide by the standard deviation.
pub fn normalize(x: &Tensor, config: &NormalizeConfig, order: ImageAxisOrder) -> Result<Tensor> {
    map_image(x, |image| {
        let axis = if order == Hwc { 2 } else { 0 };
        config
            .validate()
            .and_then(|_| config.validate_channel_count(image.dims()[axis]))
            .map_err(|e| Error::KernelArgument(e.to_string()))?;
        let constant = |v: &[f32]| {
            let mut dims = [1; 3];
            dims[axis] = v.len();
            Tensor::from_slice(v, dims, image.device())
        };
        match image.dtype() {
            DType::U8 => {
                let (scale, bias) = affine_params(&config.mean, &config.std, config.mean.len());
                image
                    .to_dtype(DType::F32)?
                    .broadcast_mul(&constant(&scale)?)?
                    .broadcast_add(&constant(&bias)?)
            }
            DType::F32 => image
                .broadcast_sub(&constant(&config.mean)?)?
                .broadcast_div(&constant(&config.std)?),
            _ => Err(invalid("normalize expects uint8 or float32")),
        }
    })
}

fn check_stream(x: &Tensor, state: &Tensor) -> Result<()> {
    if !matches!(x.rank(), 3 | 4) {
        return Err(invalid("expected a rank-3 image or rank-4 batch"));
    }
    if state.dtype() != DType::I64
        || !(state.rank() == 0 || (x.rank() == 4 && state.dims() == &x.dims()[..1]))
    {
        return Err(invalid(
            "expected a scalar i64 state or one i64 state per image",
        ));
    }
    if x.device() != state.device() {
        return Err(invalid("image and RNG state must be on the same device"));
    }
    Ok(())
}

/// Draw a [top, left] window in the symmetrically zero-padded image.
/// Size is [height, width]. A scalar state shares one window across a batch.
/// A vector of states selects independent windows and returns one next state per image.
pub fn random_crop(
    x: &Tensor,
    state: &Tensor,
    size: [usize; 2],
    padding: usize,
    order: ImageAxisOrder,
) -> Result<(Tensor, Tensor)> {
    check_stream(x, state)?;
    if size.contains(&0) {
        return Err(invalid("crop dimensions must be positive"));
    }
    let start = x.rank() - 3 + usize::from(order == Chw);
    let extent = |axis: usize| -> Result<i128> {
        let padded = x.dims()[start + axis]
            .checked_add(padding)
            .and_then(|v| v.checked_add(padding))
            .filter(|&v| v <= i64::MAX as usize)
            .ok_or(Error::RangeOverflow)?;
        let last = padded
            .checked_sub(size[axis])
            .ok_or(invalid("crop exceeds padded image"))?;
        Ok(last as i128 + 1)
    };
    let (h, w) = (extent(0)?, extent(1)?);
    // Match the Host generator's y/x order, including single-window draws.
    let (origins, next) = if h == w {
        state.rng_randint(0, h, [2], DType::I64)?
    } else {
        let (y, next) = state.rng_randint(0, h, [], DType::I64)?;
        let (x, next) = next.rng_randint(0, w, [], DType::I64)?;
        (Tensor::stack(&[&y, &x], state.rank())?, next)
    };
    Ok((crop(x, &origins, size, padding, order)?, next))
}

/// Flip horizontally with the same F64 draw as Generator::gen_bool.
/// A scalar state shares one decision across a batch. Probabilities zero
/// and one still advance each stream by one word.
pub fn random_horizontal_flip(
    x: &Tensor,
    state: &Tensor,
    probability: f64,
    order: ImageAxisOrder,
) -> Result<(Tensor, Tensor)> {
    check_stream(x, state)?;
    if !(0.0..=1.0).contains(&probability) {
        return Err(invalid("probability must be finite and in [0, 1]"));
    }
    let (u, next) = state.rng_rand([], DType::F64)?;
    let mask = u.lt_scalar(probability)?;
    Ok((
        flip(x, FlipDirection::Horizontal, Some(&mask), order)?,
        next,
    ))
}
