use std::ops::{AddAssign, Mul, Shr};
use std::str::FromStr;

use rivet_core::ExactOutput;

use crate::errors::{VisionResult, invalid_argument, invalid_shape};
use crate::sample::image::ImageSample;
use crate::transforms::with_rgb_pixels;

/// Interpolation policy owned by Rivet rather than the image backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InterpolationMode {
    Nearest,
    /// Pillow-compatible triangle filter with uint8 pass rounding.
    #[default]
    Bilinear,
    Bicubic,
    Lanczos3,
    Box,
    Hamming,
}

impl FromStr for InterpolationMode {
    type Err = crate::errors::VisionError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "box" => Ok(Self::Box),
            "hamming" => Ok(Self::Hamming),
            "nearest" => Ok(Self::Nearest),
            "bilinear" | "linear" => Ok(Self::Bilinear),
            "bicubic" | "cubic" => Ok(Self::Bicubic),
            "lanczos3" | "lanczos" => Ok(Self::Lanczos3),
            _ => Err(invalid_argument(format!(
                "unknown interpolation mode {value:?}; expected nearest, bilinear, bicubic, lanczos3, box, or hamming"
            ))),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResizeConfig {
    pub width: u32,
    pub height: u32,
    pub interpolation: InterpolationMode,
    /// When set, resize the shorter input edge to this length, preserving aspect ratio.
    pub short_edge: Option<u32>,
    /// Optional cap for the longer edge, as used by torchvision's scalar-size Resize.
    pub max_size: Option<u32>,
}

impl ResizeConfig {
    pub const fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            interpolation: InterpolationMode::Bilinear,
            short_edge: None,
            max_size: None,
        }
    }

    pub const fn with_interpolation(
        width: u32,
        height: u32,
        interpolation: InterpolationMode,
    ) -> Self {
        Self {
            width,
            height,
            interpolation,
            short_edge: None,
            max_size: None,
        }
    }

    pub const fn short_edge(
        size: u32,
        max_size: Option<u32>,
        interpolation: InterpolationMode,
    ) -> Self {
        Self {
            width: 0,
            height: 0,
            interpolation,
            short_edge: Some(size),
            max_size,
        }
    }

    pub fn validate(&self) -> VisionResult<()> {
        if self.short_edge.is_none() && (self.width == 0 || self.height == 0) {
            return Err(invalid_argument(
                "resize width and height must be greater than 0",
            ));
        }
        if self.short_edge == Some(0) || self.max_size == Some(0) {
            return Err(invalid_argument(
                "resize size and max_size must be greater than 0",
            ));
        }
        if let (Some(size), Some(maximum)) = (self.short_edge, self.max_size) {
            if maximum <= size {
                return Err(invalid_argument(
                    "resize max_size must be greater than the requested short edge",
                ));
            }
        }
        if self.short_edge.is_none() && self.max_size.is_some() {
            return Err(invalid_argument(
                "resize max_size is only supported with a scalar short-edge size",
            ));
        }
        Ok(())
    }

    pub(crate) fn output_dimensions(&self, width: u32, height: u32) -> VisionResult<(u32, u32)> {
        self.validate()?;
        if width == 0 || height == 0 {
            return Err(invalid_shape("resize requires a non-empty input image"));
        }
        let Some(size) = self.short_edge else {
            return Ok((self.width, self.height));
        };
        let (short, long, landscape) = if width <= height {
            (width, height, false)
        } else {
            (height, width, true)
        };
        let mut new_short = u64::from(size);
        let mut new_long = new_short * u64::from(long) / u64::from(short);
        if let Some(maximum) = self.max_size.map(u64::from) {
            if new_long > maximum {
                new_short = maximum * new_short / new_long;
                new_long = maximum;
            }
        }
        let (out_width, out_height) = if landscape {
            (new_long, new_short)
        } else {
            (new_short, new_long)
        };
        if out_width == 0 || out_height == 0 {
            return Err(invalid_shape("resize produced an empty output shape"));
        }
        Ok((
            u32::try_from(out_width).map_err(|_| invalid_shape("resized width exceeds u32"))?,
            u32::try_from(out_height).map_err(|_| invalid_shape("resized height exceeds u32"))?,
        ))
    }

    pub fn apply(&self, sample: ImageSample) -> VisionResult<ImageSample> {
        self.validate()?;
        let sample = sample.into_decoded()?;
        let image = with_rgb_pixels(&sample.image, "resize", |pixels, width, height| {
            let width_u32 = u32::try_from(width)
                .map_err(|_| invalid_shape("resize input width exceeds u32"))?;
            let height_u32 = u32::try_from(height)
                .map_err(|_| invalid_shape("resize input height exceeds u32"))?;
            let (target_width, target_height) = self.output_dimensions(width_u32, height_u32)?;
            resize_rgb(
                pixels,
                width,
                height,
                target_width,
                target_height,
                self.interpolation,
            )
        })?;
        Ok(ImageSample::Decoded(crate::sample::image::DecodedSample {
            image,
            label: sample.label,
        }))
    }
}

// Pillow Resample.c: separable RGB/u8 resampling with signed 22-bit
// coefficients. Each pass clips and rounds to u8 before the next pass.
const PRECISION: i64 = 1 << 22;
const VERTICAL_BLOCK: usize = 256;

fn clip_fixed(value: i64) -> u8 {
    ((value + (PRECISION >> 1)) >> 22).clamp(0, 255) as u8
}

fn filter(mode: InterpolationMode, x: f64) -> f64 {
    if mode == InterpolationMode::Box {
        return if x > -0.5 && x <= 0.5 { 1.0 } else { 0.0 };
    }
    let x = x.abs();
    match mode {
        InterpolationMode::Hamming if x == 0.0 => 1.0,
        InterpolationMode::Hamming if x < 1.0 => {
            let x = x * std::f64::consts::PI;
            x.sin() / x * (f64::from(0.54f32) + f64::from(0.46f32) * x.cos())
        }
        InterpolationMode::Bilinear => (1.0 - x).max(0.0),
        InterpolationMode::Bicubic if x < 1.0 => (1.5 * x - 2.5) * x * x + 1.0,
        InterpolationMode::Bicubic if x < 2.0 => (((x - 5.0) * x + 8.0) * x - 4.0) * -0.5,
        InterpolationMode::Lanczos3 if x < 3.0 => {
            let sinc = |x: f64| {
                if x == 0.0 {
                    1.0
                } else {
                    let x = x * std::f64::consts::PI;
                    x.sin() / x
                }
            };
            sinc(x) * sinc(x / 3.0)
        }
        _ => 0.0,
    }
}

struct Coefficients {
    start: usize,
    weights: Vec<i32>,
}

fn coefficients(input: usize, output: usize, mode: InterpolationMode) -> Vec<Coefficients> {
    let scale = input as f64 / output as f64;
    let filter_scale = scale.max(1.0);
    let support = filter_scale
        * match mode {
            InterpolationMode::Box => 0.5,
            InterpolationMode::Hamming | InterpolationMode::Bilinear => 1.0,
            InterpolationMode::Bicubic => 2.0,
            InterpolationMode::Lanczos3 => 3.0,
            InterpolationMode::Nearest => unreachable!(),
        };
    (0..output)
        .map(|index| {
            let center = (index as f64 + 0.5) * scale;
            let start = ((center - support + 0.5) as isize).max(0) as usize;
            let end = ((center + support + 0.5) as usize).min(input);
            let weights: Vec<f64> = (start..end)
                .map(|x| filter(mode, (x as f64 - center + 0.5) / filter_scale))
                .collect();
            let sum: f64 = weights.iter().sum();
            Coefficients {
                start,
                weights: weights
                    .into_iter()
                    .map(|w| {
                        let w = if sum != 0.0 { w / sum } else { w };
                        (w * PRECISION as f64).round() as i32
                    })
                    .collect(),
            }
        })
        .collect()
}

fn vertical_fits_i32(weights: &[i32]) -> bool {
    // Bound every partial sum, including the rounding bias and negative
    // lobes. Unusually wide filters keep the original i64 arithmetic.
    let limit = (i64::from(i32::MAX) - (PRECISION >> 1)) / 255;
    weights
        .iter()
        .try_fold(0_i64, |sum, &weight| {
            let sum = sum + i64::from(weight).abs();
            (sum <= limit).then_some(sum)
        })
        .is_some()
}

#[inline]
fn accumulate_vertical<T>(sums: &mut [T], values: &[u8], weight: T)
where
    T: Copy + From<u8> + AddAssign + Mul<Output = T>,
{
    for (sum, &value) in sums.iter_mut().zip(values) {
        *sum += T::from(value) * weight;
    }
}

fn write_vertical_row<T>(
    pixels: &[u8],
    row_bytes: usize,
    coeff: &Coefficients,
    out: &mut ExactOutput<u8>,
    accumulate: impl Fn(&mut [T], &[u8], T),
) -> rivet_core::Result<()>
where
    T: Copy + From<u8> + From<i32> + Into<i64> + AddAssign + Mul<Output = T> + Shr<u32, Output = T>,
{
    let bias = T::from((PRECISION >> 1) as i32);
    let mut sums = [bias; VERTICAL_BLOCK];
    for start in (0..row_bytes).step_by(VERTICAL_BLOCK) {
        let len = VERTICAL_BLOCK.min(row_bytes - start);
        let block = &mut sums[..len];
        block.fill(bias);
        for (row, &weight) in coeff.weights.iter().enumerate() {
            let offset = (coeff.start + row) * row_bytes + start;
            accumulate(block, &pixels[offset..offset + len], T::from(weight));
        }
        out.extend_exact(
            block
                .iter()
                .map(|&sum| (sum >> 22).into().clamp(0, 255) as u8),
        )?;
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_vertical_avx2(sums: &mut [i32], values: &[u8], weight: i32) {
    use std::arch::x86_64::*;
    let len = sums.len().min(values.len());
    let vector_len = len / 8 * 8;
    let weights = _mm256_set1_epi32(weight);
    for index in (0..vector_len).step_by(8) {
        // SAFETY: each iteration covers eight bytes and eight i32 values.
        // The load and store intrinsics allow unaligned pointers.
        unsafe {
            let source = values.as_ptr().add(index).cast::<__m128i>();
            let target = sums.as_mut_ptr().add(index).cast::<__m256i>();
            let samples = _mm256_cvtepu8_epi32(_mm_loadl_epi64(source));
            let products = _mm256_mullo_epi32(samples, weights);
            _mm256_storeu_si256(
                target,
                _mm256_add_epi32(_mm256_loadu_si256(target), products),
            );
        }
    }
    accumulate_vertical(&mut sums[vector_len..], &values[vector_len..], weight);
}

pub(crate) fn resize_rgb(
    source: &[u8],
    iw: usize,
    ih: usize,
    width: u32,
    height: u32,
    mode: InterpolationMode,
) -> VisionResult<rivet_core::Tensor> {
    use rivet_core::{Device, Tensor};
    if width == 0 || height == 0 {
        return Err(invalid_argument(
            "resize width and height must be greater than 0",
        ));
    }
    let (ow, oh) = (width as usize, height as usize);
    if iw == 0 || ih == 0 {
        return Err(invalid_argument("resize requires a non-empty input image"));
    }
    if mode == InterpolationMode::Nearest {
        // Pillow's affine nearest path increments coordinates instead of
        // multiplying for each pixel (observable at exact half-pixel ties).
        let scale_x = iw as f64 / ow as f64;
        let mut position = scale_x * 0.5;
        let xs: Vec<usize> = (0..ow)
            .map(|_| {
                let x = (position as usize).min(iw - 1);
                position += scale_x;
                x
            })
            .collect();
        return Ok(Tensor::from_exact_writer::<u8, _, _>(
            [oh, ow, 3],
            &Device::Host,
            |out| {
                let scale_y = ih as f64 / oh as f64;
                let mut position = scale_y * 0.5;
                for _ in 0..oh {
                    let y = (position as usize).min(ih - 1);
                    position += scale_y;
                    for &x in &xs {
                        let offset = (y * iw + x) * 3;
                        out.write_next(source[offset])?;
                        out.write_next(source[offset + 1])?;
                        out.write_next(source[offset + 2])?;
                    }
                }
                Ok(())
            },
        )?);
    }
    let horizontal = if iw != ow {
        let coeffs = coefficients(iw, ow, mode);
        Some(Tensor::from_exact_writer::<u8, _, _>(
            [ih, ow, 3],
            &Device::Host,
            |out| {
                for y in 0..ih {
                    for coeff in &coeffs {
                        let mut sums = [0i64; 3];
                        let start = (y * iw + coeff.start) * 3;
                        for (pixel, &weight) in source[start..start + coeff.weights.len() * 3]
                            .chunks_exact(3)
                            .zip(&coeff.weights)
                        {
                            sums[0] += i64::from(pixel[0]) * i64::from(weight);
                            sums[1] += i64::from(pixel[1]) * i64::from(weight);
                            sums[2] += i64::from(pixel[2]) * i64::from(weight);
                        }
                        out.write_next(clip_fixed(sums[0]))?;
                        out.write_next(clip_fixed(sums[1]))?;
                        out.write_next(clip_fixed(sums[2]))?;
                    }
                }
                Ok(())
            },
        )?)
    } else {
        None
    };
    if ih == oh {
        return match horizontal {
            Some(tensor) => Ok(tensor),
            None => Ok(Tensor::from_exact_iter(
                source.iter().copied(),
                [oh, ow, 3],
                &Device::Host,
            )?),
        };
    }
    let coeffs = coefficients(ih, oh, mode);
    // The horizontal result is the required u8 pass boundary, not a staging
    // Vec. Vertical output goes straight into the final aligned tensor.
    let row_bytes = ow
        .checked_mul(3)
        .ok_or(rivet_core::Error::ShapeElementCountOverflow)?;
    #[cfg(target_arch = "x86_64")]
    let avx2 = row_bytes >= 64 && std::arch::is_x86_feature_detected!("avx2");
    let vertical = |pixels: &[u8]| {
        Tensor::from_exact_writer::<u8, _, _>([oh, ow, 3], &Device::Host, |out| {
            for coeff in &coeffs {
                let offset = coeff.start * row_bytes;
                if coeff.weights.as_slice() == [PRECISION as i32] {
                    out.extend_from_slice(&pixels[offset..offset + row_bytes])?;
                    continue;
                }
                if row_bytes < 128
                    && let [first, second] = coeff.weights.as_slice()
                {
                    let (a, b) = (i64::from(*first), i64::from(*second));
                    let rows = &pixels[offset..offset + 2 * row_bytes];
                    let (first, second) = rows.split_at(row_bytes);
                    out.extend_exact(
                        first
                            .iter()
                            .zip(second)
                            .map(|(&x, &y)| clip_fixed(i64::from(x) * a + i64::from(y) * b)),
                    )?;
                    continue;
                }
                if vertical_fits_i32(&coeff.weights) {
                    #[cfg(target_arch = "x86_64")]
                    if avx2 {
                        write_vertical_row::<i32>(
                            pixels,
                            row_bytes,
                            coeff,
                            out,
                            |sums, values, weight| {
                                // SAFETY: runtime feature detection above; both input slices
                                // cover every vector read and write.
                                unsafe { accumulate_vertical_avx2(sums, values, weight) }
                            },
                        )?;
                        continue;
                    }
                    write_vertical_row::<i32>(pixels, row_bytes, coeff, out, accumulate_vertical)?;
                } else {
                    write_vertical_row::<i64>(pixels, row_bytes, coeff, out, accumulate_vertical)?;
                }
            }
            Ok(())
        })
    };
    match horizontal {
        Some(tensor) => Ok(tensor.with_host_storage(|storage, _| {
            let Ok(pixels) = storage.as_slice::<u8>() else {
                unreachable!()
            };
            vertical(pixels)
        })?),
        None => Ok(vertical(source)?),
    }
}

#[cfg(test)]
mod tests {
    use rivet_core::{DType, Device, Tensor};

    use crate::sample::image::{DecodedSample, ImageSample};
    use crate::transforms::spatial::resize::{
        Coefficients, InterpolationMode, PRECISION, ResizeConfig, coefficients, resize_rgb,
    };

    fn scalar_vertical(pixels: &[u8], row_bytes: usize, rows: &[Coefficients]) -> Vec<u8> {
        rows.iter()
            .flat_map(|coeff| {
                (0..row_bytes).map(move |byte| {
                    let sum: i64 = coeff
                        .weights
                        .iter()
                        .enumerate()
                        .map(|(row, &weight)| {
                            i64::from(pixels[(coeff.start + row) * row_bytes + byte])
                                * i64::from(weight)
                        })
                        .sum();
                    ((sum + (1 << 21)) >> 22).clamp(0, 255) as u8
                })
            })
            .collect()
    }

    #[test]
    fn vertical_resize_matches_scalar_for_strided_inputs_and_odd_sizes() {
        for mode in [
            InterpolationMode::Bilinear,
            InterpolationMode::Bicubic,
            InterpolationMode::Lanczos3,
            InterpolationMode::Box,
            InterpolationMode::Hamming,
        ] {
            for (iw, ih, ow, oh) in [
                (1, 1, 1, 17),
                (31, 17, 31, 35),
                (173, 33, 147, 17),
                (87, 321, 87, 5),
            ] {
                let base = Tensor::from_exact_iter(
                    (0..iw * ih * 3).map(|i| ((i * 61 ^ (i / 9)) % 256) as u8),
                    [iw, ih, 3],
                    &Device::Cpu,
                )
                .unwrap();
                let view = base.permute(&[1, 0, 2]).unwrap();
                let input = view.to_vec::<u8>().unwrap();
                let horizontal = resize_rgb(&input, iw, ih, ow as u32, ih as u32, mode)
                    .unwrap()
                    .to_vec::<u8>()
                    .unwrap();
                let expected = scalar_vertical(&horizontal, ow * 3, &coefficients(ih, oh, mode));
                let actual = ResizeConfig::with_interpolation(ow as u32, oh as u32, mode)
                    .apply(ImageSample::Decoded(DecodedSample {
                        image: view,
                        label: 42,
                    }))
                    .unwrap()
                    .into_decoded()
                    .unwrap();
                assert_eq!(actual.image.dims(), [oh, ow, 3]);
                assert_eq!(actual.label, 42);
                assert_eq!(
                    actual.image.to_vec::<u8>().unwrap(),
                    expected,
                    "{mode:?} {iw}x{ih} -> {ow}x{oh}"
                );
            }
        }
    }

    #[test]
    fn vertical_weight_bound_preserves_wide_signed_accumulation() {
        let coeff = Coefficients {
            start: 0,
            weights: vec![(3 * PRECISION) as i32, (-2 * PRECISION) as i32],
        };
        let pixels = [255, 200, 0, 255, 255, 200];
        assert!(!super::vertical_fits_i32(&coeff.weights));
        let expected = scalar_vertical(&pixels, 3, std::slice::from_ref(&coeff));
        let actual = Tensor::from_exact_writer([3], &Device::Cpu, |out| {
            super::write_vertical_row::<i64>(&pixels, 3, &coeff, out, super::accumulate_vertical)
        })
        .unwrap();
        assert_eq!(actual.to_vec::<u8>().unwrap(), expected);
    }

    #[test]
    fn resize_config_defaults_to_bilinear() {
        assert_eq!(
            ResizeConfig::new(32, 24).interpolation,
            InterpolationMode::Bilinear
        );
    }

    #[test]
    fn scalar_resize_caps_using_rounded_long_edge() {
        let image = Tensor::from_vec(vec![1u8; 3 * 4 * 3], [4, 3, 3], &Device::Cpu).unwrap();
        let out = ResizeConfig::short_edge(8, Some(9), InterpolationMode::Nearest)
            .apply(ImageSample::Decoded(DecodedSample { image, label: 0 }))
            .unwrap()
            .into_decoded()
            .unwrap();
        // torchvision first rounds 8 * 4 / 3 to 10, then caps to
        // (int(9 * 8 / 10), 9) = (7, 9).
        assert_eq!(out.image.dims(), &[9, 7, 3]);
    }

    #[test]
    fn scalar_resize_rejects_invalid_max_size() {
        assert!(
            ResizeConfig::short_edge(8, Some(8), InterpolationMode::Bilinear)
                .validate()
                .is_err()
        );
        let mut explicit = ResizeConfig::new(8, 10);
        explicit.max_size = Some(12);
        assert!(explicit.validate().is_err());
    }

    #[test]
    fn interpolation_mode_parsing_is_backend_independent() {
        assert_eq!(
            "nearest".parse::<InterpolationMode>().unwrap(),
            InterpolationMode::Nearest
        );
        assert_eq!(
            "linear".parse::<InterpolationMode>().unwrap(),
            InterpolationMode::Bilinear
        );
        assert_eq!(
            "CUBIC".parse::<InterpolationMode>().unwrap(),
            InterpolationMode::Bicubic
        );
        assert_eq!(
            "lanczos".parse::<InterpolationMode>().unwrap(),
            InterpolationMode::Lanczos3
        );
        assert!("unknown".parse::<InterpolationMode>().is_err());
    }

    #[test]
    fn resize_materializes_non_contiguous_hwc_input() {
        let base = Tensor::from_vec((0..18).collect::<Vec<u8>>(), [2, 3, 3], &Device::Cpu).unwrap();
        let input = base.permute(&[1, 0, 2]).unwrap();
        assert!(!input.is_contiguous());
        let output = ResizeConfig::with_interpolation(4, 2, InterpolationMode::Nearest)
            .apply(ImageSample::Decoded(DecodedSample {
                image: input.clone(),
                label: 0,
            }))
            .unwrap()
            .into_decoded()
            .unwrap();
        assert_eq!(output.image.dims(), [2, 4, 3]);
        assert_eq!(output.image.dtype(), DType::U8);
        assert!(!output.image.same_storage(&input));
    }

    #[test]
    fn resize_executes_each_interpolation_mode_at_the_backend_boundary() {
        let modes = [
            InterpolationMode::Nearest,
            InterpolationMode::Bilinear,
            InterpolationMode::Bicubic,
            InterpolationMode::Lanczos3,
        ];
        for mode in modes {
            let input = Tensor::from_vec(
                vec![
                    0u8, 1, 2, // top-left
                    10, 11, 12, // top-right
                    20, 21, 22, // bottom-left
                    30, 31, 32, // bottom-right
                ],
                [2, 2, 3],
                &Device::Cpu,
            )
            .unwrap();
            let output = ResizeConfig::with_interpolation(4, 4, mode)
                .apply(ImageSample::Decoded(DecodedSample {
                    image: input.clone(),
                    label: 7,
                }))
                .unwrap()
                .into_decoded()
                .unwrap();

            assert_eq!(output.image.dims(), [4, 4, 3]);
            assert_eq!(output.image.dtype(), DType::U8);
            assert_eq!(output.label, 7);
            assert!(!output.image.same_storage(&input));
            if mode == InterpolationMode::Nearest {
                let values = output.image.to_vec::<u8>().unwrap();
                assert_eq!(&values[..3], &[0, 1, 2]);
                assert_eq!(&values[45..48], &[30, 31, 32]);
            }
        }

        let input = Tensor::zeros([2, 2, 3], DType::F32, &Device::Cpu).unwrap();
        let err = ResizeConfig::new(4, 4)
            .apply(ImageSample::Decoded(DecodedSample {
                image: input,
                label: 0,
            }))
            .unwrap_err()
            .to_string();
        assert!(err.contains("requires uint8 HWC RGB"), "got: {err}");
    }
}
