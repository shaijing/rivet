use crate::errors::{VisionResult, invalid_argument};
use crate::sample::image::ImageSample;
use crate::transforms::with_rgb_pixels;

// Both filters validate nonempty HWC inputs before dispatch. Each task writes
// disjoint rows of the final aligned allocation. Random weights are sampled
// before dispatch and each pixel retains its original accumulation order.
fn filter_rows<T: rivet_core::TensorElement + Default>(
    input: &rivet_core::Tensor,
    taps: usize,
    write_row: impl Fn(usize, &mut [T]) + Sync,
) -> rivet_core::Result<rivet_core::Tensor> {
    use rayon::prelude::*;

    use rivet_core::{Storage, Tensor};

    let height = input.dims()[0];
    let row_stride = input.dims()[1] * input.dims()[2];
    let mut storage = T::into_buffer_iter(std::iter::repeat_n(T::default(), input.elem_count()))?;
    let output = storage.as_mut_slice::<T>()?;
    // Budget work in multiply-adds. Small images bypass Rayon entirely.
    const MIN_TASK: usize = 256 * 1024;
    let rows_per_task = MIN_TASK.div_ceil(row_stride.saturating_mul(taps));
    // A full sample worker pool already provides image-level parallelism.
    if height >= 2 * rows_per_task
        && rayon::current_num_threads() > crate::runtime::current_worker_count().max(1)
    {
        output
            .par_chunks_exact_mut(row_stride)
            .enumerate()
            .with_min_len(rows_per_task)
            .for_each(|(y, row)| write_row(y, row));
    } else {
        output
            .chunks_exact_mut(row_stride)
            .enumerate()
            .for_each(|(y, row)| write_row(y, row));
    }
    Tensor::from_storage(
        Storage::from_host(storage),
        input.shape(),
        &rivet_core::Device::Host,
    )
}

#[derive(Clone, Debug, PartialEq)]
pub struct AdvancedBlurConfig {
    pub kernel_range: (u32, u32),
    pub sigma_x_range: (f64, f64),
    pub sigma_y_range: (f64, f64),
    pub rotate_range: (f64, f64),
    pub beta_range: (f64, f64),
    pub noise_range: (f64, f64),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianBlurConfig {
    pub sigma: f32,
    /// Standard deviations in torchvision's (horizontal, vertical) order.
    pub axis_sigma: Option<[f32; 2]>,
    pub kernel_size: Option<u32>,
    /// Kernel dimensions in torchvision's (width, height) order.
    pub kernel_dimensions: Option<[u32; 2]>,
}

impl GaussianBlurConfig {
    pub const fn new(sigma: f32) -> Self {
        Self {
            sigma,
            axis_sigma: None,
            kernel_size: None,
            kernel_dimensions: None,
        }
    }

    pub const fn with_kernel_size(mut self, kernel_size: u32) -> Self {
        self.kernel_size = Some(kernel_size);
        self
    }

    pub const fn with_axis_sigmas(mut self, sigma: [f32; 2]) -> Self {
        self.axis_sigma = Some(sigma);
        self
    }

    pub const fn with_kernel_dimensions(mut self, dimensions: [u32; 2]) -> Self {
        self.kernel_dimensions = Some(dimensions);
        self
    }

    pub fn validate(&self) -> VisionResult<()> {
        if self.kernel_size.is_some_and(|k| k == 0 || k % 2 == 0)
            || self
                .kernel_dimensions
                .is_some_and(|ks| ks.iter().any(|k| *k == 0 || *k % 2 == 0))
        {
            return Err(invalid_argument(
                "gaussian_blur kernel size must be positive and odd",
            ));
        }
        let sigmas = self.axis_sigma.unwrap_or([self.sigma; 2]);
        if sigmas.iter().all(|s| s.is_finite() && *s >= 0.0) {
            Ok(())
        } else {
            Err(invalid_argument(
                "gaussian_blur sigma must be finite and non-negative",
            ))
        }
    }

    pub fn apply(&self, sample: ImageSample) -> VisionResult<ImageSample> {
        self.validate()?;
        let sample = sample.into_decoded()?;
        let image = with_rgb_pixels(&sample.image, "gaussian_blur", |pixels, width, height| {
            let sigmas = self.axis_sigma.unwrap_or([self.sigma; 2]);
            if sigmas == [0.0, 0.0] {
                return Ok(rivet_core::Tensor::from_exact_iter(
                    pixels.iter().copied(),
                    [height, width, 3],
                    sample.image.device(),
                )?);
            }
            let default_kernel = |sigma: f32| {
                ((3.0 * sigma).ceil() as usize)
                    .checked_mul(2)
                    .and_then(|size| size.checked_add(1))
                    .ok_or_else(|| invalid_argument("gaussian_blur kernel size overflows usize"))
            };
            let dimensions = self.kernel_dimensions.unwrap_or_else(|| {
                let size = self.kernel_size.unwrap_or(0);
                [size, size]
            });
            let kernel_x = if dimensions[0] > 0 {
                dimensions[0] as usize
            } else {
                default_kernel(sigmas[0])?
            };
            let kernel_y = if dimensions[1] > 0 {
                dimensions[1] as usize
            } else {
                default_kernel(sigmas[1])?
            };
            let radius_x = kernel_x / 2;
            let radius_y = kernel_y / 2;
            if radius_x >= width || radius_y >= height {
                return Err(invalid_argument(
                    "gaussian_blur reflection padding must be smaller than image dimensions",
                ));
            }
            let weights = |kernel: usize, sigma: f32| -> Vec<f32> {
                if sigma == 0.0 {
                    let mut w = vec![0.0; kernel];
                    w[kernel / 2] = 1.0;
                    return w;
                }
                let weights: Vec<f32> = (0..kernel)
                    .map(|i| {
                        let x = (i as f32 - (kernel / 2) as f32) / sigma;
                        (-0.5 * x * x).exp()
                    })
                    .collect();
                let total: f32 = weights.iter().sum();
                weights.into_iter().map(|w| w / total).collect()
            };
            let weights_x = weights(kernel_x, sigmas[0]);
            let weights_y = weights(kernel_y, sigmas[1]);
            let reflect = |i: isize, len: usize| {
                if i < 0 {
                    (-i) as usize
                } else if i >= len as isize {
                    2 * len - i as usize - 2
                } else {
                    i as usize
                }
            };
            let image = filter_rows::<u8>(
                &sample.image,
                kernel_x.saturating_mul(kernel_y),
                |y, row| {
                    for (x, pixel) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                        let mut sums = [0.0f32; 3];
                        for (ky, wy) in weights_y.iter().enumerate() {
                            let sy = reflect(y as isize + ky as isize - radius_y as isize, height);
                            for (kx, wx) in weights_x.iter().enumerate() {
                                let sx =
                                    reflect(x as isize + kx as isize - radius_x as isize, width);
                                let offset = (sy * width + sx) * 3;
                                let weight = wy * wx;
                                sums[0] += f32::from(pixels[offset]) * weight;
                                sums[1] += f32::from(pixels[offset + 1]) * weight;
                                sums[2] += f32::from(pixels[offset + 2]) * weight;
                            }
                        }
                        pixel[0] = sums[0].round_ties_even().clamp(0.0, 255.0) as u8;
                        pixel[1] = sums[1].round_ties_even().clamp(0.0, 255.0) as u8;
                        pixel[2] = sums[2].round_ties_even().clamp(0.0, 255.0) as u8;
                    }
                },
            )?;
            Ok(image)
        })?;
        Ok(ImageSample::Decoded(crate::sample::image::DecodedSample {
            image,
            label: sample.label,
        }))
    }
}

#[cfg(test)]
mod tests {
    use rivet_core::{DType, Device, Tensor};

    use crate::sample::image::{DecodedSample, ImageSample};
    use crate::transforms::filtering::blur::GaussianBlurConfig;

    #[test]
    fn gaussian_blur_materializes_and_preserves_shape_dtype() {
        let input = Tensor::from_vec(vec![127u8; 7 * 7 * 3], [7, 7, 3], &Device::Cpu).unwrap();
        let output = GaussianBlurConfig::new(1.0)
            .apply(ImageSample::Decoded(DecodedSample {
                image: input.clone(),
                label: 2,
            }))
            .unwrap()
            .into_decoded()
            .unwrap();
        assert_eq!(output.image.dims(), [7, 7, 3]);
        assert_eq!(output.image.dtype(), DType::U8);
        assert!(!output.image.same_storage(&input));
    }

    #[test]
    fn gaussian_blur_rejects_invalid_sigma() {
        assert!(GaussianBlurConfig::new(-1.0).validate().is_err());
        assert!(GaussianBlurConfig::new(f32::NAN).validate().is_err());
    }
}

pub(in crate::transforms) fn motion_blur(
    input: &rivet_core::Tensor,
    length: u32,
    angle: f64,
) -> VisionResult<rivet_core::Tensor> {
    let (dy, dx) = angle.to_radians().sin_cos();
    let radius = i64::from(length / 2);
    let taps = (-radius..=radius)
        .map(|i| {
            let i = i as f64;
            ((i * dy).round() as i64, (i * dx).round() as i64)
        })
        .collect::<Vec<_>>();
    convolve_uniform(input, "MotionBlur", &taps)
}

pub(in crate::transforms) fn defocus(
    input: &rivet_core::Tensor,
    radius: u32,
) -> VisionResult<rivet_core::Tensor> {
    let radius = i64::from(radius);
    let taps = (-radius..=radius)
        .flat_map(|y| (-radius..=radius).map(move |x| (y, x)))
        .filter(|&(y, x)| y * y + x * x <= radius * radius)
        .collect::<Vec<_>>();
    convolve_uniform(input, "Defocus", &taps)
}

fn convolve_uniform(
    input: &rivet_core::Tensor,
    name: &str,
    taps: &[(i64, i64)],
) -> VisionResult<rivet_core::Tensor> {
    let count = taps.len() as u64;
    with_rgb_pixels(input, name, |pixels, width, height| {
        Ok(rivet_core::Tensor::from_exact_writer::<u8, _, _>(
            [height, width, 3],
            input.device(),
            |out| {
                for y in 0..height {
                    for x in 0..width {
                        let mut sums = [0u64; 3];
                        for &(dy, dx) in taps {
                            let sy = reflect101(y as i64 + dy, height);
                            let sx = reflect101(x as i64 + dx, width);
                            let offset = (sy * width + sx) * 3;
                            sums[0] += u64::from(pixels[offset]);
                            sums[1] += u64::from(pixels[offset + 1]);
                            sums[2] += u64::from(pixels[offset + 2]);
                        }
                        for sum in sums {
                            out.write_next(((sum + count / 2) / count) as u8)?;
                        }
                    }
                }
                Ok(())
            },
        )?)
    })
}

pub(in crate::transforms) fn unsharp_mask(
    sample: crate::sample::image::DecodedSample,
    sigma: f32,
    amount: f32,
    threshold: u8,
) -> VisionResult<rivet_core::Tensor> {
    let input = &sample.image;
    let [height, width, _] = *input.dims() else {
        return Err(invalid_argument("UnsharpMask requires a rank-3 image"));
    };
    if amount == 0.0 {
        return Ok(input.clone());
    }
    // Bound the radius for the existing reflect-padding Gaussian kernel.
    let radius = |len: usize| {
        ((3.0 * sigma).ceil() as u32).min((len.saturating_sub(1) as u32).min(u32::MAX / 2))
    };
    let blurred = GaussianBlurConfig::new(sigma)
        .with_kernel_dimensions([2 * radius(width) + 1, 2 * radius(height) + 1])
        .apply(ImageSample::Decoded(sample.clone()))?
        .into_decoded()?;
    with_rgb_pixels(input, "UnsharpMask", |pixels, _, _| {
        with_rgb_pixels(&blurred.image, "UnsharpMask", |smooth, _, _| {
            Ok(rivet_core::Tensor::from_exact_iter(
                pixels.iter().zip(smooth).map(|(&pixel, &blurred)| {
                    let detail = i16::from(pixel) - i16::from(blurred);
                    if detail.unsigned_abs() > u16::from(threshold) {
                        (f32::from(pixel) + amount * f32::from(detail))
                            .round()
                            .clamp(0.0, 255.0) as u8
                    } else {
                        pixel
                    }
                }),
                input.dims(),
                input.device(),
            )?)
        })
    })
}

pub(in crate::transforms) fn median_blur_3x3(
    input: &rivet_core::Tensor,
) -> VisionResult<rivet_core::Tensor> {
    use rivet_core::{DType, Tensor};

    let [height, width, channels] = *input.dims() else {
        return Err(invalid_argument("MedianBlur expects a rank-3 HWC image"));
    };
    if height == 0 || width == 0 || !matches!(channels, 1 | 3) || input.dtype() != DType::U8 {
        return Err(invalid_argument(
            "MedianBlur requires nonempty uint8 HWC grayscale or RGB input",
        ));
    }
    let input = input.contiguous()?;
    Ok(input.with_host_storage(|storage, layout| {
        let Ok(values) = storage.as_slice::<u8>() else {
            unreachable!()
        };
        let pixels = crate::transforms::contiguous_values(values, layout)?;
        let stride = width * channels;
        Tensor::from_exact_writer(input.dims(), input.device(), |out| {
            for y in 0..height {
                let rows = [y.saturating_sub(1), y, (y + 1).min(height - 1)].map(|y| y * stride);
                for x in 0..width {
                    let cols =
                        [x.saturating_sub(1), x, (x + 1).min(width - 1)].map(|x| x * channels);
                    for c in 0..channels {
                        let [a, b, d] = rows.map(|row| row + c);
                        let [l, m, r] = cols;
                        let mut window = [
                            pixels[a + l],
                            pixels[a + m],
                            pixels[a + r],
                            pixels[b + l],
                            pixels[b + m],
                            pixels[b + r],
                            pixels[d + l],
                            pixels[d + m],
                            pixels[d + r],
                        ];
                        let (_, median, _) = window.select_nth_unstable(4);
                        out.write_next(*median)?;
                    }
                }
            }
            Ok(())
        })
    })?)
}

pub(in crate::transforms) fn reflect101(index: i64, len: usize) -> usize {
    let len = len as i64;
    if (0..len).contains(&index) {
        return index as usize;
    }
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len - 1);
    let index = index.rem_euclid(period);
    index.min(period - index) as usize
}

pub(in crate::transforms) fn box_blur(
    input: &rivet_core::Tensor,
    size: usize,
) -> VisionResult<rivet_core::Tensor> {
    let shape = convolution_shape(input, "Blur")?;
    if !(1..=127).contains(&size) || size.is_multiple_of(2) {
        return Err(invalid_argument(
            "Blur requires an odd kernel size up to 127",
        ));
    }
    let input = input.contiguous()?;
    let area = size * size;
    let output = input.with_host_storage(|storage, layout| match storage.dtype() {
        rivet_core::DType::U8 => {
            let values = storage.as_slice::<u8>()?;
            let pixels = crate::transforms::contiguous_values(values, layout)?;
            let area = area as u32;
            // An odd window area cannot produce a half-integer tie.
            sliding_box(&input, pixels, shape, size, |sum: u32| {
                ((sum + area / 2) / area) as u8
            })
            .map(Some)
        }
        rivet_core::DType::F32 => {
            let values = storage.as_slice::<f32>()?;
            let pixels = crate::transforms::contiguous_values(values, layout)?;
            if !box_sums_are_exact(pixels, area) {
                return Ok(None);
            }
            sliding_box(&input, pixels, shape, size, |sum: f64| {
                (sum / area as f64) as f32
            })
            .map(Some)
        }
        _ => unreachable!(),
    })?;
    if let Some(output) = output {
        return Ok(output);
    }
    // Preserve window-local NaN/Inf behavior and avoid cancellation drift
    // when finite input spans too many binary exponents for exact f64 sums.
    let weights = vec![1.0 / area as f64; area];
    convolve_square(
        &input,
        "Blur",
        size,
        &weights,
        crate::transforms::PaddingMode::Reflect,
    )
}

fn box_sums_are_exact(pixels: &[f32], area: usize) -> bool {
    let mut min_exponent = 255u32;
    let mut max_exponent = 0u32;
    for &value in pixels {
        let bits = value.to_bits() & 0x7fff_ffff;
        if bits == 0 {
            continue;
        }
        let exponent = bits >> 23;
        if exponent == 255 {
            return false;
        }
        // A subnormal has the same least-significant unit as exponent 1.
        let exponent = exponent.max(1);
        min_exponent = min_exponent.min(exponent);
        max_exponent = max_exponent.max(exponent);
    }
    // In a common binary unit, a sum needs the f32 significand, the
    // exponent spread, and enough extra bits for all window terms.
    let growth = usize::BITS - (area - 1).leading_zeros();
    max_exponent.saturating_sub(min_exponent) + 24 + growth <= 53
}

struct ReflectWindow {
    initial: Vec<(usize, u32)>,
    steps: Vec<(usize, usize)>,
}

impl ReflectWindow {
    fn new(length: usize, stride: usize, size: usize) -> Self {
        let radius = (size / 2) as i64;
        let offset = |index| reflect101(index, length) * stride;
        // The window at zero is symmetric. Count full reflect-101 periods
        // instead of scanning a kernel larger than the image dimension.
        let initial = if length == 1 {
            vec![(0, size as u32)]
        } else if (radius as usize) < length {
            std::iter::once((0, 1))
                .chain((1..=radius as usize).map(|index| (index * stride, 2)))
                .collect()
        } else {
            let last = length - 1;
            let period = 2 * last;
            let (cycles, tail) = (radius as usize / period, radius as usize % period);
            (0..length)
                .filter_map(|index| {
                    let interior = index > 0 && index < last;
                    let positive = cycles * (1 + usize::from(interior))
                        + usize::from(index > 0 && index <= tail)
                        + usize::from(interior && period - index <= tail);
                    let count = 2 * positive + usize::from(index == 0);
                    (count != 0).then_some((index * stride, count as u32))
                })
                .collect()
        };
        let steps = (0..length as i64 - 1)
            .map(|center| (offset(center - radius), offset(center + radius + 1)))
            .collect();
        Self { initial, steps }
    }
}

fn sliding_box<T, Sum>(
    input: &rivet_core::Tensor,
    pixels: &[T],
    [height, width, channels]: [usize; 3],
    size: usize,
    finish: impl Fn(Sum) -> T,
) -> rivet_core::Result<rivet_core::Tensor>
where
    T: rivet_core::TensorElement,
    Sum: rivet_core::TensorElement
        + Default
        + From<T>
        + From<u32>
        + std::ops::AddAssign
        + std::ops::SubAssign
        + std::ops::Mul<Output = Sum>,
{
    use rivet_core::Tensor;
    let row_len = width * channels;
    let horizontal_window = ReflectWindow::new(width, channels, size);
    let vertical_window = ReflectWindow::new(height, row_len, size);
    // Persist only the unrounded horizontal sums. Each pass uses a reusable
    // window accumulator and writes directly to aligned Tensor storage.
    let horizontal = Tensor::from_exact_writer(input.shape(), input.device(), |out| {
        let mut sums = vec![Sum::default(); channels];
        for row in pixels.chunks_exact(row_len) {
            sums.fill(Sum::default());
            for &(offset, count) in &horizontal_window.initial {
                let count = Sum::from(count);
                for (sum, &value) in sums.iter_mut().zip(&row[offset..offset + channels]) {
                    *sum += Sum::from(value) * count;
                }
            }
            out.extend_from_slice(&sums)?;
            for &(leave, enter) in &horizontal_window.steps {
                if leave != enter {
                    for ((sum, &old), &new) in sums
                        .iter_mut()
                        .zip(&row[leave..leave + channels])
                        .zip(&row[enter..enter + channels])
                    {
                        *sum -= Sum::from(old);
                        *sum += Sum::from(new);
                    }
                }
                out.extend_from_slice(&sums)?;
            }
        }
        Ok(())
    })?;
    horizontal.with_host_storage(|storage, layout| {
        let values = storage.as_slice::<Sum>()?;
        let values = crate::transforms::contiguous_values(values, layout)?;
        let mut sums = vec![Sum::default(); row_len];
        for &(offset, count) in &vertical_window.initial {
            let count = Sum::from(count);
            for (sum, &value) in sums.iter_mut().zip(&values[offset..offset + row_len]) {
                *sum += value * count;
            }
        }
        Tensor::from_exact_writer(input.shape(), input.device(), |out| {
            out.extend_exact(sums.iter().copied().map(&finish))?;
            for &(leave, enter) in &vertical_window.steps {
                if leave != enter {
                    for ((sum, &old), &new) in sums
                        .iter_mut()
                        .zip(&values[leave..leave + row_len])
                        .zip(&values[enter..enter + row_len])
                    {
                        *sum -= old;
                        *sum += new;
                    }
                }
                out.extend_exact(sums.iter().copied().map(&finish))?;
            }
            Ok(())
        })
    })
}

#[cfg(test)]
mod box_tests {
    use rivet_core::{Device, Tensor};

    use crate::transforms::filtering::blur::*;

    fn direct(input: &Tensor, size: usize) -> Tensor {
        let area = size * size;
        convolve_square(
            input,
            "Blur",
            size,
            &vec![1.0 / area as f64; area],
            crate::transforms::PaddingMode::Reflect,
        )
        .unwrap()
    }

    #[test]
    fn box_blur_matches_direct_integer_rounding_and_reflected_edges() {
        for shape in [[1, 1, 1], [1, 9, 3], [7, 1, 4], [7, 9, 3]] {
            let base = Tensor::from_exact_iter(
                (0..shape.into_iter().product::<usize>()).map(|i| ((i * 37) ^ (i / 13)) as u8),
                shape,
                &Device::Cpu,
            )
            .unwrap();
            let view = base.transpose(0, 1).unwrap();
            for input in [&base, &view] {
                for size in [3, 5, 31, 127] {
                    let actual = box_blur(input, size).unwrap().to_vec::<u8>().unwrap();
                    let expected = direct(input, size).to_vec::<u8>().unwrap();
                    assert_eq!(actual, expected, "shape {:?}, kernel {size}", input.dims());
                }
            }
        }

        for (sum, rounded) in [(4u8, 0), (5, 1)] {
            let input = Tensor::from_slice(&[0, 0, 0, 0, sum, 0, 0, 0, 0], [3, 3, 1], &Device::Cpu)
                .unwrap();
            assert_eq!(
                box_blur(&input, 3).unwrap().to_vec::<u8>().unwrap()[4],
                rounded
            );
        }
    }

    #[test]
    fn box_blur_matches_direct_float_and_preserves_extreme_windows() {
        let values: Vec<_> = (0..7 * 9 * 3)
            .map(|i| ((i as f32 * 17.0) % 253.0 - 100.0) / 255.0)
            .collect();
        let input = Tensor::from_slice(&values, [7, 9, 3], &Device::Cpu)
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        assert!(box_sums_are_exact(&values, 31 * 31));
        for size in [3, 9, 31] {
            let actual = box_blur(&input, size).unwrap().to_vec::<f32>().unwrap();
            let expected = direct(&input, size).to_vec::<f32>().unwrap();
            for (a, b) in actual.into_iter().zip(expected) {
                assert!((a - b).abs() < 1e-7, "kernel {size}: {a} != {b}");
            }
        }

        for special in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e30] {
            let mut values = vec![1f32; 15];
            values[0] = special;
            assert!(!box_sums_are_exact(&values, 9));
            let input = Tensor::from_slice(&values, [3, 5, 1], &Device::Cpu).unwrap();
            let actual = box_blur(&input, 3).unwrap().to_vec::<f32>().unwrap();
            let expected = direct(&input, 3).to_vec::<f32>().unwrap();
            for (a, b) in actual.into_iter().zip(expected) {
                assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
            }
        }
    }
}

fn convolution_shape(input: &rivet_core::Tensor, name: &str) -> VisionResult<[usize; 3]> {
    use rivet_core::DType;
    let [height, width, channels] = *input.dims() else {
        return Err(invalid_argument(format!("{name} expects rank-3 HWC input")));
    };
    if height == 0
        || width == 0
        || channels == 0
        || !matches!(input.dtype(), DType::U8 | DType::F32)
    {
        return Err(invalid_argument(format!(
            "{name} requires nonempty uint8 or float32 HWC input"
        )));
    }
    Ok([height, width, channels])
}

fn convolve_square(
    input: &rivet_core::Tensor,
    name: &str,
    size: usize,
    weights: &[f64],
    padding: crate::transforms::PaddingMode,
) -> VisionResult<rivet_core::Tensor> {
    let [height, width, channels] = convolution_shape(input, name)?;
    let coordinate = |i: i64, length: usize| {
        use crate::transforms::PaddingMode::*;
        let len = length as i64;
        match padding {
            Reflect => Some(reflect101(i, length)),
            Edge => Some(i.clamp(0, len - 1) as usize),
            Symmetric => {
                let index = i.rem_euclid(2 * len);
                Some(index.min(2 * len - 1 - index) as usize)
            }
            Constant => (0..len).contains(&i).then_some(i as usize),
        }
    };
    let axis_offsets = |length, stride| {
        let radius = (size / 2) as i64;
        (0..length)
            .flat_map(|i| {
                (-radius..=radius)
                    .map(move |d| coordinate(i as i64 + d, length).map(|offset| offset * stride))
            })
            .collect::<Vec<_>>()
    };
    let rows = axis_offsets(height, width * channels);
    let cols = axis_offsets(width, channels);
    let input = input.contiguous()?;
    Ok(
        input.with_host_storage(|storage, layout| match storage.dtype() {
            rivet_core::DType::U8 => write_square(
                &input,
                crate::transforms::contiguous_values(storage.as_slice::<u8>()?, layout)?,
                &rows,
                &cols,
                channels,
                size,
                weights,
                |sum| sum.round().clamp(0.0, 255.0) as u8,
            ),
            rivet_core::DType::F32 => write_square(
                &input,
                crate::transforms::contiguous_values(storage.as_slice::<f32>()?, layout)?,
                &rows,
                &cols,
                channels,
                size,
                weights,
                |sum| {
                    if matches!(
                        name,
                        "StochasticConvolution" | "Emboss" | "Enhance" | "RingingOvershoot"
                    ) {
                        sum.clamp(0.0, 1.0) as f32
                    } else {
                        sum as f32
                    }
                },
            ),
            _ => unreachable!(),
        })?,
    )
}

const CONVOLUTION_BLOCK: usize = 128;

struct SquareKernel<'a> {
    size: usize,
    channels: usize,
    channel_stride: usize,
    weights: &'a [f64],
}

impl SquareKernel<'_> {
    fn write_edge<T: rivet_core::TensorElement + Into<f64>>(
        &self,
        out: &mut [T],
        pixels: &[T],
        ys: &[Option<usize>],
        cols: &[Option<usize>],
        finish: &impl Fn(f64) -> T,
    ) {
        let area = self.size * self.size;
        for (pixel, xs) in out
            .chunks_exact_mut(self.channels)
            .zip(cols.chunks_exact(self.size))
        {
            for (channel, dst) in pixel.iter_mut().enumerate() {
                let mut sum = 0.0;
                let start = channel * self.channel_stride;
                for (&y, weights) in ys
                    .iter()
                    .zip(self.weights[start..start + area].chunks_exact(self.size))
                {
                    if let Some(y) = y {
                        for (&x, &weight) in xs.iter().zip(weights) {
                            if let Some(x) = x {
                                sum += pixels[y + x + channel].into() * weight;
                            }
                        }
                    }
                }
                *dst = finish(sum);
            }
        }
    }

    fn write_interior<T: rivet_core::TensorElement + Into<f64>>(
        &self,
        out: &mut [T],
        pixels: &[T],
        row_stride: usize,
        finish: &impl Fn(f64) -> T,
    ) {
        let block_len = CONVOLUTION_BLOCK / self.channels * self.channels;
        let area = self.size * self.size;
        let mut sums = [0.0; CONVOLUTION_BLOCK];
        for (block, dst) in out.chunks_mut(block_len).enumerate() {
            let start = block * block_len;
            let sums = &mut sums[..dst.len()];
            sums.fill(0.0);
            // Visit taps in the same order as the edge kernel. Each tap
            // loads a contiguous span of input pixels for the output block.
            for (ky, weights) in self.weights[..area].chunks_exact(self.size).enumerate() {
                let row = ky * row_stride + start;
                for (kx, &weight) in weights.iter().enumerate() {
                    let offset = row + kx * self.channels;
                    let values = &pixels[offset..offset + sums.len()];
                    if self.channel_stride == 0 {
                        for (sum, &value) in sums.iter_mut().zip(values) {
                            *sum += value.into() * weight;
                        }
                    } else {
                        self.accumulate_channels(sums, values, ky * self.size + kx);
                    }
                }
            }
            for (value, &sum) in dst.iter_mut().zip(sums.iter()) {
                *value = finish(sum);
            }
        }
    }

    #[inline]
    fn accumulate_channels<T: Copy + Into<f64>>(&self, sums: &mut [f64], values: &[T], tap: usize) {
        let weights = &self.weights[tap..];
        if self.channels == 3 {
            let (red, green, blue) = (
                weights[0],
                weights[self.channel_stride],
                weights[2 * self.channel_stride],
            );
            for (sum, &[r, g, b]) in sums
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(values.as_chunks::<3>().0)
            {
                sum[0] += r.into() * red;
                sum[1] += g.into() * green;
                sum[2] += b.into() * blue;
            }
        } else {
            for (sums, values) in sums
                .chunks_exact_mut(self.channels)
                .zip(values.chunks_exact(self.channels))
            {
                for ((sum, &value), &weight) in sums
                    .iter_mut()
                    .zip(values)
                    .zip(weights.iter().step_by(self.channel_stride))
                {
                    *sum += value.into() * weight;
                }
            }
        }
    }
}

fn write_square<T: rivet_core::TensorElement + Into<f64> + Default>(
    input: &rivet_core::Tensor,
    pixels: &[T],
    rows: &[Option<usize>],
    cols: &[Option<usize>],
    channels: usize,
    size: usize,
    weights: &[f64],
    finish: impl Fn(f64) -> T + Sync,
) -> rivet_core::Result<rivet_core::Tensor> {
    let area = size * size;
    let kernel = SquareKernel {
        size,
        channels,
        channel_stride: if weights.len() == area { 0 } else { area },
        weights,
    };
    let height = input.dims()[0];
    let width = input.dims()[1];
    let row_stride = width * channels;
    let radius = size / 2;
    let has_interior = height >= size && width >= size && channels <= CONVOLUTION_BLOCK;
    filter_rows(input, area, |y, dst| {
        let ys = &rows[y * size..(y + 1) * size];
        if has_interior && (radius..height - radius).contains(&y) {
            let interior_end = width - radius;
            let (left, rest) = dst.split_at_mut(radius * channels);
            let (center, right) = rest.split_at_mut((interior_end - radius) * channels);
            kernel.write_edge(left, pixels, ys, &cols[..radius * size], &finish);
            kernel.write_interior(
                center,
                &pixels[(y - radius) * row_stride..],
                row_stride,
                &finish,
            );
            kernel.write_edge(right, pixels, ys, &cols[interior_end * size..], &finish);
        } else {
            kernel.write_edge(dst, pixels, ys, cols, &finish);
        }
    })
}

#[cfg(test)]
mod convolution_tests {
    use rivet_core::{Device, Tensor};

    use crate::transforms::PaddingMode;
    use crate::transforms::filtering::blur::*;

    #[test]
    fn parallel_filters_replay_serial_pixels_and_random_state() {
        use crate::sample::image::DecodedSample;
        let shape = [73, 81, 3];
        let image = Tensor::from_exact_iter(
            (0..73 * 81 * 3).map(|i| (i * 73) as u8),
            shape,
            &Device::Cpu,
        )
        .unwrap();
        let float = image
            .to_dtype(rivet_core::DType::F32)
            .unwrap()
            .div_scalar(255.0f32)
            .unwrap();
        let run = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let mut rng = rivet_core::Generator::new(91);
                    let gaussian = GaussianBlurConfig::new(1.5)
                        .with_kernel_dimensions([7, 9])
                        .apply(ImageSample::Decoded(DecodedSample {
                            image: image.clone(),
                            label: 0,
                        }))
                        .unwrap()
                        .into_decoded()
                        .unwrap()
                        .image;
                    let shared = stochastic_convolution(
                        &image,
                        7,
                        0.3,
                        false,
                        PaddingMode::Reflect,
                        &mut rng,
                    )
                    .unwrap();
                    let channel = stochastic_convolution(
                        &float,
                        7,
                        0.3,
                        true,
                        PaddingMode::Constant,
                        &mut rng,
                    )
                    .unwrap();
                    (
                        gaussian.to_vec::<u8>().unwrap(),
                        shared.to_vec::<u8>().unwrap(),
                        channel.to_vec::<f32>().unwrap(),
                        rng.state(),
                    )
                })
        };
        assert_eq!(run(1), run(4));
    }

    fn direct(
        pixels: &[f64],
        [height, width, channels]: [usize; 3],
        size: usize,
        weights: &[f64],
        padding: PaddingMode,
    ) -> Vec<f64> {
        let coord = |index: i64, len: usize| match padding {
            PaddingMode::Constant => usize::try_from(index).ok().filter(|&i| i < len),
            PaddingMode::Edge => Some(index.clamp(0, len as i64 - 1) as usize),
            PaddingMode::Reflect => Some(reflect101(index, len)),
            PaddingMode::Symmetric => {
                let period = 2 * len as i64;
                let index = index.rem_euclid(period);
                Some(index.min(period - index - 1) as usize)
            }
        };
        let radius = (size / 2) as i64;
        let area = size * size;
        let mut expected = Vec::new();
        for y in 0..height {
            for x in 0..width {
                for channel in 0..channels {
                    let kernel = if weights.len() == area {
                        0
                    } else {
                        channel * area
                    };
                    let mut sum = 0.0;
                    for ky in 0..size {
                        for kx in 0..size {
                            if let (Some(y), Some(x)) = (
                                coord(y as i64 + ky as i64 - radius, height),
                                coord(x as i64 + kx as i64 - radius, width),
                            ) {
                                sum += pixels[(y * width + x) * channels + channel]
                                    * weights[kernel + ky * size + kx];
                            }
                        }
                    }
                    expected.push(sum);
                }
            }
        }
        expected
    }

    #[test]
    fn square_convolution_matches_direct_for_edges_and_channel_weights() {
        for shape in [[1, 2, 1], [9, 51, 3], [11, 29, 5]] {
            let image = Tensor::from_exact_iter(
                (0..shape.into_iter().product::<usize>()).map(|index| (index * 73) as u8),
                shape,
                &Device::Cpu,
            )
            .unwrap();
            let strided = image.transpose(0, 1).unwrap();
            let float = Tensor::from_exact_iter(
                image
                    .to_vec::<u8>()
                    .unwrap()
                    .into_iter()
                    .map(|value| f32::from(value) / 255.0 - 0.5),
                shape,
                &Device::Cpu,
            )
            .unwrap();
            let strided_float = float.transpose(0, 1).unwrap();
            for (input, float) in [(&image, &float), (&strided, &strided_float)] {
                let dims: [usize; 3] = input.dims().try_into().unwrap();
                let values = input.to_vec::<u8>().unwrap();
                let u8_pixels: Vec<_> = values.iter().map(|&value| f64::from(value)).collect();
                let f64_pixels: Vec<_> = float
                    .to_vec::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(f64::from)
                    .collect();
                for size in [3, 7] {
                    for per_channel in [false, true] {
                        let count = size * size * if per_channel { dims[2] } else { 1 };
                        let weights: Vec<_> = (0..count)
                            .map(|index| ((index * 13 % 17) as f64 - 7.0) / 29.0)
                            .collect();
                        for padding in [
                            PaddingMode::Constant,
                            PaddingMode::Edge,
                            PaddingMode::Reflect,
                            PaddingMode::Symmetric,
                        ] {
                            let actual = convolve_square(input, "Blur", size, &weights, padding)
                                .unwrap()
                                .to_vec::<u8>()
                                .unwrap();
                            let expected: Vec<_> =
                                direct(&u8_pixels, dims, size, &weights, padding)
                                    .into_iter()
                                    .map(|value| value.round().clamp(0.0, 255.0) as u8)
                                    .collect();
                            assert_eq!(actual, expected, "{dims:?} k{size} {padding:?}");
                            let actual = convolve_square(
                                float,
                                "StochasticConvolution",
                                size,
                                &weights,
                                padding,
                            )
                            .unwrap()
                            .to_vec::<f32>()
                            .unwrap();
                            let expected: Vec<_> =
                                direct(&f64_pixels, dims, size, &weights, padding)
                                    .into_iter()
                                    .map(|value| value.clamp(0.0, 1.0) as f32)
                                    .collect();
                            assert_eq!(actual, expected, "{dims:?} k{size} {padding:?}");
                        }
                    }
                }
            }
        }
    }
}

pub(in crate::transforms) fn advanced_blur(
    input: &rivet_core::Tensor,
    size: usize,
    sigma: (f64, f64),
    angle: f64,
    beta: f64,
    noise: (f64, f64),
    rng: &mut rivet_core::Generator,
) -> VisionResult<rivet_core::Tensor> {
    let radius = (size / 2) as i32;
    let (sin, cos) = angle.to_radians().sin_cos();
    let mut weights = Vec::with_capacity(size * size);
    let noise_min = noise.0 / noise.1;
    for y in -radius..=radius {
        for x in -radius..=radius {
            let x = f64::from(x);
            let y = f64::from(y);
            let u = (cos * x + sin * y) / sigma.0;
            let v = (cos * y - sin * x) / sigma.1;
            let multiplier = noise_min + rng.next_f64() * (1.0 - noise_min);
            weights.push((-0.5 * (u * u + v * v).powf(beta)).exp() * multiplier);
        }
    }
    let sum: f64 = weights.iter().sum();
    if sum == 0.0 {
        return Ok(input.clone());
    }
    for weight in &mut weights {
        *weight /= sum;
    }
    convolve_square(
        input,
        "AdvancedBlur",
        size,
        &weights,
        crate::transforms::PaddingMode::Reflect,
    )
}

pub(in crate::transforms) fn stochastic_convolution(
    input: &rivet_core::Tensor,
    size: usize,
    strength: f64,
    per_channel: bool,
    padding: crate::transforms::PaddingMode,
    rng: &mut rivet_core::Generator,
) -> VisionResult<rivet_core::Tensor> {
    let name = "StochasticConvolution";
    let [_, _, channels] = convolution_shape(input, name)?;
    if strength == 0.0 {
        return Ok(input.clone());
    }
    let area = size * size;
    let kernel_count = if per_channel { channels } else { 1 };
    let count = area
        .checked_mul(kernel_count)
        .ok_or_else(|| invalid_argument("convolution kernel is too large"))?;
    let mut weights = Vec::new();
    weights
        .try_reserve_exact(count)
        .map_err(|_| invalid_argument("convolution kernel is too large"))?;
    let sigma = strength / size as f64;
    for _ in 0..count.div_ceil(2) {
        let (a, b) = crate::transforms::degradation::noise::normal_pair(rng);
        weights.push(a * sigma);
        if weights.len() < count {
            weights.push(b * sigma);
        }
    }
    for kernel in weights.chunks_exact_mut(area) {
        kernel[area / 2] += 1.0;
    }
    convolve_square(input, name, size, &weights, padding)
}

pub(in crate::transforms) fn zoom_blur(
    input: &rivet_core::Tensor,
    max_factor: f64,
    step: f64,
) -> VisionResult<rivet_core::Tensor> {
    let [height, width, channels] = convolution_shape(input, "ZoomBlur")?;
    let scales: Vec<_> = (1..=128)
        .map(|i| 1.0 + f64::from(i) * step)
        .take_while(|&factor| factor <= max_factor)
        .filter(|&factor| factor > 1.0)
        .map(f64::recip)
        .collect();
    if scales.is_empty() || (height, width) == (1, 1) {
        return Ok(input.clone());
    }

    let axis = |len: usize, stride: usize| {
        let center = (len - 1) as f64 * 0.5;
        (0..len)
            .flat_map(|i| {
                scales.iter().map(move |&scale| {
                    let source =
                        (center + (i as f64 - center) * scale).clamp(0.0, (len - 1) as f64);
                    let low = source as usize;
                    (
                        low * stride,
                        (low + 1).min(len - 1) * stride,
                        source - low as f64,
                    )
                })
            })
            .collect::<Vec<_>>()
    };
    let rows = axis(height, width * channels);
    let cols = axis(width, channels);
    let input = input.contiguous()?;
    Ok(
        input.with_host_storage(|storage, layout| match storage.dtype() {
            rivet_core::DType::U8 => write_zoom(
                &input,
                crate::transforms::contiguous_values(storage.as_slice::<u8>()?, layout)?,
                &rows,
                &cols,
                scales.len(),
                |value| value.round() as u8,
            ),
            rivet_core::DType::F32 => write_zoom(
                &input,
                crate::transforms::contiguous_values(storage.as_slice::<f32>()?, layout)?,
                &rows,
                &cols,
                scales.len(),
                |value| value as f32,
            ),
            _ => unreachable!(),
        })?,
    )
}

fn write_zoom<T: rivet_core::TensorElement + Into<f64>>(
    input: &rivet_core::Tensor,
    pixels: &[T],
    rows: &[(usize, usize, f64)],
    cols: &[(usize, usize, f64)],
    samples: usize,
    finish: impl Fn(f64) -> T,
) -> rivet_core::Result<rivet_core::Tensor> {
    let channels = input.dims()[2];
    let mean = 1.0 / (1 + samples) as f64;
    let mut pixel = 0;
    rivet_core::Tensor::from_exact_writer(input.dims(), input.device(), |out| {
        for ys in rows.chunks_exact(samples) {
            for xs in cols.chunks_exact(samples) {
                for c in 0..channels {
                    let mut sum = pixels[pixel + c].into();
                    for (&(top, bottom, wy), &(left, right, wx)) in ys.iter().zip(xs) {
                        let a = pixels[top + left + c].into();
                        let b = pixels[top + right + c].into();
                        let d = pixels[bottom + left + c].into();
                        let e = pixels[bottom + right + c].into();
                        let upper = a + wx * (b - a);
                        let lower = d + wx * (e - d);
                        sum += upper + wy * (lower - upper);
                    }
                    out.write_next(finish(sum * mean))?;
                }
                pixel += channels;
            }
        }
        Ok(())
    })
}

pub(in crate::transforms) fn glass_blur(
    input: &rivet_core::Tensor,
    sigma: f64,
    max_delta: usize,
    iterations: u32,
    rng: &mut rivet_core::Generator,
) -> VisionResult<rivet_core::Tensor> {
    let name = "GlassBlur";
    let [height, width, channels] = convolution_shape(input, name)?;
    if (height, width) == (1, 1) {
        return Ok(input.clone());
    }
    let radius = (3.0 * sigma).ceil() as i32;
    let size = (2 * radius + 1) as usize;
    let mut weights = Vec::new();
    if sigma > 0.0 {
        let axis: Vec<_> = (-radius..=radius)
            .map(|d| (-0.5 * (f64::from(d) / sigma).powi(2)).exp())
            .collect();
        let total = axis.iter().sum::<f64>().powi(2);
        weights.extend(
            axis.iter()
                .flat_map(|&y| axis.iter().map(move |&x| x * y / total)),
        );
    }
    let smooth = |image: &rivet_core::Tensor| {
        if weights.is_empty() {
            Ok(image.clone())
        } else {
            convolve_square(
                image,
                name,
                size,
                &weights,
                crate::transforms::PaddingMode::Reflect,
            )
        }
    };
    let image = smooth(input)?.contiguous()?;
    let mut offsets: Vec<_> = (0..height * width).map(|i| i * channels).collect();
    let neighborhood = |i: usize, len: usize| {
        i.saturating_sub(max_delta)..i.saturating_add(max_delta).min(len - 1) + 1
    };
    for _ in 0..iterations {
        for y in 0..height {
            for x in 0..width {
                let other_y = rng.gen_range_usize(neighborhood(y, height))?;
                let other_x = rng.gen_range_usize(neighborhood(x, width))?;
                offsets.swap(y * width + x, other_y * width + other_x);
            }
        }
    }
    let shuffled = image.with_host_storage(|storage, layout| {
        macro_rules! permute {
            ($values:expr) => {{
                let values = crate::transforms::contiguous_values($values, layout)?;
                rivet_core::Tensor::from_exact_writer(image.dims(), image.device(), |out| {
                    for &offset in &offsets {
                        for &value in &values[offset..offset + channels] {
                            out.write_next(value)?;
                        }
                    }
                    Ok(())
                })
            }};
        }
        match storage.dtype() {
            rivet_core::DType::U8 => {
                let pixels = storage.as_slice::<u8>()?;
                permute!(pixels)
            }
            rivet_core::DType::F32 => {
                let pixels = storage.as_slice::<f32>()?;
                permute!(pixels)
            }
            _ => unreachable!(),
        }
    })?;
    smooth(&shuffled)
}

pub(in crate::transforms) fn emboss(
    input: &rivet_core::Tensor,
    alpha: f64,
    strength: f64,
) -> VisionResult<rivet_core::Tensor> {
    let gain = alpha * strength;
    if gain == 0.0 {
        convolution_shape(input, "Emboss")?;
        return Ok(input.clone());
    }
    // Opposite taps create diagonal relief. A unit DC gain preserves flats.
    let weights = [
        -gain,
        -gain * 0.5,
        0.0,
        -gain * 0.5,
        1.0,
        gain * 0.5,
        0.0,
        gain * 0.5,
        gain,
    ];
    convolve_square(
        input,
        "Emboss",
        3,
        &weights,
        crate::transforms::PaddingMode::Reflect,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnhanceMode {
    Edge,
    Detail,
}

pub(in crate::transforms) fn enhance(
    input: &rivet_core::Tensor,
    mode: EnhanceMode,
    alpha: f64,
) -> VisionResult<rivet_core::Tensor> {
    if alpha == 0.0 {
        convolution_shape(input, "Enhance")?;
        return Ok(input.clone());
    }
    // Pillow-inspired stencils with unit DC gain; fold the identity blend
    // into the center tap so clipping and rounding happen only once.
    let (corner, side) = match mode {
        EnhanceMode::Edge => (-0.5 * alpha, -0.5 * alpha),
        EnhanceMode::Detail => (0.0, -alpha / 6.0),
    };
    let center = 1.0 - 4.0 * (corner + side);
    let weights = [
        corner, side, corner, side, center, side, corner, side, corner,
    ];
    convolve_square(
        input,
        "Enhance",
        3,
        &weights,
        crate::transforms::PaddingMode::Reflect,
    )
}

pub(in crate::transforms) fn ringing_overshoot(
    input: &rivet_core::Tensor,
    size: usize,
    cutoff: f64,
) -> VisionResult<rivet_core::Tensor> {
    let half = (size / 2) as i32;
    let mut weights = Vec::with_capacity(size * size);
    for y in -half..=half {
        for x in -half..=half {
            let radius = f64::from(x * x + y * y).sqrt();
            let z = cutoff * radius;
            // The radial impulse response of a circular low-pass filter,
            // scaled by its center value before normalizing the finite grid.
            let tap = if z < 1e-7 { 1.0 } else { 2.0 * libm::j1(z) / z };
            weights.push(tap);
        }
    }
    let sum = weights.iter().sum::<f64>();
    if !sum.is_finite() || sum.abs() < 1e-12 {
        return Err(invalid_argument("RingingOvershoot kernel has zero DC gain"));
    }
    for tap in &mut weights {
        *tap /= sum;
    }
    convolve_square(
        input,
        "RingingOvershoot",
        size,
        &weights,
        crate::transforms::PaddingMode::Reflect,
    )
}
