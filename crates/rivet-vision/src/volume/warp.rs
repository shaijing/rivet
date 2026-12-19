use rivet_core::Generator;
use rivet_core::{DType, Tensor, TensorElement};

use crate::errors::{VisionResult, invalid_argument};
use crate::volume::{VolumeInterpolation, VolumeSample, resample::IntoVolumeFloat};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VolumeBorder {
    Constant,
    Replicate,
}

#[derive(Clone, Debug)]
pub struct Affine3DConfig {
    pub rotate_range: [[f64; 2]; 3],
    pub scale_range: [[f64; 2]; 3],
    pub translate_percent_range: [[f64; 2]; 3],
    pub interpolation: VolumeInterpolation,
    pub border: VolumeBorder,
    pub fill: Vec<f32>,
    pub fill_mask: i64,
}

impl VolumeSample {
    pub fn affine(mut self, config: &Affine3DConfig, rng: &mut Generator) -> VisionResult<Self> {
        self.validate()?;
        validate_fill(&self, &config.fill, config.fill_mask, config.border)?;
        for ranges in [
            config.rotate_range,
            config.scale_range,
            config.translate_percent_range,
        ] {
            if ranges
                .iter()
                .any(|[lo, hi]| !lo.is_finite() || !hi.is_finite() || lo > hi)
            {
                return Err(invalid_argument(
                    "Affine3D ranges must be finite and ordered",
                ));
            }
        }
        if config.scale_range.iter().any(|r| r[0] <= 0.0) {
            return Err(invalid_argument("Affine3D scale must be positive"));
        }
        let [d, h, w] = self.spatial_shape()?;
        let size = [w as f64, h as f64, d as f64];
        let center = size.map(|v| (v - 1.0) * 0.5);
        let mut sample = |ranges: [[f64; 2]; 3]| {
            ranges.map(|[lo, hi]| {
                if lo == hi {
                    return lo;
                }
                let t = rng.next_f64();
                lo * (1.0 - t) + hi * t
            })
        };
        let angles = sample(config.rotate_range).map(|v| v.rem_euclid(360.0).to_radians());
        let scales = sample(config.scale_range);
        let percent = sample(config.translate_percent_range);
        let shift: [f64; 3] = std::array::from_fn(|i| percent[i] * size[i]);
        if (0..3).any(|i| {
            !shift[i].is_finite()
                || !scales[i].recip().is_finite()
                || !(scales[i] * size[i]).is_finite()
        }) {
            return Err(invalid_argument(
                "Affine3D sampled transform exceeds numeric limits",
            ));
        }
        if angles == [0.0; 3] && scales == [1.0; 3] && shift == [0.0; 3] {
            return Ok(self);
        }
        let [(sx, cx), (sy, cy), (sz, cz)] = angles.map(f64::sin_cos);
        // Rz * Ry * Rx is orthogonal, so its inverse is its transpose.
        let rotation = [
            [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
            [-sy, cy * sx, cy * cx],
        ];
        // Factor the inverse into column steps and row terms. Keep the
        // original order of products, additions and division at half-voxel ties.
        let axis_terms = |axis: usize, coordinate: usize| {
            let q = coordinate as f64 - center[axis] - shift[axis];
            rotation[axis].map(|coefficient| coefficient * q)
        };
        let columns: Vec<_> = (0..w).map(|x| axis_terms(0, x)).collect();
        let inverse_row = |y, z| {
            let y = axis_terms(1, y);
            let z = axis_terms(2, z);
            let columns = &columns[..];
            move |x: usize| {
                let x = columns[x];
                std::array::from_fn(|i| {
                    center[i] + [x[i], y[i], z[i]].into_iter().sum::<f64>() / scales[i]
                })
            }
        };
        self.volume = warp_with_rows(
            &self.volume,
            config.interpolation,
            config.border,
            &config.fill,
            None,
            inverse_row,
        )?;
        if let Some(mask) = &self.mask {
            self.mask = Some(warp_with_rows(
                mask,
                VolumeInterpolation::Nearest,
                config.border,
                &[],
                Some(config.fill_mask),
                inverse_row,
            )?);
        }
        if let Some(points) = &self.keypoints {
            let mut coords = points.to_vec::<f32>()?;
            for point in coords.chunks_exact_mut(3) {
                let q: [f64; 3] =
                    std::array::from_fn(|i| (f64::from(point[i]) - center[i]) * scales[i]);
                for i in 0..3 {
                    point[i] =
                        (center[i] + shift[i] + (0..3).map(|j| rotation[i][j] * q[j]).sum::<f64>())
                            as f32;
                }
            }
            if coords.iter().any(|v| !v.is_finite()) {
                return Err(invalid_argument("Affine3D keypoints exceed float32 limits"));
            }
            self.keypoints = Some(Tensor::from_vec(coords, points.dims(), points.device())?);
        }
        Ok(self)
    }
}

pub(super) fn validate_fill(
    sample: &VolumeSample,
    fill: &[f32],
    mask_fill: i64,
    border: VolumeBorder,
) -> VisionResult<()> {
    let channels = sample.volume.dims().get(3).copied().unwrap_or(1);
    if (fill.len() != 1 && fill.len() != channels) || fill.iter().any(|v| !v.is_finite()) {
        return Err(invalid_argument(
            "3D warp fill requires a finite scalar or one value per channel",
        ));
    }
    if border == VolumeBorder::Constant
        && sample.mask.as_ref().is_some_and(|m| m.dtype() == DType::U8)
        && u8::try_from(mask_fill).is_err()
    {
        return Err(invalid_argument(
            "3D warp uint8 mask fill must be in [0, 255]",
        ));
    }
    Ok(())
}

pub(super) fn warp(
    input: &Tensor,
    interpolation: VolumeInterpolation,
    border: VolumeBorder,
    fill: &[f32],
    mask_fill: Option<i64>,
    inverse: impl Fn([f64; 3]) -> [f64; 3],
) -> VisionResult<Tensor> {
    warp_with_rows(input, interpolation, border, fill, mask_fill, |y, z| {
        let inverse = &inverse;
        move |x| inverse([x as f64, y as f64, z as f64])
    })
}

fn warp_with_rows<Row: Fn(usize) -> [f64; 3]>(
    input: &Tensor,
    interpolation: VolumeInterpolation,
    border: VolumeBorder,
    fill: &[f32],
    mask_fill: Option<i64>,
    inverse_row: impl Fn(usize, usize) -> Row,
) -> VisionResult<Tensor> {
    let input = input.contiguous()?;
    Ok(input.with_host_storage(|storage, layout| {
        let start = layout.start_offset();
        let channels = input.dims().get(3).copied().unwrap_or(1);
        let channel_fill = |c| fill[if fill.len() == 1 { 0 } else { c }];
        macro_rules! run {
            ($pixels:expr, $fill:expr, $cast:expr) => {{
                let fills: Vec<_> = (0..channels).map($fill).collect();
                write_warp(
                    &input,
                    &$pixels[start..],
                    &fills,
                    interpolation,
                    border,
                    &inverse_row,
                    $cast,
                )
            }};
        }
        match storage.dtype() {
            rivet_core::DType::U8 => {
                let pixels = storage.as_slice::<u8>()?;
                run!(
                    pixels,
                    |c| mask_fill.map_or_else(|| channel_fill(c).round() as u8, |m| m as u8),
                    |x: f64| x.round() as u8
                )
            }
            rivet_core::DType::F32 => {
                let pixels = storage.as_slice::<f32>()?;
                run!(pixels, channel_fill, |x: f64| x as f32)
            }
            rivet_core::DType::I64 => {
                let v = storage.as_slice::<i64>()?;
                run!(v, |_| mask_fill.expect("validated mask fill"), |x: f64| x
                    as i64)
            }
            _ => unreachable!("validated volume warp dtype"),
        }
    })?)
}

fn write_warp<T: TensorElement + IntoVolumeFloat, Row: Fn(usize) -> [f64; 3]>(
    input: &Tensor,
    values: &[T],
    fill: &[T],
    mode: VolumeInterpolation,
    border: VolumeBorder,
    inverse_row: impl Fn(usize, usize) -> Row,
    cast: impl Fn(f64) -> T,
) -> rivet_core::Result<Tensor> {
    let [d, h, w] = [input.dims()[0], input.dims()[1], input.dims()[2]];
    let grid = WarpGrid {
        dims: [d, h, w],
        values,
        fill,
        mode,
        border,
    };
    Tensor::from_exact_writer(input.dims(), input.device(), |out| {
        grid.write_rows(out, 0..d * h, inverse_row, cast)
    })
}

struct WarpGrid<'a, T> {
    dims: [usize; 3],
    values: &'a [T],
    fill: &'a [T],
    mode: VolumeInterpolation,
    border: VolumeBorder,
}

impl<T: TensorElement + IntoVolumeFloat> WarpGrid<'_, T> {
    fn write_rows<Row: Fn(usize) -> [f64; 3]>(
        &self,
        out: &mut rivet_core::ExactOutput<T>,
        rows: std::ops::Range<usize>,
        inverse_row: impl Fn(usize, usize) -> Row,
        cast: impl Fn(f64) -> T,
    ) -> rivet_core::Result<()> {
        let Self {
            dims: [d, h, w],
            values,
            fill,
            mode,
            border,
        } = *self;
        let c = fill.len();
        let row_stride = w * c;
        let plane_stride = h * row_stride;
        let upper = [w - 1, h - 1, d - 1].map(|v| v as f64);
        let index = |[x, y, z]: [f64; 3]| {
            z as usize * plane_stride + y as usize * row_stride + x as usize * c
        };
        let offset = |p: [f64; 3]| {
            if p.iter().any(|v| v.is_nan()) {
                return None;
            }
            let p = if border == VolumeBorder::Replicate {
                std::array::from_fn(|i| p[i].clamp(0.0, upper[i]))
            } else if (0..3).any(|i| !(0.0..=upper[i]).contains(&p[i])) {
                return None;
            } else {
                p
            };
            Some(index(p))
        };
        let steps = [
            0,
            c,
            row_stride,
            row_stride + c,
            plane_stride,
            plane_stride + c,
            plane_stride + row_stride,
            plane_stride + row_stride + c,
        ];
        for row in rows {
            let inverse = inverse_row(row % h, row / h);
            for x in 0..w {
                let p = inverse(x);
                if mode == VolumeInterpolation::Nearest {
                    let p = p.map(|v| (v + 0.5).floor());
                    out.extend_from_slice(offset(p).map_or(fill, |i| &values[i..i + c]))?;
                    continue;
                }
                if p.iter().any(|v| !v.is_finite()) {
                    out.extend_from_slice(offset(p).map_or(fill, |i| &values[i..i + c]))?;
                    continue;
                }
                let base = p.map(f64::floor);
                let f: [f64; 3] = std::array::from_fn(|i| p[i] - base[i]);
                let weights: [f64; 8] = std::array::from_fn(|i| {
                    (0..3)
                        .map(|axis| {
                            if (i >> axis) & 1 == 0 {
                                1.0 - f[axis]
                            } else {
                                f[axis]
                            }
                        })
                        .product()
                });
                if (0..3).all(|i| base[i] >= 0.0 && base[i] < upper[i]) {
                    let start = index(base);
                    for ch in 0..c {
                        out.write_next(cast(weighted(&weights, |i| {
                            values[start + steps[i] + ch]
                        })))?;
                    }
                } else {
                    let taps: [Option<usize>; 8] = std::array::from_fn(|i| {
                        let pos = std::array::from_fn(|axis| base[axis] + ((i >> axis) & 1) as f64);
                        offset(pos)
                    });
                    for (ch, &background) in fill.iter().enumerate() {
                        out.write_next(cast(weighted(&weights, |i| {
                            taps[i].map_or(background, |start| values[start + ch])
                        })))?;
                    }
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn weighted<T: IntoVolumeFloat>(weights: &[f64; 8], sample: impl Fn(usize) -> T) -> f64 {
    weights
        .iter()
        .enumerate()
        .filter(|&(_, &w)| w != 0.0)
        .map(|(i, &w)| sample(i).as_f64() * w)
        .sum()
}

#[cfg(test)]
mod tests {
    use rivet_core::Device;

    use crate::volume::warp::*;

    fn row(y: usize, z: usize) -> impl Fn(usize) -> [f64; 3] {
        move |x| {
            [
                x as f64 + 0.25 * y as f64 - 0.5,
                y as f64 - 0.25 * z as f64 + 0.125,
                z as f64 - 0.125 * x as f64,
            ]
        }
    }

    fn reference(grid: &WarpGrid<'_, f32>) -> Vec<u32> {
        let [d, h, w] = grid.dims;
        let channels = grid.fill.len();
        let mut output = Vec::new();
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let p = row(y, z)(x);
                    for channel in 0..channels {
                        let sample = |p: [f64; 3]| {
                            let xyz = if grid.border == VolumeBorder::Replicate {
                                std::array::from_fn(|i| p[i].clamp(0.0, ([w, h, d][i] - 1) as f64))
                            } else {
                                p
                            };
                            if (0..3).any(|i| xyz[i] < 0.0 || xyz[i] >= [w, h, d][i] as f64) {
                                grid.fill[channel]
                            } else {
                                let [x, y, z] = xyz.map(|v| v as usize);
                                grid.values[((z * h + y) * w + x) * channels + channel]
                            }
                        };
                        let value = if grid.mode == VolumeInterpolation::Nearest {
                            sample(p.map(|v| (v + 0.5).floor()))
                        } else {
                            let base = p.map(f64::floor);
                            let fraction: [f64; 3] = std::array::from_fn(|i| p[i] - base[i]);
                            (0..8)
                                .filter_map(|i| {
                                    let bits = [i & 1, i >> 1 & 1, i >> 2 & 1];
                                    let weight = (0..3)
                                        .map(|j| {
                                            if bits[j] == 0 {
                                                1.0 - fraction[j]
                                            } else {
                                                fraction[j]
                                            }
                                        })
                                        .product::<f64>();
                                    (weight != 0.0).then(|| {
                                        let tap = std::array::from_fn(|j| base[j] + bits[j] as f64);
                                        f64::from(sample(tap)) * weight
                                    })
                                })
                                .sum::<f64>() as f32
                        };
                        output.push(if value.is_nan() {
                            f32::NAN.to_bits()
                        } else {
                            value.to_bits()
                        });
                    }
                }
            }
        }
        output
    }

    fn write_blocks(grid: &WarpGrid<'_, f32>, workers: usize) -> Tensor {
        let [d, h, w] = grid.dims;
        let c = grid.fill.len();
        let row_count = d * h;
        let chunk = row_count.div_ceil(workers);
        if workers == 1 {
            return Tensor::from_exact_writer([d, h, w, c], &Device::Cpu, |out| {
                grid.write_rows(out, 0..row_count, row, |v| v as f32)
            })
            .unwrap();
        }
        std::thread::scope(|scope| {
            let blocks: Vec<_> = (0..row_count)
                .step_by(chunk)
                .map(|first| {
                    let end = (first + chunk).min(row_count);
                    scope.spawn(move || {
                        Tensor::from_exact_writer([end - first, w, c], &Device::Cpu, |out| {
                            grid.write_rows(out, first..end, row, |v| v as f32)
                        })
                        .unwrap()
                    })
                })
                .collect();
            Tensor::from_exact_writer::<f32, _, _>([d, h, w, c], &Device::Cpu, |out| {
                for block in blocks {
                    let tensor = block.join().unwrap();
                    tensor.with_host_storage(|storage, _| {
                        let Ok(values) = storage.as_slice::<f32>() else {
                            unreachable!()
                        };
                        out.extend_from_slice(values)
                    })?;
                }
                Ok(())
            })
            .unwrap()
        })
    }

    #[test]
    fn warp_matches_reference_and_independent_row_blocks() {
        for dims @ [d, h, w] in [[1, 2, 5], [3, 5, 7], [4, 3, 1]] {
            let values: Vec<_> = (0..d * h * w * 2)
                .map(|i| match i % 47 {
                    0 => f32::INFINITY,
                    1 => f32::NEG_INFINITY,
                    2 => f32::from_bits(0x7fc0_0042),
                    _ => i as f32 * 0.1 - 7.0,
                })
                .collect();
            for mode in [VolumeInterpolation::Nearest, VolumeInterpolation::Linear] {
                for border in [VolumeBorder::Constant, VolumeBorder::Replicate] {
                    let grid = WarpGrid {
                        dims,
                        values: &values,
                        fill: &[17.5, -2.25],
                        mode,
                        border,
                    };
                    let bits = |workers| {
                        write_blocks(&grid, workers)
                            .to_vec::<f32>()
                            .unwrap()
                            .into_iter()
                            .map(f32::to_bits)
                            .collect::<Vec<_>>()
                    };
                    let serial = bits(1);
                    assert_eq!(serial, bits(2));
                    assert_eq!(serial, bits(4));
                    let canonical: Vec<_> = serial
                        .into_iter()
                        .map(|bits| {
                            if f32::from_bits(bits).is_nan() {
                                f32::NAN.to_bits()
                            } else {
                                bits
                            }
                        })
                        .collect();
                    assert_eq!(canonical, reference(&grid));
                }
            }
        }
    }
}
