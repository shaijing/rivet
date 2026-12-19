//! Terminal batch augmentation. Randomness is keyed by output batch ordinal.

use rivet_core::{DType, Device, Generator, LayoutRef, Tensor, TensorElement};

use crate::errors::{VisionResult, invalid_argument, invalid_shape};
use crate::sample::image::{ImageAxisOrder, ImageBatch};

#[derive(Clone, Debug)]
pub struct BatchMixConfig {
    pub cutmix: bool,
    pub alpha: f64,
    pub num_classes: Option<usize>,
}
impl BatchMixConfig {
    pub fn name(&self) -> &'static str {
        if self.cutmix { "CutMix" } else { "MixUp" }
    }
    pub fn validate(&self) -> VisionResult<()> {
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.num_classes == Some(0) {
            return Err(invalid_argument(
                "batch mixing requires finite alpha > 0 and num_classes > 0",
            ));
        }
        Ok(())
    }
    pub fn apply(&self, batch: ImageBatch, rng: &mut Generator) -> VisionResult<ImageBatch> {
        self.validate()?;
        let a = log_gamma(self.alpha, rng);
        let b = log_gamma(self.alpha, rng);
        let difference = b - a;
        let lambda = if difference.is_nan() {
            // The limit for alpha approaching zero places equal mass at 0/1.
            if rng.next_f64() < 0.5 { 0.0 } else { 1.0 }
        } else {
            1.0 / (1.0 + difference.exp())
        };
        let dims = batch.images.dims();
        if dims.len() != 4 || dims[0] == 0 {
            return Err(invalid_shape(
                "batch mixing requires nonempty rank-4 images",
            ));
        }
        let (h, w) = match batch.axis_order {
            ImageAxisOrder::Hwc => (dims[1], dims[2]),
            ImageAxisOrder::Chw => (dims[2], dims[3]),
        };
        let rect = if self.cutmix {
            if h == 0 || w == 0 {
                return Err(invalid_shape("CutMix requires nonempty spatial dimensions"));
            }
            let x = rng.gen_range_usize(0..w)?;
            let y = rng.gen_range_usize(0..h)?;
            let r = 0.5 * (1.0 - lambda).sqrt();
            let dx = (w as f64 * r) as usize;
            let dy = (h as f64 * r) as usize;
            Some([
                x.saturating_sub(dx),
                y.saturating_sub(dy),
                x.saturating_add(dx).min(w),
                y.saturating_add(dy).min(h),
            ])
        } else {
            None
        };
        self.apply_resolved(batch, lambda, rect)
    }
    pub fn apply_resolved(
        &self,
        batch: ImageBatch,
        lambda: f64,
        rect: Option<[usize; 4]>,
    ) -> VisionResult<ImageBatch> {
        self.validate()?;
        let dims = batch.images.dims();
        if dims.len() != 4 || dims[0] == 0 || !lambda.is_finite() || !(0.0..=1.0).contains(&lambda)
        {
            return Err(invalid_shape("invalid batch shape or mixing coefficient"));
        }
        let n = dims[0];
        let (h, w, c) = match batch.axis_order {
            ImageAxisOrder::Hwc => (dims[1], dims[2], dims[3]),
            ImageAxisOrder::Chw => (dims[2], dims[3], dims[1]),
        };
        if h == 0 || w == 0 || c == 0 {
            return Err(invalid_shape("batch mixing requires nonempty images"));
        }
        let mut lam = lambda as f32;
        let rectangle = if self.cutmix {
            let [x1, y1, x2, y2] =
                rect.ok_or_else(|| invalid_argument("CutMix requires a resolved rectangle"))?;
            if x1 > x2 || y1 > y2 || x2 > w || y2 > h {
                return Err(invalid_argument("CutMix rectangle is outside image"));
            }
            lam = (1.0 - ((x2 - x1) * (y2 - y1)) as f64 / (w * h) as f64) as f32;
            Some([x1, y1, x2, y2])
        } else {
            None
        };
        let mixed_labels = mix_labels(&batch.labels, n, self.num_classes, lam)?;
        if !self.cutmix && batch.images.dtype() != DType::F32 {
            return Err(invalid_argument(
                "MixUp requires float32 images; call to_dtype(scale=True) first",
            ));
        }
        let images = batch.images.with_host_storage(|storage, layout| {
            match (storage.dtype(), rectangle) {
                (rivet_core::DType::F32, None) => {
                    mix_images(storage.as_slice::<f32>()?, layout, lam)
                }
                (rivet_core::DType::F32, Some(rect)) => {
                    let values = storage.as_slice::<f32>()?;
                    cut_images(values, layout, batch.axis_order, rect, &batch.images)
                }
                (rivet_core::DType::U8, Some(rect)) => {
                    let values = storage.as_slice::<u8>()?;
                    cut_images(values, layout, batch.axis_order, rect, &batch.images)
                }
                _ => Err(rivet_core::Error::UnsupportedDType {
                    dtype: batch.images.dtype(),
                    op: "batch mixing",
                }),
            }
        })?;
        Ok(ImageBatch {
            images,
            labels: mixed_labels,
            axis_order: batch.axis_order,
        })
    }
}
fn previous(index: usize, len: usize) -> usize {
    if index == 0 { len - 1 } else { index - 1 }
}

fn mix_images(values: &[f32], layout: LayoutRef<'_>, lambda: f32) -> rivet_core::Result<Tensor> {
    let [n, d1, d2, d3] = *layout.dims() else {
        unreachable!("validated rank-4 batch")
    };
    let weight = 1.0 - lambda;
    let start = layout.start_offset();
    let stride = layout.stride();
    Tensor::from_exact_writer::<f32, _, _>(layout.dims(), &Device::Host, |out| {
        for i in 0..n {
            let a = start + i * stride[0];
            let b = start + previous(i, n) * stride[0];
            if layout.is_contiguous() {
                let count = d1 * d2 * d3;
                out.extend_exact(
                    values[a..a + count]
                        .iter()
                        .zip(&values[b..b + count])
                        .map(|(&a, &b)| b * weight + a * lambda),
                )?;
            } else {
                for j in 0..d1 {
                    for k in 0..d2 {
                        let row = j * stride[1] + k * stride[2];
                        out.extend_exact((0..d3).map(|x| {
                            let offset = row + x * stride[3];
                            values[b + offset] * weight + values[a + offset] * lambda
                        }))?;
                    }
                }
            }
        }
        Ok(())
    })
}

fn cut_images<T: TensorElement>(
    values: &[T],
    layout: LayoutRef<'_>,
    axis_order: ImageAxisOrder,
    [x1, y1, x2, y2]: [usize; 4],
    images: &Tensor,
) -> rivet_core::Result<Tensor> {
    let dims = layout.dims();
    let n = dims[0];
    let stride = layout.stride();
    let start = layout.start_offset();
    let empty = x1 == x2 || y1 == y2;
    let dense = layout.is_contiguous();
    if dense && (empty || n == 1) {
        return Ok(images.clone());
    }
    let (planes, height, width, channels, plane_stride, row_stride, pixel_stride, channel_stride) =
        match axis_order {
            ImageAxisOrder::Hwc => (
                1, dims[1], dims[2], dims[3], 0, stride[1], stride[2], stride[3],
            ),
            ImageAxisOrder::Chw => (
                dims[1], dims[2], dims[3], 1, stride[1], stride[2], stride[3], 0,
            ),
        };
    Tensor::from_exact_writer::<T, _, _>(dims, &Device::Host, |out| {
        for i in 0..n {
            for plane in 0..planes {
                let base = start + i * stride[0] + plane * plane_stride;
                let other = start + previous(i, n) * stride[0] + plane * plane_stride;
                if dense {
                    let row_len = width * channels;
                    let a = &values[base..base + height * row_len];
                    let b = &values[other..other + height * row_len];
                    out.extend_from_slice(&a[..y1 * row_len])?;
                    if x1 == 0 && x2 == width {
                        out.extend_from_slice(&b[y1 * row_len..y2 * row_len])?;
                    } else {
                        let left = x1 * channels;
                        let right = x2 * channels;
                        for row in y1..y2 {
                            let offset = row * row_len;
                            out.extend_from_slice(&a[offset..offset + left])?;
                            out.extend_from_slice(&b[offset + left..offset + right])?;
                            out.extend_from_slice(&a[offset + right..offset + row_len])?;
                        }
                    }
                    out.extend_from_slice(&a[y2 * row_len..])?;
                } else {
                    for y in 0..height {
                        let row = y * row_stride;
                        let mut copy = |source, from, to| {
                            if channels == 1 {
                                out.extend_exact(
                                    (from..to).map(|x| values[source + row + x * pixel_stride]),
                                )
                            } else {
                                for x in from..to {
                                    let pixel = source + row + x * pixel_stride;
                                    out.extend_exact(
                                        (0..channels).map(|ch| values[pixel + ch * channel_stride]),
                                    )?;
                                }
                                Ok(())
                            }
                        };
                        if (y1..y2).contains(&y) {
                            copy(base, 0, x1)?;
                            copy(other, x1, x2)?;
                            copy(base, x2, width)?;
                        } else {
                            copy(base, 0, width)?;
                        }
                    }
                }
            }
        }
        Ok(())
    })
}

fn mix_labels(
    labels: &Tensor,
    n: usize,
    num_classes: Option<usize>,
    lam: f32,
) -> VisionResult<Tensor> {
    let weight = 1.0 - lam;
    match labels.dims() {
        [size] if *size == n && labels.dtype() == DType::I64 => {
            let classes = num_classes
                .ok_or_else(|| invalid_argument("num_classes is required for index labels"))?;
            labels.with_host_storage(|storage, layout| {
                let Ok(values) = storage.as_slice::<i64>() else {
                    unreachable!("validated dtype")
                };
                let class = |i| values[layout.start_offset() + i * layout.stride()[0]];
                if (0..n).any(|i| {
                    let value = class(i);
                    value < 0 || value as usize >= classes
                }) {
                    return Ok(Err(invalid_argument("class label outside num_classes")));
                }
                Ok(Ok(Tensor::from_exact_writer::<f32, _, _>(
                    [n, classes],
                    &Device::Host,
                    |out| {
                        for i in 0..n {
                            let a = class(i) as usize;
                            let b = class(previous(i, n)) as usize;
                            out.extend_exact(
                                (0..classes)
                                    .map(|k| f32::from(k == b) * weight + f32::from(k == a) * lam),
                            )?;
                        }
                        Ok(())
                    },
                )?))
            })?
        }
        [size, classes] if *size == n && *classes > 0 && labels.dtype() == DType::F32 => {
            let classes = *classes;
            labels.with_host_storage(|storage, layout| {
                let Ok(values) = storage.as_slice::<f32>() else {
                    unreachable!("validated dtype")
                };
                if num_classes.is_some_and(|c| c != classes)
                    || layout
                        .strided_index()
                        .any(|index| !values[index].is_finite())
                {
                    return Ok(Err(invalid_argument("invalid soft labels or class count")));
                }
                let stride = layout.stride();
                Ok(Ok(Tensor::from_exact_writer::<f32, _, _>(
                    [n, classes],
                    &Device::Host,
                    |out| {
                        for i in 0..n {
                            let a = layout.start_offset() + i * stride[0];
                            let b = layout.start_offset() + previous(i, n) * stride[0];
                            out.extend_exact((0..classes).map(|k| {
                                let offset = k * stride[1];
                                values[b + offset] * weight + values[a + offset] * lam
                            }))?;
                        }
                        Ok(())
                    },
                )?))
            })?
        }
        _ => Err(invalid_shape(
            "labels must be int64 [B] or float32 [B,num_classes]",
        )),
    }
}
fn log_gamma(alpha: f64, rng: &mut Generator) -> f64 {
    if alpha < 1.0 {
        return log_gamma(alpha + 1.0, rng) + rng.next_f64().max(f64::MIN_POSITIVE).ln() / alpha;
    }
    let d = alpha - 1.0 / 3.0;
    let c = (9.0 * d).sqrt().recip();
    loop {
        let z = (-2.0 * rng.next_f64().max(f64::MIN_POSITIVE).ln()).sqrt()
            * (std::f64::consts::TAU * rng.next_f64()).cos();
        let v = 1.0 + c * z;
        if v <= 0.0 {
            continue;
        }
        let v = v * v * v;
        let u = rng.next_f64();
        if u < 1.0 - 0.0331 * z.powi(4) || u.ln() < 0.5 * z * z + d * (1.0 - v + v.ln()) {
            return d.ln() + v.ln();
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::batch::mix::*;
    fn input(dtype: DType) -> ImageBatch {
        let x = Tensor::from_vec(
            vec![0f32, 1., 2., 3., 10., 11., 12., 13.],
            [2, 2, 2, 1],
            &Device::Cpu,
        )
        .unwrap();
        ImageBatch {
            images: x.to_dtype(dtype).unwrap(),
            labels: Tensor::from_vec(vec![0i64, 1], [2], &Device::Cpu).unwrap(),
            axis_order: ImageAxisOrder::Hwc,
        }
    }
    #[test]
    fn mixup_resolved_pairs_previous_and_emits_soft_labels() {
        let cfg = BatchMixConfig {
            cutmix: false,
            alpha: 1.,
            num_classes: Some(2),
        };
        let out = cfg.apply_resolved(input(DType::F32), 0.25, None).unwrap();
        assert_eq!(
            out.images.to_vec::<f32>().unwrap(),
            [7.5, 8.5, 9.5, 10.5, 2.5, 3.5, 4.5, 5.5]
        );
        assert_eq!(
            out.labels.to_vec::<f32>().unwrap(),
            [0.25, 0.75, 0.75, 0.25]
        );
    }
    #[test]
    fn cutmix_uses_actual_rectangle_area_and_preserves_uint8() {
        let cfg = BatchMixConfig {
            cutmix: true,
            alpha: 1.,
            num_classes: Some(2),
        };
        let out = cfg
            .apply_resolved(input(DType::U8), 0.99, Some([0, 0, 1, 2]))
            .unwrap();
        assert_eq!(
            out.images.to_vec::<u8>().unwrap(),
            [10, 1, 12, 3, 0, 11, 2, 13]
        );
        assert_eq!(out.labels.to_vec::<f32>().unwrap(), [0.5, 0.5, 0.5, 0.5]);
        assert!(
            cfg.apply_resolved(input(DType::U8), 0.5, Some([0, 0, 3, 2]))
                .is_err()
        );
    }
    #[test]
    fn cutmix_matches_pixel_reference_for_dense_and_strided_layouts() {
        let config = BatchMixConfig {
            cutmix: true,
            alpha: 1.0,
            num_classes: Some(2),
        };
        let source = Tensor::from_vec((0..120u8).collect(), [3, 4, 5, 2], &Device::Cpu)
            .unwrap()
            .narrow(0, 1, 2)
            .unwrap();
        let labels = Tensor::from_vec(vec![0.25f32, 0.5, 0.75, 0.5], [2, 2], &Device::Cpu)
            .unwrap()
            .permute(&[1, 0])
            .unwrap();

        for (layout, view) in [
            (ImageAxisOrder::Hwc, source.clone()),
            (ImageAxisOrder::Chw, source.permute(&[0, 3, 1, 2]).unwrap()),
        ] {
            for image in [view.clone(), view.contiguous().unwrap()] {
                for rect @ [x1, y1, x2, y2] in
                    [[1, 1, 4, 3], [0, 1, 5, 3], [0, 0, 5, 4], [2, 0, 2, 4]]
                {
                    let result = config
                        .apply_resolved(
                            ImageBatch {
                                images: image.clone(),
                                labels: labels.clone(),
                                axis_order: layout,
                            },
                            0.99,
                            Some(rect),
                        )
                        .unwrap();
                    assert_eq!(result.images.dtype(), DType::U8);
                    assert!(result.images.is_contiguous());
                    assert_eq!(
                        result.images.same_storage(&image),
                        x1 == x2 && image.is_contiguous()
                    );
                    let actual = match layout {
                        ImageAxisOrder::Hwc => result.images,
                        ImageAxisOrder::Chw => result.images.permute(&[0, 2, 3, 1]).unwrap(),
                    };
                    let expected: Vec<u8> = (0..80)
                        .map(|index| {
                            let row = index / 10 % 4;
                            let col = index / 2 % 5;
                            let sample = index / 40;
                            let donor = if (y1..y2).contains(&row) && (x1..x2).contains(&col) {
                                1 - sample
                            } else {
                                sample
                            };
                            (40 + donor * 40 + index % 40) as u8
                        })
                        .collect();
                    assert_eq!(actual.to_vec::<u8>().unwrap(), expected);
                    let lam = (1.0 - ((x2 - x1) * (y2 - y1)) as f64 / 20.0) as f32;
                    let input_labels = labels.to_vec::<f32>().unwrap();
                    let expected: Vec<_> = (0..4)
                        .map(|i| input_labels[(i + 2) % 4] * (1.0 - lam) + input_labels[i] * lam)
                        .collect();
                    assert_eq!(result.labels.to_vec::<f32>().unwrap(), expected);
                }
            }
        }
    }

    #[test]
    fn beta_distribution_moments_and_extreme_shapes() {
        let mut rng = Generator::new(7);
        let mut values = Vec::new();
        for _ in 0..10000 {
            let a = log_gamma(0.7, &mut rng);
            let b = log_gamma(0.7, &mut rng);
            values.push(1. / (1. + (b - a).exp()));
        }
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64;
        assert!((mean - 0.5).abs() < 0.01);
        assert!((variance - 1. / (4. * 2.4)).abs() < 0.005);
        for alpha in [1e-300, 1e300] {
            let cfg = BatchMixConfig {
                cutmix: false,
                alpha,
                num_classes: Some(2),
            };
            let result = cfg.apply(input(DType::F32), &mut rng).unwrap();
            assert!(
                result
                    .labels
                    .to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .all(|v| v.is_finite())
            );
        }
    }
}
