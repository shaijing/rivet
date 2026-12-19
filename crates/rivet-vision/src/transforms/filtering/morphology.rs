use rivet_core::{Tensor, TensorElement};

use crate::errors::{VisionResult, invalid_argument};
use crate::sample::image::ImageAxisOrder;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MorphologicalOperation {
    Erosion,
    Dilation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MorphologicalConfig {
    /// Elliptical kernel dimensions in width, height order.
    pub scale: (u32, u32),
    pub operation: MorphologicalOperation,
}

impl MorphologicalConfig {
    pub(in crate::transforms) fn valid(&self) -> bool {
        (1..=127).contains(&self.scale.0) && (1..=127).contains(&self.scale.1)
    }

    pub(crate) fn apply(&self, input: &Tensor, axis: ImageAxisOrder) -> VisionResult<Tensor> {
        let ([height, width, channels], [ay, ax, ac]) = match (input.dims(), axis) {
            (&[h, w], _) => ([h, w, 1], [0, 1, 2]),
            (&[h, w, c], ImageAxisOrder::Hwc) => ([h, w, c], [0, 1, 2]),
            (&[c, h, w], ImageAxisOrder::Chw) => ([h, w, c], [1, 2, 0]),
            _ => {
                return Err(invalid_argument(
                    "Morphological expects HW, HWC or CHW input",
                ));
            }
        };
        if height == 0 || width == 0 || channels == 0 || self.scale == (1, 1) {
            return Ok(input.clone());
        }
        let (kw, kh) = (self.scale.0 as isize, self.scale.1 as isize);
        let (rx, ry) = (kw / 2, kh / 2);
        let mut spans: Vec<Span> = Vec::new();
        for y in 0..kh {
            let dy = y - ry;
            if dy.unsigned_abs() >= height {
                continue;
            }
            let dx = if ry == 0 {
                rx
            } else {
                (rx as f64 * (1.0 - (dy as f64 / ry as f64).powi(2)).sqrt()).round() as isize
            };
            let left = (dx.min(rx) as usize).min(width - 1);
            let right = (dx.min(kw - rx - 1) as usize).min(width - 1);
            if let Some(span) = spans
                .last_mut()
                .filter(|s| (s.left, s.right) == (left, right))
            {
                span.end = dy + 1;
            } else {
                spans.push(Span {
                    first: dy,
                    end: dy + 1,
                    left,
                    right,
                });
            }
        }
        let dilate = self.operation == MorphologicalOperation::Dilation;
        Ok(input.with_host_storage(|storage, layout| {
            let (sy, sx) = (layout.stride()[ay], layout.stride()[ax]);
            let sc = layout.stride().get(ac).copied().unwrap_or(0);
            let offset = layout.start_offset();
            let rows = Rows {
                height,
                width,
                channels,
                sy,
                sx,
                sc,
                planar: axis == ImageAxisOrder::Chw && input.rank() == 3,
            };
            macro_rules! run {
                ($values:expr) => {{
                    if dilate {
                        write_sliding::<_, true>(input, $values, offset, rows, &spans)
                    } else {
                        write_sliding::<_, false>(input, $values, offset, rows, &spans)
                    }
                }};
            }
            match storage.dtype() {
                rivet_core::DType::U8 => {
                    let pixels = storage.as_slice::<u8>()?;
                    run!(pixels)
                }
                rivet_core::DType::F32 => {
                    let pixels = storage.as_slice::<f32>()?;
                    run!(pixels)
                }
                rivet_core::DType::I64 => {
                    let pixels = storage.as_slice::<i64>()?;
                    run!(pixels)
                }
                other => Err(rivet_core::Error::UnexpectedDType {
                    expected: rivet_core::DType::U8,
                    actual: other,
                }),
            }
        })?)
    }
}

#[derive(Clone, Copy)]
struct Span {
    first: isize,
    end: isize,
    left: usize,
    right: usize,
}

impl Span {
    fn rows(self) -> usize {
        (self.end - self.first) as usize
    }
}

#[derive(Clone, Copy)]
struct Rows {
    height: usize,
    width: usize,
    channels: usize,
    sy: usize,
    sx: usize,
    sc: usize,
    planar: bool,
}

#[inline]
fn improves<T: PartialOrd, const DILATE: bool>(candidate: T, current: T) -> bool {
    if DILATE {
        candidate > current
    } else {
        candidate < current
    }
}

fn copy_row<T: Copy>(src: &[T], dst: &mut [T], rows: Rows) {
    if rows.sx == rows.channels && (rows.channels == 1 || rows.sc == 1) {
        dst.copy_from_slice(&src[..dst.len()]);
    } else {
        for (x, pixel) in dst.chunks_exact_mut(rows.channels).enumerate() {
            for (channel, value) in pixel.iter_mut().enumerate() {
                *value = src[x * rows.sx + channel * rows.sc];
            }
        }
    }
}

/// A monotone queue over the clipped horizontal window. Strict comparison
/// keeps the first equal extremum, including the sign of floating-point zero.
fn horizontal<T: TensorElement + PartialOrd, const DILATE: bool>(
    src: &[T],
    dst: &mut [T],
    shape: Rows,
    span: Span,
    queue: &mut Vec<usize>,
) {
    let Rows {
        width,
        channels,
        sx,
        sc,
        ..
    } = shape;
    if span.left == 0 && span.right == 0 {
        copy_row(src, dst, shape);
        return;
    }
    for channel in 0..channels {
        let src = &src[channel * sc..];
        queue.clear();
        let mut head = 0;
        let mut next = 0;
        for x in 0..width {
            let left = x.saturating_sub(span.left);
            let end = (x + span.right + 1).min(width);
            while head < queue.len() && queue[head] < left {
                head += 1;
            }
            while next < end {
                let value = src[next * sx];
                // NaNs cannot replace a current extremum. The center's NaN
                // is preserved independently by the final vertical fold.
                if value.partial_cmp(&value).is_some() {
                    while queue.len() > head
                        && improves::<_, DILATE>(value, src[queue[queue.len() - 1] * sx])
                    {
                        queue.pop();
                    }
                    queue.push(next);
                }
                next += 1;
            }
            dst[x * channels + channel] = match queue.get(head) {
                Some(&index) => src[index * sx],
                None => src[x * sx],
            };
        }
    }
}

fn write_sliding<T: TensorElement + PartialOrd, const DILATE: bool>(
    input: &Tensor,
    values: &[T],
    offset: usize,
    mut shape: Rows,
    spans: &[Span],
) -> rivet_core::Result<Tensor> {
    let planes = if shape.planar { shape.channels } else { 1 };
    if shape.planar {
        shape.channels = 1;
    }
    let row_len = shape.width * shape.channels;
    let cache_rows: usize = spans.iter().map(|s| s.rows().min(shape.height)).sum();
    let cache_len = row_len
        .checked_mul(cache_rows)
        .ok_or(rivet_core::Error::StorageOutOfBounds)?;
    let mut cached_rows = vec![values[offset]; cache_len];
    let mut best = vec![values[offset]; row_len];
    let mut next_rows = vec![0; spans.len()];
    let mut queue = Vec::with_capacity(shape.width);

    Tensor::from_exact_writer(input.dims(), input.device(), |out| {
        for plane in 0..planes {
            let src = &values[offset + plane * shape.sc..];
            next_rows.fill(0);
            for y in 0..shape.height {
                copy_row(&src[y * shape.sy..], &mut best, shape);
                // Walk spans and rows in tap order. Keeping the center as the
                // initial value also preserves its NaN payload and zero sign.
                let mut cache = &mut cached_rows[..];
                for (&span, next_y) in spans.iter().zip(&mut next_rows) {
                    let capacity = span.rows().min(shape.height);
                    let (ring, rest) = cache.split_at_mut(capacity * row_len);
                    cache = rest;
                    let first = y.saturating_add_signed(span.first).min(shape.height);
                    let end = y.saturating_add_signed(span.end).min(shape.height);
                    // Each input row is filtered once per span group. Adjacent
                    // output rows share any still-active horizontal results.
                    for sy in first.max(*next_y)..end {
                        let slot = (sy % capacity) * row_len;
                        horizontal::<T, DILATE>(
                            &src[sy * shape.sy..],
                            &mut ring[slot..slot + row_len],
                            shape,
                            span,
                            &mut queue,
                        );
                    }
                    *next_y = end;
                    for sy in first..end {
                        let slot = (sy % capacity) * row_len;
                        for (current, &candidate) in
                            best.iter_mut().zip(&ring[slot..slot + row_len])
                        {
                            if improves::<_, DILATE>(candidate, *current) {
                                *current = candidate;
                            }
                        }
                    }
                }
                out.extend_from_slice(&best)?;
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use rivet_core::Device;

    use crate::transforms::filtering::morphology::*;

    #[test]
    fn even_ellipse_preserves_asymmetric_anchor() {
        let input = Tensor::from_vec(
            (0..81).map(|i| u8::from(i == 40)).collect(),
            [9, 9],
            &Device::Cpu,
        )
        .unwrap();
        let config = MorphologicalConfig {
            scale: (4, 6),
            operation: MorphologicalOperation::Dilation,
        };
        let expected = [
            "000000000",
            "000000000",
            "000111000",
            "000111100",
            "000111100",
            "000111100",
            "000111000",
            "000010000",
            "000000000",
        ]
        .concat()
        .bytes()
        .map(|b| b - b'0')
        .collect::<Vec<_>>();
        let out = config.apply(&input, ImageAxisOrder::Hwc).unwrap();
        assert_eq!(out.to_vec::<u8>().unwrap(), expected);
    }

    fn reference(input: &Tensor, axis: ImageAxisOrder, config: MorphologicalConfig) -> Vec<u32> {
        let values = input.to_vec::<f32>().unwrap();
        let (h, w, sy, sx) = match (input.dims(), axis) {
            (&[h, w], _) => (h, w, w, 1),
            (&[_, h, w], ImageAxisOrder::Chw) => (h, w, w, 1),
            (&[h, w, c], ImageAxisOrder::Hwc) => (h, w, w * c, c),
            _ => unreachable!(),
        };
        let (kw, kh) = (config.scale.0 as isize, config.scale.1 as isize);
        let (rx, ry) = (kw / 2, kh / 2);
        let mut taps = Vec::new();
        for dy in -ry..kh - ry {
            let dx = if ry == 0 {
                rx
            } else {
                (rx as f64 * (1.0 - (dy as f64 / ry as f64).powi(2)).sqrt()).round() as isize
            };
            taps.extend(((-dx).max(-rx)..=dx.min(kw - rx - 1)).map(|x| (dy, x)));
        }
        values
            .iter()
            .enumerate()
            .map(|(index, &center)| {
                let y = index / sy % h;
                let x = index / sx % w;
                let base = index - y * sy - x * sx;
                let mut best = center;
                for &(dy, dx) in &taps {
                    if let (Some(y), Some(x)) = (y.checked_add_signed(dy), x.checked_add_signed(dx))
                        && y < h
                        && x < w
                    {
                        let value = values[base + y * sy + x * sx];
                        if match config.operation {
                            MorphologicalOperation::Dilation => value > best,
                            MorphologicalOperation::Erosion => value < best,
                        } {
                            best = value;
                        }
                    }
                }
                best.to_bits()
            })
            .collect()
    }

    #[test]
    fn sliding_matches_taps_for_ellipse_edges_and_float_special_values() {
        let floats = [
            -0.0,
            0.0,
            -1.0,
            1.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_0042),
            f32::from_bits(0x7fc0_0024),
        ];
        let chw = Tensor::from_vec(
            (0..3 * 11 * 15)
                .map(|i| floats[(i * 7 + i / 11 + i / 31) % floats.len()])
                .collect(),
            [3, 11, 15],
            &Device::Cpu,
        )
        .unwrap();
        let gray = chw.get(0).unwrap();
        let sliced = chw.narrow(1, 1, 9).unwrap().narrow(2, 2, 11).unwrap();
        let hwc = sliced.permute(&[1, 2, 0]).unwrap();
        for (tensor, layout) in [
            (gray, ImageAxisOrder::Hwc),
            (sliced, ImageAxisOrder::Chw),
            (hwc.clone(), ImageAxisOrder::Hwc),
            (hwc.contiguous().unwrap(), ImageAxisOrder::Hwc),
        ] {
            for scale in [
                (1, 13),
                (12, 1),
                (2, 3),
                (4, 6),
                (9, 7),
                (14, 12),
                (127, 126),
            ] {
                for operation in [
                    MorphologicalOperation::Erosion,
                    MorphologicalOperation::Dilation,
                ] {
                    let config = MorphologicalConfig { scale, operation };
                    let sliding = config.apply(&tensor, layout).unwrap();
                    assert_eq!(
                        reference(&tensor, layout, config),
                        sliding
                            .to_vec::<f32>()
                            .unwrap()
                            .into_iter()
                            .map(f32::to_bits)
                            .collect::<Vec<_>>(),
                        "{scale:?} {layout:?} {operation:?}",
                    );
                }
            }
        }
    }
}
