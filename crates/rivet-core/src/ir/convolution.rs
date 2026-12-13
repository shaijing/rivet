//! Decompose spatial cross-correlation into fixed reads and grouped matrix
//! products. The coordinate tables are shared by all images and channels.
use super::{Expr, IndexAction, Primitive};
use crate::cpu_backend::spatial::forward_len;
use crate::{ConvOptions, Device, Error, Result, Shape, SpatialLayout, Tensor};
use std::ops::Range;

fn invalid(reason: &'static str) -> Error {
    Error::InvalidArgument {
        op: "conv2d",
        reason,
    }
}

#[derive(Clone, Copy)]
struct Axis {
    size: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    output: usize,
}

impl Axis {
    fn new(size: usize, kernel: usize, opts: ConvOptions<2>, i: usize) -> Result<Self> {
        if size == 0 {
            return Err(invalid("input spatial dimensions must be positive"));
        }
        let (stride, padding, dilation) = (opts.stride[i], opts.padding[i], opts.dilation[i]);
        let output = forward_len(size, kernel, stride, padding, dilation)?;
        Ok(Self {
            size,
            kernel,
            stride,
            padding,
            dilation,
            output,
        })
    }

    // Partition output coordinates by their valid kernel range. Interior
    // windows form a single product. Skipping out-of-image taps also avoids
    // multiplying a padded zero by a non-finite coefficient or cotangent.
    fn tiles(self) -> Vec<(Range<usize>, Range<usize>)> {
        if self.padding == 0 {
            return vec![(0..self.output, 0..self.kernel)];
        }
        let mut tiles = Vec::new();
        let mut dst = 0;
        while dst < self.output {
            let start = dst * self.stride;
            let bound = |stop: usize| {
                stop.saturating_sub(start)
                    .div_ceil(self.dilation)
                    .min(self.kernel)
            };
            let taps = bound(self.padding)..bound(self.padding + self.size);
            // Each clipped bound decreases when the preceding tap reaches
            // the image edge. Jump directly there, even for very large pads.
            let until = |edge: usize, count: usize| {
                if count == 0 {
                    self.output
                } else {
                    (edge - (count - 1) * self.dilation).div_ceil(self.stride)
                }
            };
            let next = self
                .output
                .min(until(self.padding, taps.start))
                .min(until(self.padding + self.size, taps.end));
            if !taps.is_empty() {
                tiles.push((dst..next, taps));
            }
            dst = next;
        }
        tiles
    }

    fn source(self, out: usize, k: usize) -> usize {
        out * self.stride + k * self.dilation - self.padding
    }
}

fn product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::ShapeElementCountOverflow)
}

fn positions(y: Range<usize>, x: Range<usize>, width: usize) -> Result<Tensor> {
    let len = product(y.len(), x.len())?;
    Tensor::from_exact_writer(len, &Device::Cpu, |out| {
        for i in y {
            for j in x.clone() {
                out.write_next((i * width + j) as i64)?;
            }
        }
        Ok(())
    })
}

impl Expr {
    /// Cross-correlate a CHW/NCHW or HWC/NHWC input with OIHW weights.
    /// Spatial padding is symmetric. Groups partition both channel axes.
    pub fn conv2d(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        options: ConvOptions<2>,
    ) -> Result<Self> {
        for peer in std::iter::once(weight).chain(bias) {
            if !self.trace.ptr_eq(&peer.trace) {
                return Err(invalid("expression belongs to a different trace"));
            }
            if self.spec.dtype != peer.spec.dtype {
                return Err(Error::DTypeMismatch {
                    lhs: self.spec.dtype,
                    rhs: peer.spec.dtype,
                });
            }
        }
        if options.output_padding != [0, 0] {
            return Err(invalid("output_padding requires a transposed convolution"));
        }
        let last = options.layout == SpatialLayout::ChannelsLast;
        let dims = self.spec.shape.dims();
        let (n, c, h, w) = match (dims, last) {
            (&[c, h, w], false) => (1, c, h, w),
            (&[h, w, c], true) => (1, c, h, w),
            (&[n, c, h, w], false) => (n, c, h, w),
            (&[n, h, w, c], true) => (n, c, h, w),
            _ => {
                return Err(invalid(
                    "expected a three- or four-dimensional image tensor",
                ));
            }
        };
        let [o, per_input, kh, kw] = *weight.spec.shape.dims() else {
            return Err(Error::InvalidRank {
                expected: 4,
                actual: weight.spec.shape.rank(),
            });
        };
        let g = options.groups;
        if g == 0
            || c == 0
            || o == 0
            || !c.is_multiple_of(g)
            || !o.is_multiple_of(g)
            || per_input != c / g
        {
            return Err(invalid("weight channels mismatch for groups"));
        }
        if bias.is_some_and(|b| b.spec.shape.dims() != [o]) {
            return Err(invalid("bias must contain one value per output channel"));
        }
        let y = Axis::new(h, kh, options, 0)?;
        let x = Axis::new(w, kw, options, 1)?;
        let (oh, ow) = (y.output, x.output);
        let shape = if last { [n, oh, ow, o] } else { [n, o, oh, ow] };
        let result = &shape[usize::from(dims.len() == 3)..];
        if n == 0 {
            return self.reshape(result);
        }
        super::TensorSpec::new(shape, self.spec.dtype, self.spec.device.clone())?;
        let image = if last {
            self.reshape([n, h, w, c])?.permute(&[0, 3, 1, 2])?
        } else {
            self.clone()
        };
        let pixels = image.reshape([n, g, per_input, product(h, w)?])?;
        let kernel = weight.reshape([g, o / g, per_input, product(kh, kw)?])?;
        let full = Shape::from([n, g, o / g, product(oh, ow)?]);
        let mut total: Option<Self> = None;
        let columns = x.tiles();
        for (rows, ky) in y.tiles() {
            for (cols, kx) in &columns {
                let taps = product(ky.len(), kx.len())?;
                let area = product(rows.len(), cols.len())?;
                let inner = product(per_input, taps)?;
                let weight = if taps == kh * kw {
                    kernel.clone()
                } else {
                    kernel.index_select(&positions(ky.clone(), kx.clone(), kw)?, 3)?
                }
                .reshape([g, o / g, inner])?;
                // The same spatial index vector serves every input channel.
                let ids = Tensor::from_exact_writer(product(taps, area)?, &Device::Cpu, |out| {
                    for i in ky.clone() {
                        for j in kx.clone() {
                            for r in rows.clone() {
                                let offset = y.source(r, i) * w;
                                for col in cols.clone() {
                                    out.write_next((offset + x.source(col, j)) as i64)?;
                                }
                            }
                        }
                    }
                    Ok(())
                })?;
                let patches = pixels.index_select(&ids, 3)?.reshape([n, g, inner, area])?;
                let mut tile = weight.matmul(&patches)?;
                if area != oh * ow {
                    let dest = positions(rows.clone(), cols.clone(), ow)?;
                    let placement = IndexAction::new(&full, &dest, 3, true)?.transpose();
                    tile = tile.bind(Primitive::Index(placement), &[&tile])?;
                }
                total = Some(match total {
                    Some(previous) => previous.add(&tile)?,
                    None => tile,
                });
            }
        }
        let mut values = match total {
            Some(t) => t.reshape([n, o, oh, ow])?,
            None => self.scalar(0.)?.broadcast_as([n, o, oh, ow])?,
        };
        if let Some(b) = bias {
            values = values.add(&b.reshape([1, o, 1, 1])?)?;
        }
        if last {
            values = values.permute(&[0, 2, 3, 1])?;
        }
        if dims.len() == 3 {
            values.reshape(result)
        } else {
            Ok(values)
        }
    }
}
