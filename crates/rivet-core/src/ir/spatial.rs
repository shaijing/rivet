//! Static spatial maps. Windows and interpolation tables are shared by all
//! channels and batches. The value graph stays differentiable in both directions.
use super::{Expr, IndexAction, Primitive, array::ids, invalid};
use crate::cpu_backend::spatial::{adaptive_range, forward_len, nearest, pool_range, taps};
use crate::{
    ConvOptions, DType, Device, Error, Pool2dOptions, ResizeMode, ResizeOptions, Result, Shape,
    SpatialLayout, Tensor,
};

fn product(dims: &[usize]) -> Result<usize> {
    crate::shape::checked_element_count(dims)
}
fn table(values: Vec<i64>) -> Result<Tensor> {
    let len = values.len();
    Tensor::from_vec(values, len, &Device::Cpu)
}
impl Expr {
    fn signal_axis(&self, layout: SpatialLayout) -> Result<usize> {
        let rank = self.dims().len();
        if !matches!(rank, 2 | 3) {
            return Err(invalid("expected rank two or three signal"));
        }
        Ok(rank
            - if layout == SpatialLayout::ChannelsFirst {
                1
            } else {
                2
            })
    }
    fn spatial_axes(&self, layout: SpatialLayout) -> Result<[usize; 2]> {
        let rank = self.dims().len();
        if !matches!(rank, 3 | 4) {
            return Err(invalid("expected rank three or four image"));
        }
        let a = rank
            - if layout == SpatialLayout::ChannelsFirst {
                2
            } else {
                3
            };
        if self.dim(a)? == 0 || self.dim(a + 1)? == 0 {
            return Err(invalid("empty spatial dimensions"));
        }
        Ok([a, a + 1])
    }

    // One sparse column per contributing tap. Use a selection to ignore
    // missing taps so zero weights cannot introduce NaNs from nearby pixels.
    fn resample(&self, dim: usize, size: usize, options: ResizeOptions) -> Result<Self> {
        let n = self.dim(dim)?;
        if n == 0 || size == 0 {
            return Err(invalid("resize lengths must be positive"));
        }
        if options.mode != ResizeMode::Linear {
            if options.align_corners || options.antialias {
                return Err(invalid("nearest does not take alignment or antialias"));
            }
            let exact = options.mode == ResizeMode::NearestExact;
            let positions = (0..size)
                .map(|j| nearest(j, n, size, exact) as i64)
                .collect();
            return self.index_select(&table(positions)?, dim);
        }
        if options.align_corners && options.antialias {
            return Err(invalid("antialias requires pixel-center coordinates"));
        }
        if !self.spec.dtype.is_float() {
            return Err(invalid("linear interpolation expects floats"));
        }
        let mut shape = vec![1; self.dims().len()];
        shape[dim] = size;
        let mut columns: Vec<(Vec<i64>, Vec<f64>)> = Vec::new();
        for j in 0..size {
            let total: f64 = taps(j, n, size, options).map(|(_, v)| v).sum();
            for (k, (i, w)) in taps(j, n, size, options).enumerate() {
                if k == columns.len() {
                    columns.push((vec![0; size], vec![0.; size]))
                }
                columns[k].0[j] = i as i64;
                columns[k].1[j] = w / total;
            }
        }
        let x = self.to_dtype(DType::F64)?;
        let mut sum = None::<Self>;
        for (positions, weights) in columns {
            let w = x.constant(&Tensor::from_vec(weights, shape.as_slice(), &Device::Cpu)?)?;
            let selected = x.index_select(&table(positions)?, dim)?;
            let term = w.where_cond(&selected, &x.scalar(0.)?)?.mul(&w)?;
            sum = Some(match sum {
                Some(y) => y.add(&term)?,
                None => term,
            });
        }
        sum.ok_or_else(|| invalid("empty resize filter"))?
            .to_dtype(self.spec.dtype)
    }
    pub fn interpolate1d(&self, size: usize, options: ResizeOptions) -> Result<Self> {
        self.resample(self.signal_axis(options.layout)?, size, options)
    }
    pub fn interpolate2d(&self, size: [usize; 2], options: ResizeOptions) -> Result<Self> {
        let [a, b] = self.spatial_axes(options.layout)?;
        let x = if options.mode == ResizeMode::Linear {
            self.to_dtype(DType::F64)?
        } else {
            self.clone()
        };
        let out = x
            .resample(a, size[0], options)?
            .resample(b, size[1], options)?;
        if options.mode == ResizeMode::Linear {
            out.to_dtype(self.spec.dtype)
        } else {
            Ok(out)
        }
    }
    pub fn upsample_nearest1d(&self, size: usize, layout: SpatialLayout) -> Result<Self> {
        self.interpolate1d(
            size,
            ResizeOptions {
                layout,
                ..Default::default()
            },
        )
    }
    pub fn upsample_nearest2d(&self, size: [usize; 2], layout: SpatialLayout) -> Result<Self> {
        self.interpolate2d(
            size,
            ResizeOptions {
                layout,
                ..Default::default()
            },
        )
    }
    pub fn upsample_bilinear2d(
        &self,
        size: [usize; 2],
        align_corners: bool,
        layout: SpatialLayout,
    ) -> Result<Self> {
        self.interpolate2d(
            size,
            ResizeOptions {
                mode: ResizeMode::Linear,
                layout,
                align_corners,
                antialias: false,
            },
        )
    }

    fn pool_axes(
        &self,
        size: [usize; 2],
        layout: SpatialLayout,
        fixed: Option<Pool2dOptions>,
        average: Option<bool>,
    ) -> Result<Self> {
        let axes = self.spatial_axes(layout)?;
        if size.contains(&0) {
            return Err(invalid("pooling output must be positive"));
        }
        let mut x = if average.is_some() {
            self.to_dtype(DType::F64)?
        } else {
            self.clone()
        };
        // Reduce columns before rows: the leftmost maximum of the first
        // winning row is the first maximum in the flattened window.
        for axis in [1, 0] {
            let dim = axes[axis];
            let n = x.dim(dim)?;
            let windows = (0..size[axis])
                .map(|i| match fixed {
                    Some(opts) => pool_range(n, opts, axis, i),
                    None => adaptive_range(n, size[axis], i),
                })
                .collect::<Vec<_>>();
            let width = windows.iter().map(|w| w.len()).max().unwrap_or(0);
            let mut y = None::<Self>;
            let mut shape = vec![1; x.dims().len()];
            shape[dim] = size[axis];
            for j in 0..width {
                let index = table(
                    windows
                        .iter()
                        .map(|w| (w.start + j).min(w.end - 1) as i64)
                        .collect(),
                )?;
                let mut next = x.index_select(&index, dim)?;
                if average.is_some() && windows.iter().any(|w| j >= w.len()) {
                    let valid = Tensor::from_vec(
                        windows.iter().map(|w| u8::from(j < w.len())).collect(),
                        shape.as_slice(),
                        &Device::Cpu,
                    )?;
                    next = x.constant(&valid)?.where_cond(&next, &x.scalar(0.)?)?;
                }
                y = Some(match y {
                    None => next,
                    Some(prev) if average.is_some() => prev.add(&next)?,
                    Some(prev) => {
                        let take = prev
                            .ne(&prev)?
                            .where_cond(&prev.scalar(1.)?, &prev.ge(&next)?)?;
                        take.where_cond(&prev, &next)?
                    }
                });
            }
            x = y.ok_or_else(|| invalid("empty pooling window"))?;
            if let Some(include) = average {
                let counts = windows
                    .iter()
                    .map(|w| match fixed {
                        Some(o) if include => o.kernel_size[axis] as f64,
                        _ => w.len() as f64,
                    })
                    .collect();
                x = x.div(&x.constant(&Tensor::from_vec::<f64, _>(
                    counts,
                    shape,
                    &Device::Cpu,
                )?)?)?;
            }
        }
        x.to_dtype(self.spec.dtype)
    }
    fn pool(&self, opts: Pool2dOptions, average: Option<bool>) -> Result<Self> {
        let axes = self.spatial_axes(opts.layout)?;
        let mut size = [0; 2];
        for i in 0..2 {
            if opts.padding[i] > opts.kernel_size[i] / 2 {
                return Err(invalid("padding exceeds half the kernel"));
            }
            size[i] = forward_len(
                self.dim(axes[i])?,
                opts.kernel_size[i],
                opts.stride[i],
                opts.padding[i],
                1,
            )?;
        }
        self.pool_axes(size, opts.layout, Some(opts), average)
    }
    pub fn avg_pool2d(&self, opts: Pool2dOptions, include: bool) -> Result<Self> {
        self.pool(opts, Some(include))
    }
    pub fn max_pool2d(&self, opts: Pool2dOptions) -> Result<Self> {
        self.pool(opts, None)
    }
    pub fn adaptive_avg_pool2d(&self, size: [usize; 2], layout: SpatialLayout) -> Result<Self> {
        self.pool_axes(size, layout, None, Some(false))
    }
    pub fn adaptive_max_pool2d(&self, size: [usize; 2], layout: SpatialLayout) -> Result<Self> {
        self.pool_axes(size, layout, None, None)
    }

    pub fn fold(&self, dim: usize, output_size: usize, step: usize) -> Result<Self> {
        let last = self
            .dims()
            .len()
            .checked_sub(1)
            .ok_or_else(|| invalid("fold requires windows"))?;
        if dim >= last {
            return Err(invalid("invalid fold axis"));
        }
        let map = ids(output_size)?.unfold(0, self.dim(last)?, step)?;
        if map.dims()[0] != self.dim(dim)? {
            return Err(invalid("window count mismatch"));
        }
        let mut out = self.dims()[..last].to_vec();
        out[dim] = map.elem_count();
        let x = self.movedim(-1, (dim + 1) as isize)?.reshape(&out[..])?;
        out[dim] = output_size;
        let op = IndexAction::new(&Shape::from(out), &map.flatten_all()?, dim, true)?.transpose();
        x.bind(Primitive::Index(op), &[&x])
    }

    fn fold_columns(
        &self,
        [h, w]: [usize; 2],
        [kh, kw]: [usize; 2],
        [oh, ow]: [usize; 2],
        o: ConvOptions<2>,
    ) -> Result<Self> {
        let (n, d, l) = match *self.dims() {
            [n, d, l] => (n, d, l),
            [d, l] => (1, d, l),
            _ => return Err(invalid("expected rank two or three columns")),
        };
        let taps = product(&[kh, kw])?;
        if taps == 0 || !d.is_multiple_of(taps) || l != product(&[oh, ow])? {
            return Err(invalid("column shape does not match windows"));
        }
        let c = d / taps;
        let mut from = Vec::new();
        let mut to = Vec::new();
        let area = product(&[h, w])?;
        let total = product(&[taps, l])?;
        for ky in 0..kh {
            for kx in 0..kw {
                for y in 0..oh {
                    for x in 0..ow {
                        let iy = y * o.stride[0] + ky * o.dilation[0];
                        let ix = x * o.stride[1] + kx * o.dilation[1];
                        if let (Some(i), Some(j)) =
                            (iy.checked_sub(o.padding[0]), ix.checked_sub(o.padding[1]))
                            && i < h
                            && j < w
                        {
                            from.push(((ky * kw + kx) * l + y * ow + x) as i64);
                            to.push((i * w + j) as i64);
                        }
                    }
                }
            }
        }
        let src = self
            .reshape([n, c, total])?
            .index_select(&table(from)?, 2)?;
        let op = IndexAction::new(&Shape::from([n, c, area]), &table(to)?, 2, true)?.transpose();
        let out = src
            .bind(Primitive::Index(op), &[&src])?
            .reshape([n, c, h, w])?;
        let out = if o.layout == SpatialLayout::ChannelsLast {
            out.permute(&[0, 2, 3, 1])?
        } else {
            out
        };
        if self.dims().len() == 2 {
            out.squeeze(0)
        } else {
            Ok(out)
        }
    }
    pub fn fold2d(
        &self,
        size: [usize; 2],
        kernel: [usize; 2],
        opts: ConvOptions<2>,
    ) -> Result<Self> {
        if size.contains(&0) || opts.groups != 1 || opts.output_padding != [0, 0] {
            return Err(invalid("invalid fold geometry"));
        }
        let mut windows = [0; 2];
        for i in 0..2 {
            windows[i] = forward_len(
                size[i],
                kernel[i],
                opts.stride[i],
                opts.padding[i],
                opts.dilation[i],
            )?
        }
        self.fold_columns(size, kernel, windows, opts)
    }
    pub fn conv_transpose2d(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        opts: ConvOptions<2>,
    ) -> Result<Self> {
        self.spatial_axes(opts.layout)?;
        let single = self.dims().len() == 3;
        let x = if single {
            self.unsqueeze(0)?
        } else {
            self.clone()
        };
        let x = if opts.layout == SpatialLayout::ChannelsLast {
            x.permute(&[0, 3, 1, 2])?
        } else {
            x
        };
        let [n, c, h, w] = *x.dims() else {
            unreachable!()
        };
        let [a, b, kh, kw] = *weight.dims() else {
            return Err(invalid("expected IOHW weights"));
        };
        let g = opts.groups;
        if g == 0 || c == 0 || a != c || b == 0 || !c.is_multiple_of(g) {
            return Err(invalid("invalid grouped convolution channels"));
        }
        let out = product(&[g, b])?;
        if bias.is_some_and(|v| v.dims() != [out]) {
            return Err(invalid("invalid bias"));
        }
        let mut size = [0; 2];
        for i in 0..2 {
            let (s, d, p, k, extra) = (
                opts.stride[i],
                opts.dilation[i],
                opts.padding[i],
                [kh, kw][i],
                opts.output_padding[i],
            );
            if s == 0 || d == 0 || k == 0 || extra >= s.max(d) {
                return Err(invalid("invalid transposed convolution parameters"));
            }
            let extent = product(&[[h, w][i] - 1, s])?
                .checked_add(product(&[k - 1, d])?)
                .and_then(|v| v.checked_add(extra))
                .and_then(|v| v.checked_add(1))
                .ok_or(Error::ShapeElementCountOverflow)?;
            size[i] = extent
                .checked_sub(product(&[2, p])?)
                .filter(|&v| v > 0)
                .ok_or_else(|| invalid("empty convolution output"))?;
        }
        let l = product(&[h, w])?;
        let kernel = weight.reshape([g, c / g, product(&[b, kh, kw])?])?.mt()?;
        let cols = kernel.matmul(&x.reshape([n, g, c / g, l])?)?.reshape([
            n,
            product(&[out, kh, kw])?,
            l,
        ])?;
        let mut y = cols.fold_columns(size, [kh, kw], [h, w], opts)?;
        if let Some(v) = bias {
            y = if opts.layout == SpatialLayout::ChannelsLast {
                y.add(v)?
            } else {
                y.add(&v.reshape([1, out, 1, 1])?)?
            }
        }
        if single { y.squeeze(0) } else { Ok(y) }
    }
    fn signal_conv(
        &self,
        w: &Self,
        b: Option<&Self>,
        o: ConvOptions<1>,
        transpose: bool,
    ) -> Result<Self> {
        let axis = self.signal_axis(o.layout)?;
        let opts = ConvOptions {
            stride: [1, o.stride[0]],
            padding: [0, o.padding[0]],
            dilation: [1, o.dilation[0]],
            output_padding: [0, o.output_padding[0]],
            groups: o.groups,
            layout: o.layout,
        };
        let x = self.unsqueeze(axis)?;
        let w = w.unsqueeze(2)?;
        let y = if transpose {
            x.conv_transpose2d(&w, b, opts)?
        } else {
            x.conv2d(&w, b, opts)?
        };
        y.squeeze(axis)
    }
    pub fn conv1d(&self, w: &Self, b: Option<&Self>, o: ConvOptions<1>) -> Result<Self> {
        self.signal_conv(w, b, o, false)
    }
    pub fn conv_transpose1d(&self, w: &Self, b: Option<&Self>, o: ConvOptions<1>) -> Result<Self> {
        self.signal_conv(w, b, o, true)
    }
}

impl Expr {
    // Build interpolation weights for each output point and input lane.
    // The floor selects the cell and is stopped. Its fractional part
    // retains the grid derivative, including the right derivative at knots.
    fn grid_weights(&self, n: usize, opts: crate::GridSampleOptions) -> Result<Self> {
        use crate::GridPadding;
        let one = self.scalar(1.)?;
        let mut x = self.ne(self)?.where_cond(&self.scalar(-1.)?, self)?;
        if opts.padding == GridPadding::Reflection {
            let t = x.add(&one)?;
            let phase = t.sub(
                &t.mul(&self.scalar(0.25)?)?
                    .floor()?
                    .mul(&self.scalar(4.)?)?,
            )?;
            x = one.sub(&phase.sub(&self.scalar(2.)?)?.abs()?)?;
        }
        let last = (n - 1) as f64;
        let mut pos = if opts.align_corners {
            x.add(&one)?.mul(&self.scalar(last / 2.)?)?
        } else {
            x.add(&one)?.affine(n as f64 / 2., -0.5)?
        };
        if opts.padding != GridPadding::Zeros {
            let zero = self.scalar(0.)?;
            let hi = self.scalar(last)?;
            pos = pos.le(&zero)?.where_cond(&zero, &pos)?;
            pos = pos.ge(&hi)?.where_cond(&hi, &pos)?;
        }
        let lanes = self.constant(&ids(n)?.to_dtype(DType::F64)?)?;
        let left = pos.floor()?;
        let frac = pos.sub(&left)?;
        let right = left.add(&one)?;
        if opts.mode == ResizeMode::Nearest {
            let half = self.scalar(0.5)?;
            let odd = left.sub(&left.mul(&half)?.floor()?.mul(&self.scalar(2.)?)?)?;
            let up = frac.eq(&half)?.where_cond(&odd, &frac.gt(&half)?)?;
            return lanes.eq(&up.where_cond(&right, &left)?);
        }
        if opts.mode != ResizeMode::Linear {
            return Err(invalid("grid expects nearest or bilinear interpolation"));
        }
        lanes.eq(&left)?.where_cond(
            &one.sub(&frac)?,
            &lanes.eq(&right)?.where_cond(&frac, &self.scalar(0.)?)?,
        )
    }
    pub fn grid_sample_2d(&self, grid: &Self, opts: crate::GridSampleOptions) -> Result<Self> {
        self.spatial_axes(opts.layout)?;
        let single = self.dims().len() == 3;
        if self.dims().len() != grid.dims().len()
            || self.spec.dtype != grid.spec.dtype
            || !self.spec.dtype.is_float()
        {
            return Err(invalid("incompatible grid signature"));
        }
        let image = if single {
            self.unsqueeze(0)?
        } else {
            self.clone()
        };
        let last = opts.layout == SpatialLayout::ChannelsLast;
        let image = if last {
            image.permute(&[0, 3, 1, 2])?
        } else {
            image
        };
        let [n, c, h, w] = *image.dims() else {
            unreachable!()
        };
        let grid = if single {
            grid.unsqueeze(0)?
        } else {
            grid.clone()
        };
        let [batch, oh, ow, 2] = *grid.dims() else {
            return Err(invalid("expected grid coordinate pairs"));
        };
        if n != batch {
            return Err(invalid("grid batch mismatch"));
        }
        let points = product(&[oh, ow])?;
        let grid = grid.reshape([n, points, 2])?.to_dtype(DType::F64)?;
        let wx = grid.narrow(2, 0, 1)?.grid_weights(w, opts)?.unsqueeze(1)?;
        let wy = grid.narrow(2, 1, 1)?.grid_weights(h, opts)?.unsqueeze(1)?;
        let cols = wy.matmul(&image.to_dtype(DType::F64)?)?;
        let out = cols
            .mul(&wx)?
            .sum(&[3], false)?
            .reshape([n, c, oh, ow])?
            .to_dtype(self.spec.dtype)?;
        let out = if last {
            out.permute(&[0, 2, 3, 1])?
        } else {
            out
        };
        if single { out.squeeze(0) } else { Ok(out) }
    }
}
