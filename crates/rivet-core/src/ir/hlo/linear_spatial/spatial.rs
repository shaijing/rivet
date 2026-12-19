//! Fold is the scatter-add adjoint of unfold. For resize and adaptive pooling,
//! generate only per-axis geometry, never an image-sized host index table.

use crate::DType::{F64, I64};
use crate::SpatialLayout::ChannelsLast;
use crate::ir::hlo::linear_spatial::*;
use crate::{GridPadding, GridSampleOptions, ResizeMode, ResizeOptions};

impl LoweringCall<'_, '_> {
    pub(crate) fn image(self) -> Result<()> {
        let input = &self.shapes[self.step.inputs[0]];
        let d = self.specs[self.step.inputs[0]].dtype;
        let out = &self.shapes[self.step.results.start];
        let ty = self.types[self.step.results.start];
        let b = &mut *self.b;
        let x = self.args[0];
        let id = self.step.op;
        let y = match self.step.params {
            OpParams::Fold { .. } | OpParams::Fold2d { .. } => {
                b.fold_image(x, input, out, d, &self.step.params)?
            }
            OpParams::Grid { options } => {
                let shape = &self.shapes[self.step.inputs[1]];
                b.sample_image(x, self.args[1], input, shape, out, d, options)?
            }
            _ => {
                let options = match self.step.params {
                    OpParams::Size1d { layout, .. } | OpParams::Size2d { layout, .. } => {
                        ResizeOptions {
                            layout,
                            ..Default::default()
                        }
                    }
                    OpParams::Bilinear {
                        layout,
                        align_corners,
                        ..
                    } => ResizeOptions {
                        layout,
                        align_corners,
                        mode: ResizeMode::Linear,
                        ..Default::default()
                    },
                    OpParams::Resize1d { options, .. } | OpParams::Resize2d { options, .. } => {
                        options
                    }
                    _ => return Err(invalid("expected resize options")),
                };
                if options.mode != ResizeMode::Linear
                    && (options.align_corners || options.antialias)
                {
                    return Err(Error::InvalidArgument {
                        op: "interpolate",
                        reason: "align_corners and antialias require linear interpolation",
                    });
                }
                if options.align_corners && options.antialias {
                    return Err(Error::InvalidArgument {
                        op: "interpolate",
                        reason: "antialias requires pixel-center coordinates",
                    });
                }
                if options.mode == ResizeMode::Linear && !d.is_float() {
                    return Err(Error::UnsupportedDTypeForOp {
                        op: id.name(),
                        dtype: d,
                    });
                }
                let weighted = options.mode == ResizeMode::Linear || id == AdaptiveAvgPool2d;
                let work = if weighted { F64 } else { d };
                let mut y = if weighted { b.wide(x, input) } else { x };
                let mut shape = input.clone();
                let end = shape.len() - usize::from(options.layout == ChannelsLast);
                let axes = if matches!(id, Interpolate1d | UpsampleNearest1d) {
                    1
                } else {
                    2
                };
                for axis in (end - axes..end).rev() {
                    let taps = Taps::new(shape[axis], out[axis], options, id);
                    y = b.resample_axis(y, &shape, axis, taps, work, id)?;
                    shape[axis] = out[axis];
                }
                b.cast(y, work, d, ty)
            }
        };
        self.finish(y, None)
    }
}

struct Taps {
    count: i64,
    size: i64,
    indices: Vec<u64>,
    weights: Vec<u64>,
}
impl Taps {
    fn new(n: i64, m: i64, opts: ResizeOptions, id: OpId) -> Self {
        let mut rows = Vec::new();
        let ratio = n as f64 / m as f64;
        let mut count = 1;
        for j in 0..m {
            let mut row = Vec::new();
            if matches!(id, AdaptiveAvgPool2d | AdaptiveMaxPool2d) {
                let (j, n, m) = (j as u128, n as u128, m as u128);
                let start = j * n / m;
                let end = ((j + 1) * n).div_ceil(m);
                for k in start..end {
                    row.push((k as u64, 1.));
                }
            } else if opts.mode == ResizeMode::Linear {
                let center = if opts.align_corners {
                    if m == 1 {
                        0.
                    } else {
                        j as f64 * (n - 1) as f64 / (m - 1) as f64
                    }
                } else {
                    (j as f64 + 0.5) * ratio - 0.5
                };
                let radius = if opts.antialias { ratio.max(1.) } else { 1. };
                let start = ((center - radius).ceil() as i64).max(0);
                let end = ((center + radius).ceil() as i64).min(n);
                for k in start..end {
                    let weight = 1. - (k as f64 - center).abs() * radius.recip();
                    if weight > 0. {
                        row.push((k as u64, weight));
                    }
                }
            } else {
                let offset = if opts.mode == ResizeMode::NearestExact {
                    n / 2
                } else {
                    0
                };
                row.push((
                    ((j as u128 * n as u128 + offset as u128) / m as u128) as u64,
                    1.,
                ));
            }
            count = count.max(row.len());
            rows.push(row);
        }
        let mut indices = vec![];
        let mut weights = vec![];
        for mut row in rows {
            let total = row.iter().map(|p| p.1).sum::<f64>();
            row.resize(count, (row[0].0, 0.));
            for (index, w) in row {
                indices.push(index);
                if opts.mode == ResizeMode::Linear || id == AdaptiveAvgPool2d {
                    weights.push((w / total).to_bits());
                }
            }
        }
        Self {
            count: count as i64,
            size: m,
            indices,
            weights,
        }
    }
}

impl Lower<'_> {
    // Convert a tuple of broadcasted coordinates to dense row-major offsets.
    fn image_offsets(&mut self, src: &[i64], dst: &[i64], coords: &[(usize, Value)]) -> Value {
        let it = tensor(self.ctx, dst, ElementType::I64);
        let mut offset = self.splat(it, 0);
        for (axis, &len) in src.iter().enumerate() {
            let x = if let Some((_, v)) = coords.iter().find(|(i, _)| *i == axis) {
                *v
            } else {
                emit!(self, IotaOp, it, axis)
            };
            let stride = self.splat(it, len as u64);
            offset = emit!(self, MultiplyOp, offset, stride, it);
            offset = emit!(self, AddOp, offset, x, it);
        }
        offset
    }

    fn resample_axis(
        &mut self,
        x: Value,
        src: &[i64],
        axis: usize,
        taps: Taps,
        d: DType,
        id: OpId,
    ) -> Result<Value> {
        let mut shape = src.to_vec();
        shape[axis] = taps.size;
        let len = shape.len();
        shape.push(taps.count);
        let dims = [taps.size, taps.count];
        let table = tensor(self.ctx, &dims, ElementType::I64);
        let idx = emit!(self, ConstantOp, table, taps.indices, false);
        let it = tensor(self.ctx, &shape, ElementType::I64);
        let idx = emit!(self, BroadcastInDimOp, idx, it, vec![axis, len]);
        let offsets = self.image_offsets(src, &shape, &[(axis, idx)]);
        let mut y = self.flat_gather(x, src.iter().product(), offsets, &shape, d);
        if taps.count == 1 {
            let ty = tensor(self.ctx, &shape[..len], element(d));
            return Ok(emit!(self, ReshapeOp, y, ty));
        }
        if !taps.weights.is_empty() {
            let ty = y.get_type(self.ctx);
            let table = tensor(self.ctx, &dims, ElementType::F64);
            let w = emit!(self, ConstantOp, table, taps.weights, false);
            let w = emit!(self, BroadcastInDimOp, w, ty, vec![axis, len]);
            // Suppress padded taps before multiplying to avoid infinity * zero.
            let zero = self.splat(ty, 0);
            let active = self.cmp(w, zero, F64, Dir::Gt)?;
            y = emit!(self, SelectOp, active, y, zero, ty);
            y = emit!(self, MultiplyOp, y, w, ty);
        }
        self.reduce(
            y,
            &shape,
            d,
            &[len],
            if id == AdaptiveMaxPool2d { Max } else { Sum },
        )
    }

    fn fold_image(
        &mut self,
        x: Value,
        src: &[i64],
        dst: &[i64],
        d: DType,
        p: &OpParams,
    ) -> Result<Value> {
        let result = tensor(self.ctx, dst, element(d));
        let count = src.iter().product::<i64>();
        let size = dst.iter().product::<i64>();
        if let OpParams::Fold2d { options, .. } = p
            && (options.groups != 1 || options.output_padding != [0, 0])
        {
            return Err(Error::InvalidArgument {
                op: "fold2d",
                reason: "fold requires one group and zero output padding",
            });
        }
        if count == 0 || size == 0 {
            return Ok(self.splat(result, 0));
        }
        let offsets = match *p {
            OpParams::Fold { dim, step, .. } => {
                let axis = crate::tensor::resolve_axis(dim, dst.len())?;
                let ty = tensor(self.ctx, src, ElementType::I64);
                let i = emit!(self, IotaOp, ty, axis);
                let k = emit!(self, IotaOp, ty, dst.len());
                let step = self.splat(ty, step as u64);
                let i = emit!(self, MultiplyOp, i, step, ty);
                let pos = emit!(self, AddOp, i, k, ty);
                self.image_offsets(dst, src, &[(axis, pos)])
            }
            OpParams::Fold2d {
                output_size,
                kernel_size,
                options,
            } => {
                let rank = src.len();
                let c = src[rank - 2] / kernel_size[0] as i64 / kernel_size[1] as i64;
                let mut shape = src[..rank - 2].to_vec();
                shape.extend([c, kernel_size[0] as i64, kernel_size[1] as i64]);
                for i in 0..2 {
                    shape.push(crate::tensor::ops::window_len(
                        output_size[i],
                        kernel_size[i],
                        options.stride[i],
                        options.padding[i],
                        options.dilation[i],
                        false,
                        0,
                    )? as i64);
                }
                let ty = tensor(self.ctx, &shape, ElementType::I64);
                let zero = self.splat(ty, 0);
                let start = rank - 2 + usize::from(options.layout != ChannelsLast);
                let channel = if options.layout == ChannelsLast {
                    dst.len() - 1
                } else {
                    rank - 2
                };
                let mut coords = vec![(channel, emit!(self, IotaOp, ty, rank - 2))];
                let mut bad = self.cmp(zero, zero, I64, Dir::Ne)?;
                for i in 0..2 {
                    let k = emit!(self, IotaOp, ty, rank - 1 + i);
                    let pos = emit!(self, IotaOp, ty, rank + 1 + i);
                    let stride = self.splat(ty, options.stride[i] as u64);
                    let pad = self.splat(ty, options.padding[i] as u64);
                    let dilation = self.splat(ty, options.dilation[i] as u64);
                    let pos = emit!(self, MultiplyOp, pos, stride, ty);
                    let k = emit!(self, MultiplyOp, k, dilation, ty);
                    let pos = emit!(self, AddOp, pos, k, ty);
                    let pos = emit!(self, SubtractOp, pos, pad, ty);
                    let limit = self.splat(ty, output_size[i] as u64);
                    let low = self.cmp(pos, zero, I64, Dir::Lt)?;
                    let high = self.cmp(pos, limit, I64, Dir::Ge)?;
                    let mask = bad.get_type(self.ctx);
                    bad = emit!(self, OrOp, bad, low, mask);
                    bad = emit!(self, OrOp, bad, high, mask);
                    coords.push((start + i, pos));
                }
                let indices = self.image_offsets(dst, &shape, &coords);
                // StableHLO scatter drops out-of-bounds updates.
                let skip = self.splat(ty, size as u64);
                emit!(self, SelectOp, bad, skip, indices, ty)
            }
            _ => unreachable!(),
        };
        let it = tensor(self.ctx, &[count], ElementType::I64);
        let offsets = emit!(self, ReshapeOp, offsets, it);
        let ty = tensor(self.ctx, &[count], element(d));
        let values = emit!(self, ReshapeOp, x, ty);
        let ty = tensor(self.ctx, &[size], element(d));
        let base = self.splat(ty, 0);
        let sum = self.flat_scatter(base, offsets, values, d, Sum)?;
        Ok(emit!(self, ReshapeOp, sum, result))
    }
}

impl Lower<'_> {
    fn grid_coordinate(&mut self, v: Value, n: i64, o: GridSampleOptions) -> Result<Value> {
        let ty = v.get_type(self.ctx);
        let nan = self.cmp(v, v, F64, Dir::Ne)?;
        let minus_one = self.number(ty, F64, -1.);
        let v = emit!(self, SelectOp, nan, minus_one, v, ty);
        let one = self.number(ty, F64, 1.);
        let two = self.number(ty, F64, 2.);
        let mut t = emit!(self, AddOp, v, one, ty);
        let zero = self.splat(ty, 0);
        if o.padding == GridPadding::Reflection {
            let four = self.number(ty, F64, 4.);
            let phase = emit!(self, RemainderOp, t, four, ty);
            let negative = self.cmp(phase, zero, F64, Dir::Lt)?;
            let positive = emit!(self, AddOp, phase, four, ty);
            let phase = emit!(self, SelectOp, negative, positive, phase, ty);
            let delta = emit!(self, SubtractOp, phase, two, ty);
            let dist = emit!(self, AbsOp, delta, ty);
            t = emit!(self, SubtractOp, two, dist, ty);
        }
        let scale = self.number(ty, F64, (n - i64::from(o.align_corners)) as f64);
        t = emit!(self, MultiplyOp, t, scale, ty);
        if !o.align_corners {
            t = emit!(self, SubtractOp, t, one, ty);
        }
        t = emit!(self, DivideOp, t, two, ty);
        if o.padding != GridPadding::Zeros {
            let max = self.number(ty, F64, (n - 1) as f64);
            t = emit!(self, ClampOp, zero, t, max, ty);
        }
        Ok(t)
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_image(
        &mut self,
        x: Value,
        grid: Value,
        src: &[i64],
        g: &[i64],
        out: &[i64],
        d: DType,
        o: GridSampleOptions,
    ) -> Result<Value> {
        if o.mode == ResizeMode::NearestExact {
            return Err(Error::InvalidArgument {
                op: "grid_sample_2d",
                reason: "expected nearest or bilinear",
            });
        }
        let result = tensor(self.ctx, out, element(d));
        if out.contains(&0) {
            return Ok(self.splat(result, 0));
        }
        let rank = src.len();
        let start = rank - 2 - usize::from(o.layout == ChannelsLast);
        let channel = if o.layout == ChannelsLast {
            rank - 1
        } else {
            start - 1
        };
        let ft = tensor(self.ctx, out, ElementType::F64);
        let it = tensor(self.ctx, out, ElementType::I64);
        let zero = self.splat(ft, 0);
        let one = self.number(ft, F64, 1.);
        let mut axes = Vec::new();
        let grid = self.wide(grid, g);
        for i in 0..2 {
            let k = 1 - i as i64;
            let v = self.range(grid, g, rank - 1, k, k + 1, F64);
            let reduced = tensor(self.ctx, &g[..rank - 1], ElementType::F64);
            let v = emit!(self, ReshapeOp, v, reduced);
            let v = self.grid_coordinate(v, src[start + i], o)?;
            let dims = (0..rank).filter(|&axis| axis != channel).collect();
            let v = emit!(self, BroadcastInDimOp, v, ft, dims);
            let taps = if o.mode == ResizeMode::Nearest {
                vec![(emit!(self, RoundNearestEvenOp, v, ft), one)]
            } else {
                let low = emit!(self, FloorOp, v, ft);
                let high = emit!(self, AddOp, low, one, ft);
                let frac = emit!(self, SubtractOp, v, low, ft);
                let remain = emit!(self, SubtractOp, one, frac, ft);
                vec![(low, remain), (high, frac)]
            };
            let limit = self.number(ft, F64, src[start + i] as f64);
            let mut coords = vec![];
            for (pos, w) in taps {
                let lo = self.cmp(pos, zero, F64, Dir::Ge)?;
                let hi = self.cmp(pos, limit, F64, Dir::Lt)?;
                let active = self.cmp(w, zero, F64, Dir::Gt)?;
                let mask = lo.get_type(self.ctx);
                let valid = emit!(self, AndOp, lo, hi, mask);
                let valid = emit!(self, AndOp, valid, active, mask);
                let safe = emit!(self, SelectOp, valid, pos, zero, ft);
                let index = emit!(self, ConvertOp, safe, it);
                coords.push((index, w, valid));
            }
            axes.push(coords);
        }
        let mut sum = zero;
        for &(iy, wy, vy) in &axes[0] {
            for &(ix, wx, vx) in &axes[1] {
                let valid = emit!(self, AndOp, vx, vy, vx.get_type(self.ctx));
                let offsets = self.image_offsets(src, out, &[(start, iy), (start + 1, ix)]);
                let y = self.flat_gather(x, src.iter().product(), offsets, out, d);
                let y = self.wide(y, out);
                let w = emit!(self, MultiplyOp, wx, wy, ft);
                let v = emit!(self, MultiplyOp, y, w, ft);
                let v = emit!(self, SelectOp, valid, v, zero, ft);
                sum = emit!(self, AddOp, sum, v, ft);
            }
        }
        Ok(self.cast(sum, F64, d, result))
    }
}
