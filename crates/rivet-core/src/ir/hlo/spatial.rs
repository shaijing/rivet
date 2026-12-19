//! Spatial operations use canonical OI... kernels for both activation layouts.

use stablehlo::attributes::{ConvDimensionNumbersAttr, Precision};

use crate::ir::hlo::*;
use crate::{ConvOptions, PadMode, SpatialLayout};

impl Lower<'_> {
    pub(super) fn convolution<const N: usize>(
        &mut self,
        args: &[Value],
        w: &[i64],
        out: &[i64],
        d: DType,
        options: &ConvOptions<N>,
        transposed: bool,
    ) -> Result<Value> {
        let batched = out.len() == N + 2;
        let shape = if batched {
            out.to_vec()
        } else {
            [&[1][..], out].concat()
        };
        let ty = tensor(self.ctx, &shape, element(d));
        let mut x = args[0];
        if !batched {
            let input = x
                .get_type(self.ctx)
                .deref(self.ctx)
                .downcast_ref::<TensorType>()
                .expect("tensor")
                .dimensions
                .clone();
            let input = tensor(self.ctx, &[&[1][..], &input].concat(), element(d));
            x = emit!(self, ReshapeOp, x, input);
        }
        let last = options.layout == SpatialLayout::ChannelsLast;
        let channel = if last { N + 1 } else { 1 };
        let spatial: Vec<i64> = (1..N + 2)
            .filter(|&i| i != channel)
            .map(|i| i as i64)
            .collect();
        let mut kernel = args[1];
        let groups = options.groups as i64;
        if transposed {
            // [G*I,O,K...] -> [G*O,I,K...]. Dilating the input inserts
            // zeros between samples, and reversing the kernel gives the adjoint.
            let grouped = [&[groups, w[0] / groups, w[1]][..], &w[2..]].concat();
            let gty = tensor(self.ctx, &grouped, element(d));
            let grouped_x = emit!(self, ReshapeOp, kernel, gty);
            let mut perm: Vec<_> = (0..N + 3).collect();
            perm.swap(1, 2);
            let mut swapped = grouped;
            swapped.swap(1, 2);
            let sty = tensor(self.ctx, &swapped, element(d));
            let t = emit!(self, TransposeOp, grouped_x, sty, perm);
            let packed = [&[groups * w[1], w[0] / groups][..], &w[2..]].concat();
            let kty = tensor(self.ctx, &packed, element(d));
            kernel = emit!(self, ReshapeOp, t, kty);
            kernel = emit!(self, ReverseOp, kernel, kty, (2..N + 2).collect());
        }
        let strides = options.stride.map(|s| s as u64).to_vec();
        let padding = (0..N)
            .flat_map(|i| {
                let pad = options.padding[i] as i64;
                if transposed {
                    let lo = (w[i + 2] - 1) * options.dilation[i] as i64 - pad;
                    [lo, lo + options.output_padding[i] as i64]
                } else {
                    [pad, pad]
                }
            })
            .collect();
        let config = ConvolutionOptions {
            dimensions: ConvDimensionNumbersAttr {
                input_batch_dimension: 0,
                input_feature_dimension: channel as i64,
                input_spatial_dimensions: spatial.clone(),
                kernel_input_feature_dimension: 1,
                kernel_output_feature_dimension: 0,
                kernel_spatial_dimensions: (2..N as i64 + 2).collect(),
                output_batch_dimension: 0,
                output_feature_dimension: channel as i64,
                output_spatial_dimensions: spatial,
            },
            strides: if transposed {
                vec![1; N]
            } else {
                strides.clone()
            },
            padding,
            lhs_dilation: if transposed { strides } else { vec![1; N] },
            rhs_dilation: options.dilation.map(|s| s as u64).to_vec(),
            feature_group_count: groups as u64,
            batch_group_count: 1,
            window_reversal: vec![false; N],
            precision: vec![Precision::Default; 2],
        };
        // stablehlo 0.4 checks the per-group kernel input extent for
        // divisibility by groups. Split only shapes rejected by that check.
        let inputs_per_group = if transposed { w[0] / groups } else { w[1] };
        let mut y = if inputs_per_group % groups == 0 {
            emit!(self, ConvolutionOp, x, kernel, ty, config)
        } else {
            let mut config = config;
            config.feature_group_count = 1;
            let mut part = shape.clone();
            part[channel] /= groups;
            let t = tensor(self.ctx, &part, element(d));
            let mut results = Vec::new();
            for i in 0..groups {
                let input = self.axis_slice(x, d, channel, i * inputs_per_group, inputs_per_group);
                let weights = self.axis_slice(kernel, d, 0, i * part[channel], part[channel]);
                results.push(emit!(
                    self,
                    ConvolutionOp,
                    input,
                    weights,
                    t,
                    config.clone()
                ));
            }
            emit!(self, ConcatenateOp, results, ty, channel)
        };
        if let Some(&bias) = args.get(2) {
            let b = emit!(self, BroadcastInDimOp, bias, ty, vec![channel]);
            y = emit!(self, AddOp, y, b, ty);
        }
        if !batched {
            let result = tensor(self.ctx, out, element(d));
            y = emit!(self, ReshapeOp, y, result);
        }
        Ok(y)
    }

    pub(super) fn padding(
        &mut self,
        x: Value,
        input: &[i64],
        d: DType,
        ty: TypeHandle,
        p: &OpParams,
    ) -> Result<Value> {
        self.padding_with_fill(x, input, d, ty, p, None)
    }

    pub(super) fn padding_with_fill(
        &mut self,
        mut x: Value,
        input: &[i64],
        d: DType,
        ty: TypeHandle,
        p: &OpParams,
        fill: Option<Value>,
    ) -> Result<Value> {
        let rank = input.len();
        let mut widths = vec![(0, 0); rank];
        let mut bits = 0;
        let mode = match p {
            OpParams::Pad { padding, mode } => {
                widths[rank - padding.len()..].copy_from_slice(padding);
                *mode
            }
            OpParams::PadConstant { padding, value } => {
                if value.dtype() != d {
                    return Err(invalid("padding dtype mismatch"));
                }
                bits = scalar_bits(*value);
                widths[rank - padding.len()..].copy_from_slice(padding);
                PadMode::Zero
            }
            OpParams::PadAxis { dim, left, right } => {
                widths[crate::tensor::resolve_axis(*dim, rank)?] = (*left, *right);
                PadMode::Edge
            }
            _ => return Err(invalid("expected padding")),
        };
        if mode == PadMode::Zero {
            let (lo, hi) = widths
                .into_iter()
                .map(|(l, r)| (l as i64, r as i64))
                .unzip();
            let scalar = tensor(self.ctx, &[], element(d));
            let fill = fill.unwrap_or_else(|| self.splat(scalar, bits));
            return Ok(emit!(self, PadOp, x, fill, ty, lo, hi, vec![0; rank]));
        }
        let mut shape = input.to_vec();
        for (axis, (left, right)) in widths.into_iter().enumerate() {
            if left == 0 && right == 0 {
                continue;
            }
            let n = shape[axis] as usize;
            if n == 0 || mode == PadMode::Reflect && left.max(right) >= n {
                return Err(invalid("invalid padding extent"));
            }
            let mut pieces = Vec::new();
            for (before, size) in [(true, left), (false, right)] {
                if !before {
                    pieces.push(x);
                }
                if size == 0 {
                    continue;
                }
                let len = if mode == PadMode::Edge { 1 } else { size };
                let skip = usize::from(mode == PadMode::Reflect);
                let start = if before { skip } else { n - len - skip };
                let mut lo = vec![0; rank];
                let mut hi: Vec<_> = shape.iter().map(|&v| v as u64).collect();
                lo[axis] = start as u64;
                hi[axis] = (start + len) as u64;
                let mut part = shape.clone();
                part[axis] = len as i64;
                let slice_ty = tensor(self.ctx, &part, element(d));
                let slice = emit!(self, SliceOp, x, slice_ty, lo, hi, vec![1; rank]);
                pieces.push(if mode == PadMode::Reflect {
                    emit!(self, ReverseOp, slice, slice_ty, vec![axis])
                } else {
                    part[axis] = size as i64;
                    let t = tensor(self.ctx, &part, element(d));
                    emit!(self, BroadcastInDimOp, slice, t, (0..rank).collect())
                });
            }
            shape[axis] += (left + right) as i64;
            let t = tensor(self.ctx, &shape, element(d));
            x = emit!(self, ConcatenateOp, pieces, t, axis);
        }
        Ok(x)
    }
}

impl Lower<'_> {
    pub(super) fn pool(
        &mut self,
        x: Value,
        p: &OpParams,
        d: DType,
        out: &[i64],
        ty: TypeHandle,
    ) -> Result<Value> {
        let (opts, avg) = match p {
            OpParams::AvgPool {
                options,
                count_include_pad,
            } => (options, Some(*count_include_pad)),
            OpParams::MaxPool { options } => (options, None),
            _ => return Err(invalid("expected pooling options")),
        };
        let rank = out.len();
        let start = rank
            - if opts.layout == SpatialLayout::ChannelsLast {
                3
            } else {
                2
            };
        let mut window = vec![1; rank];
        let mut strides = vec![1; rank];
        let mut padding = vec![0; 2 * rank];
        for i in 0..2 {
            window[start + i] = opts.kernel_size[i] as u64;
            strides[start + i] = opts.stride[i] as u64;
            padding[2 * (start + i)..2 * (start + i) + 2].fill(opts.padding[i] as i64);
        }
        let config = ReduceWindowOptions {
            strides,
            padding,
            base_dilations: vec![1; rank],
            window_dilations: vec![1; rank],
        };
        let work = if avg.is_some() { DType::F64 } else { d };
        let kind = if avg.is_some() { OpId::Sum } else { OpId::Max };
        let result = tensor(self.ctx, out, element(work));
        let scalar = tensor(self.ctx, &[], element(work));
        let init = self.identity(scalar, work, kind);
        let reduce = |b: &mut Self, input| -> Result<Value> {
            let op =
                ReduceWindowOp::new(b.ctx, vec![input], vec![init], vec![result], window.clone())
                    .with_window_options(b.ctx, config.clone());
            let block = BasicBlock::new(b.ctx, None, vec![scalar, scalar]);
            block.insert_at_back(op.reducer_region(b.ctx), b.ctx);
            b.reducer_body(block, scalar, work, kind)?;
            Ok(b.push(op))
        };
        let Some(include) = avg else {
            return reduce(self, x);
        };
        let dims = x
            .get_type(self.ctx)
            .deref(self.ctx)
            .downcast_ref::<TensorType>()
            .expect("ranked tensor")
            .dimensions
            .clone();
        let wide = self.wide(x, &dims);
        let sum = reduce(self, wide)?;
        let count = if include || opts.padding == [0, 0] {
            self.number(
                result,
                work,
                opts.kernel_size.iter().product::<usize>() as f64,
            )
        } else {
            let ones = self.number(wide.get_type(self.ctx), work, 1.);
            reduce(self, ones)?
        };
        let y = emit!(self, DivideOp, sum, count, result);
        Ok(if result == ty {
            y
        } else {
            emit!(self, ConvertOp, y, ty)
        })
    }
}
