//! Rivet stores real/imaginary pairs. StableHLO transforms the innermost
//! dimension of a real or complex tensor.

use stablehlo::attributes::FftKind;

use crate::FftNorm;
use crate::ir::hlo::*;

impl Lower<'_> {
    pub(super) fn spectral(
        &mut self,
        id: OpId,
        params: &OpParams,
        x: Value,
        input: &[i64],
        out: &[i64],
        d: DType,
    ) -> Result<Value> {
        let OpParams::Fft { dim, n, norm } = *params else {
            return Err(invalid("expected FFT options"));
        };
        let kind = match id {
            OpId::Rfft => FftKind::Rfft,
            OpId::Irfft => FftKind::Irfft,
            OpId::Ifft => FftKind::Ifft,
            _ => FftKind::Fft,
        };
        let pair = matches!(id, OpId::FftComplex | OpId::Ifft | OpId::Irfft);
        let rank = input.len() - usize::from(pair);
        let axis = crate::tensor::resolve_axis(dim, rank)?;
        let n = n.map(|n| n as i64).unwrap_or(if kind == FftKind::Irfft {
            out[axis]
        } else {
            input[axis]
        });
        let len = if kind == FftKind::Irfft { n / 2 + 1 } else { n };
        let mut shape = input.to_vec();
        shape[axis] = len;
        let mut v = x;
        if len < input[axis] {
            v = self.axis_slice(v, d, axis, 0, len);
        } else if len > input[axis] {
            let mut high = vec![0; input.len()];
            high[axis] = len - input[axis];
            let scalar = tensor(self.ctx, &[], element(d));
            let zero = self.splat(scalar, 0);
            let ty = tensor(self.ctx, &shape, element(d));
            v = emit!(
                self,
                PadOp,
                v,
                zero,
                ty,
                vec![0; input.len()],
                high,
                vec![0; input.len()]
            );
        }
        let complex = match d {
            DType::F32 => ElementType::C64,
            DType::F64 => ElementType::C128,
            _ => return Err(invalid("FFT requires F32 or F64")),
        };
        shape.truncate(rank);
        let real = tensor(self.ctx, &shape, element(d));
        if kind != FftKind::Rfft {
            let (re, im) = if pair {
                let a = self.axis_slice(v, d, rank, 0, 1);
                let b = self.axis_slice(v, d, rank, 1, 1);
                (
                    emit!(self, ReshapeOp, a, real),
                    emit!(self, ReshapeOp, b, real),
                )
            } else {
                (v, self.splat(real, 0))
            };
            let ty = tensor(self.ctx, &shape, complex);
            v = emit!(self, ComplexOp, re, im, ty);
        }
        let mut perm: Vec<_> = (0..rank).collect();
        perm.swap(axis, rank - 1);
        shape.swap(axis, rank - 1);
        if axis != rank - 1 {
            let ty = tensor(
                self.ctx,
                &shape,
                if kind == FftKind::Rfft {
                    element(d)
                } else {
                    complex
                },
            );
            v = emit!(self, TransposeOp, v, ty, perm.clone());
        }
        let dest = if kind == FftKind::Irfft {
            element(d)
        } else {
            complex
        };
        shape[rank - 1] = out[axis];
        let ty = tensor(self.ctx, &shape, dest);
        v = emit!(self, FftOp, v, ty, kind, vec![n as u64]);
        if axis != rank - 1 {
            let ty = tensor(self.ctx, &out[..rank], dest);
            v = emit!(self, TransposeOp, v, ty, perm);
        }
        let result = tensor(self.ctx, out, element(d));
        if kind != FftKind::Irfft {
            let ty = tensor(self.ctx, &out[..rank], element(d));
            let mut single = out.to_vec();
            single[rank] = 1;
            let part = tensor(self.ctx, &single, element(d));
            let re = emit!(self, RealOp, v, ty);
            let im = emit!(self, ImagOp, v, ty);
            let parts = vec![
                emit!(self, ReshapeOp, re, part),
                emit!(self, ReshapeOp, im, part),
            ];
            v = emit!(self, ConcatenateOp, parts, result, rank);
        }
        let inverse = matches!(kind, FftKind::Ifft | FftKind::Irfft);
        let n = n as f64;
        let scale = match (norm, inverse) {
            (FftNorm::Backward, _) => return Ok(v),
            (FftNorm::Forward, false) => n.recip(),
            (FftNorm::Forward, true) => n,
            (FftNorm::Ortho, false) => n.sqrt().recip(),
            (FftNorm::Ortho, true) => n.sqrt(),
        };
        let factor = self.number(result, d, scale);
        Ok(emit!(self, MultiplyOp, v, factor, result))
    }
}

impl Lower<'_> {
    pub(super) fn stft(
        &mut self,
        s: &Step,
        args: &[Value],
        shapes: &[Vec<i64>],
        d: DType,
        ty: TypeHandle,
    ) -> Result<Value> {
        let OpParams::Stft { options } = s.params else {
            return Err(invalid("expected STFT options"));
        };
        let out = &shapes[s.results.start];
        if out.contains(&0) {
            return Ok(self.splat(ty, 0));
        }
        let n = options.n_fft;
        let input = &shapes[s.inputs[0]];
        let axis = input.len() - 1;
        let mut signal = args[0];
        let mut dims = input.clone();
        if options.center {
            let pad = n / 2;
            dims[axis] += (2 * pad) as i64;
            let padded = tensor(self.ctx, &dims, element(d));
            signal = self.padding(
                signal,
                input,
                d,
                padded,
                &OpParams::Pad {
                    padding: vec![(pad, pad)],
                    mode: crate::PadMode::Zero,
                },
            )?;
        }
        let base = crate::Layout::contiguous(dims.iter().map(|&n| n as usize).collect::<Vec<_>>());
        let frames = base.as_ref().unfold(axis, n, options.hop_length)?;
        let shape = frames.dims().iter().map(|&n| n as i64).collect::<Vec<_>>();
        let mut x = self.view(
            signal,
            base.shape().checked_elem_count()?,
            frames.as_ref(),
            &shape,
            d,
        )?;
        if let Some(&window) = args.get(1) {
            let width = shapes[s.inputs[1]][0] as usize;
            let offset = (n - width) / 2;
            // Outside the window the sample is zero even for a non-finite signal.
            let samples = self.range(
                x,
                &shape,
                axis + 1,
                offset as i64,
                (offset + width) as i64,
                d,
            );
            let mut narrow = shape.clone();
            narrow[axis + 1] = width as i64;
            let weights = self.broadcast(window, &[width as i64], &narrow, d)?;
            let values = emit!(
                self,
                MultiplyOp,
                samples,
                weights,
                samples.get_type(self.ctx)
            );
            x = self.padding(
                values,
                &narrow,
                d,
                x.get_type(self.ctx),
                &OpParams::Pad {
                    padding: vec![(offset, n - width - offset)],
                    mode: crate::PadMode::Zero,
                },
            )?;
        }
        let mut spectrum = out.clone();
        spectrum.swap(axis, axis + 1);
        let op = if options.onesided {
            OpId::Rfft
        } else {
            OpId::Fft
        };
        let fft = self.spectral(
            op,
            &OpParams::Fft {
                dim: -1,
                n: Some(n),
                norm: options.norm,
            },
            x,
            &shape,
            &spectrum,
            d,
        )?;
        let mut perm: Vec<_> = (0..out.len()).collect();
        perm.swap(axis, axis + 1);
        Ok(emit!(self, TransposeOp, fft, ty, perm))
    }
}
