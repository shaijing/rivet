//! One RustFFT plan and one reusable workspace per operation. Signal lanes
//! can be arbitrarily strided, including zero-stride and overlapping views.
use super::math::FloatElement;
use crate::{DType, Error, FftNorm, Result, StftOptions, Storage, StridedIndex, Tensor, WithDType};
use rustfft::{Fft, FftNum, FftPlanner, num_complex::Complex};
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Transform {
    Real,
    Complex,
    Inverse,
    OneSided,
    InverseReal,
}

impl Transform {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Real => "fft",
            Self::Complex => "fft_complex",
            Self::Inverse => "ifft",
            Self::OneSided => "rfft",
            Self::InverseReal => "irfft",
        }
    }
    pub(crate) fn complex_input(self) -> bool {
        matches!(self, Self::Complex | Self::Inverse | Self::InverseReal)
    }
}

fn workspace<T: FftNum>(len: usize) -> Result<Vec<Complex<T>>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| Error::AllocationFailed {
            bytes: len.saturating_mul(size_of::<Complex<T>>()),
            alignment: align_of::<Complex<T>>(),
        })?;
    values.resize(len, Complex::new(T::zero(), T::zero()));
    Ok(values)
}

struct Runner<T> {
    plan: Arc<dyn Fft<T>>,
    data: Vec<Complex<T>>,
    scratch: Vec<Complex<T>>,
    scale: T,
}

impl<T: FftNum + FloatElement> Runner<T> {
    fn new(n: usize, norm: FftNorm, inverse: bool) -> Result<Self> {
        let data = workspace(n)?;
        let mut planner = FftPlanner::new();
        let plan = if inverse {
            planner.plan_fft_inverse(n)
        } else {
            planner.plan_fft_forward(n)
        };
        let scratch = workspace(plan.get_inplace_scratch_len())?;
        let scale = match (norm, inverse) {
            (FftNorm::Ortho, _) => 1. / (n as f64).sqrt(),
            (FftNorm::Backward, true) | (FftNorm::Forward, false) => 1. / n as f64,
            _ => 1.,
        };
        Ok(Self {
            plan,
            data,
            scratch,
            scale: <T as FloatElement>::from_f64(scale),
        })
    }

    fn run(&mut self, out: &mut [T], base: usize, inner: usize, bins: usize, real: bool) {
        self.plan
            .process_with_scratch(&mut self.data, &mut self.scratch);
        for (i, v) in self.data[..bins].iter().enumerate() {
            let dest = base + i * inner;
            if real {
                out[dest] = v.re * self.scale;
            } else {
                out[2 * dest] = v.re * self.scale;
                out[2 * dest + 1] = v.im * self.scale;
            }
        }
    }
}

fn output<T: WithDType>(
    x: &Tensor,
    shape: Vec<usize>,
    f: impl FnOnce(&[T], &mut [T]) -> Result<()>,
) -> Result<Tensor> {
    let result = Tensor::zeros(shape, x.dtype(), x.device())?;
    if result.elem_count() == 0 {
        return Ok(result);
    }
    let mut result = result
        .try_into_exclusive()
        .map_err(|_| Error::StorageAliasConflict { op: "fft" })?;
    let Storage::Cpu(storage) = &mut result.storage;
    let out = T::cpu_storage_as_mut_slice(storage)?;
    x.with_cpu_storage_inner(|data, _| f(T::cpu_storage_ref_as_slice(data)?, out))?;
    Ok(result.into_tensor())
}

pub(crate) fn transform(
    x: &Tensor,
    shape: Vec<usize>,
    axis: usize,
    n: usize,
    norm: FftNorm,
    kind: Transform,
) -> Result<Tensor> {
    match x.dtype() {
        DType::F32 => signal::<f32>(x, shape, axis, n, norm, kind),
        DType::F64 => signal::<f64>(x, shape, axis, n, norm, kind),
        _ => unreachable!("checked FFT dtype"),
    }
}

fn signal<T: WithDType + FftNum + FloatElement>(
    x: &Tensor,
    shape: Vec<usize>,
    axis: usize,
    n: usize,
    norm: FftNorm,
    kind: Transform,
) -> Result<Tensor> {
    let bins = shape[axis];
    let real = kind == Transform::InverseReal;
    let rank = x.rank() - usize::from(kind.complex_input());
    let mut dims = x.dims()[..rank].to_vec();
    let mut strides = x.stride()[..rank].to_vec();
    let width = dims.remove(axis);
    let step = strides.remove(axis);
    let usable = width.min(if real { n / 2 + 1 } else { n });
    output::<T>(x, shape, |values, out| {
        // A zero-sized input can be zero-padded to a nonempty transform.
        // Do not form offsets into its empty storage.
        if usable == 0 {
            return Ok(());
        }
        let mut runner = Runner::new(
            n,
            norm,
            matches!(kind, Transform::Inverse | Transform::InverseReal),
        )?;
        let inner = dims[axis..].iter().product::<usize>();
        let lanes = StridedIndex::new(&dims, &strides, x.layout().start_offset());
        for (lane, source) in lanes.enumerate() {
            runner.data.fill(Complex::new(T::zero(), T::zero()));
            for (i, v) in runner.data[..usable].iter_mut().enumerate() {
                let pos = source + i * step;
                v.re = values[pos];
                if kind.complex_input() {
                    v.im = values[pos + x.stride()[rank]];
                }
            }
            if real {
                runner.data[0].im = T::zero();
                if n.is_multiple_of(2) {
                    runner.data[n / 2].im = T::zero();
                }
                for i in 1..=(n - 1) / 2 {
                    let v = runner.data[i];
                    runner.data[n - i] = Complex::new(v.re, T::zero() - v.im);
                }
            }
            runner.run(
                out,
                (lane / inner) * bins * inner + lane % inner,
                inner,
                bins,
                real,
            );
        }
        Ok(())
    })
}

pub(crate) fn frames(
    x: &Tensor,
    shape: Vec<usize>,
    options: StftOptions,
    window: Option<&Tensor>,
) -> Result<Tensor> {
    match x.dtype() {
        DType::F32 => stft::<f32>(x, shape, options, window),
        DType::F64 => stft::<f64>(x, shape, options, window),
        _ => unreachable!("checked FFT dtype"),
    }
}

fn stft<T: WithDType + FftNum + FloatElement>(
    x: &Tensor,
    shape: Vec<usize>,
    options: StftOptions,
    window: Option<&Tensor>,
) -> Result<Tensor> {
    let axis = x.rank() - 1;
    let (bins, frames) = (shape[axis], shape[axis + 1]);
    let n = options.n_fft;
    let padding = if options.center { n / 2 } else { 0 };
    let length = x.dims()[axis];
    let step = x.stride()[axis];
    output::<T>(x, shape, |values, out| {
        if length == 0 {
            return Ok(());
        }
        let window = window.map(|w| w.to_vec::<T>()).transpose()?;
        let width = window.as_ref().map_or(n, Vec::len);
        let offset = (n - width) / 2;
        let mut runner = Runner::new(n, options.norm, false)?;
        for (row, base) in x.layout().block_offsets(axis).enumerate() {
            for frame in 0..frames {
                let start = frame * options.hop_length;
                runner.data.fill(Complex::new(T::zero(), T::zero()));
                for i in 0..width {
                    let index = start + offset + i;
                    if index >= padding && index - padding < length {
                        let x = values[base + (index - padding) * step];
                        runner.data[offset + i].re = window.as_ref().map_or(x, |w| x * w[i]);
                    }
                }
                runner.run(out, row * bins * frames + frame, frames, bins, false);
            }
        }
        Ok(())
    })
}
