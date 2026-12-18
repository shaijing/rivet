//! One RustFFT plan and one reusable workspace per operation. Signal lanes
//! can be arbitrarily strided, including zero-stride and overlapping views.
use super::float::FloatElement;
use crate::backend::native::adapter::{native_input, native_output};
use crate::backend::native::{CpuElement, CpuInput, CpuOutput};
use crate::tensor::ops::Transform;
use crate::{DType, Error, FftNorm, OpParams, Result, Shape, StftOptions, StridedIndex, Tensor};
use rustfft::{Fft, FftNum, FftPlanner, num_complex::Complex};
use std::sync::Arc;

fn transform_tensor(
    x: &Tensor,
    kind: Transform,
    dim: isize,
    n: Option<usize>,
    norm: FftNorm,
    shape: Shape,
) -> Result<Tensor> {
    let axis = crate::tensor::resolve_axis(dim, x.rank() - usize::from(kind.complex_input()))?;
    let length = if kind == Transform::OneSided {
        n.unwrap_or(x.dims()[axis])
    } else {
        shape.dims()[axis]
    };
    transform(
        native_input(x)?,
        shape.into_dims(),
        axis,
        length,
        norm,
        kind,
    )
    .and_then(native_output)
}

cpu_kernels! { KERNELS;
    F32_F64 => [
        Fft: Structured(|xs, OpParams::Fft { dim, n, norm }, shape|
            transform_tensor(xs[0], Transform::Real, *dim, *n, *norm, shape()?)),
        FftComplex: Structured(|xs, OpParams::Fft { dim, n, norm }, shape|
            transform_tensor(xs[0], Transform::Complex, *dim, *n, *norm, shape()?)),
        Ifft: Structured(|xs, OpParams::Fft { dim, n, norm }, shape|
            transform_tensor(xs[0], Transform::Inverse, *dim, *n, *norm, shape()?)),
        Rfft: Structured(|xs, OpParams::Fft { dim, n, norm }, shape|
            transform_tensor(xs[0], Transform::OneSided, *dim, *n, *norm, shape()?)),
        Irfft: Structured(|xs, OpParams::Fft { dim, n, norm }, shape|
            transform_tensor(xs[0], Transform::InverseReal, *dim, *n, *norm, shape()?)),
        Stft: Structured(|xs, OpParams::Stft { options }, shape|
            frames(native_input(xs[0])?, shape()?.into_dims(), *options, xs.get(1).map(|x| native_input(x)).transpose()?).and_then(native_output)),
    ],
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

fn output<T: CpuElement>(
    x: CpuInput<'_>,
    shape: Vec<usize>,
    f: impl FnOnce(&[T], &mut [T]) -> Result<()>,
) -> Result<CpuOutput> {
    use crate::backend::{BackendDevice, native::CpuDevice};
    let shape = Shape::from(shape);
    let mut storage = CpuDevice.zeros(&shape, x.dtype())?;
    if !storage.is_empty() {
        f(x.values::<T>()?, T::cpu_storage_as_mut_slice(&mut storage)?)?;
    }
    Ok((storage, shape))
}

pub(crate) fn transform(
    x: CpuInput<'_>,
    shape: Vec<usize>,
    axis: usize,
    n: usize,
    norm: FftNorm,
    kind: Transform,
) -> Result<CpuOutput> {
    match x.dtype() {
        DType::F32 => signal::<f32>(x, shape, axis, n, norm, kind),
        DType::F64 => signal::<f64>(x, shape, axis, n, norm, kind),
        _ => unreachable!("checked FFT dtype"),
    }
}

fn signal<T: CpuElement + FftNum + FloatElement>(
    x: CpuInput<'_>,
    shape: Vec<usize>,
    axis: usize,
    n: usize,
    norm: FftNorm,
    kind: Transform,
) -> Result<CpuOutput> {
    let bins = shape[axis];
    let real = kind == Transform::InverseReal;
    let rank = x.layout.dims().len() - usize::from(kind.complex_input());
    let mut dims = x.layout.dims()[..rank].to_vec();
    let mut strides = x.layout.stride()[..rank].to_vec();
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
        let lanes = StridedIndex::new(&dims, &strides, x.layout.start_offset());
        for (lane, source) in lanes.enumerate() {
            runner.data.fill(Complex::new(T::zero(), T::zero()));
            for (i, v) in runner.data[..usable].iter_mut().enumerate() {
                let pos = source + i * step;
                v.re = values[pos];
                if kind.complex_input() {
                    v.im = values[pos + x.layout.stride()[rank]];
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
    x: CpuInput<'_>,
    shape: Vec<usize>,
    options: StftOptions,
    window: Option<CpuInput<'_>>,
) -> Result<CpuOutput> {
    match x.dtype() {
        DType::F32 => stft::<f32>(x, shape, options, window),
        DType::F64 => stft::<f64>(x, shape, options, window),
        _ => unreachable!("checked FFT dtype"),
    }
}

fn stft<T: CpuElement + FftNum + FloatElement>(
    x: CpuInput<'_>,
    shape: Vec<usize>,
    options: StftOptions,
    window: Option<CpuInput<'_>>,
) -> Result<CpuOutput> {
    let axis = x.layout.dims().len() - 1;
    let (bins, frames) = (shape[axis], shape[axis + 1]);
    let n = options.n_fft;
    let padding = if options.center { n / 2 } else { 0 };
    let length = x.layout.dims()[axis];
    let step = x.layout.stride()[axis];
    output::<T>(x, shape, |values, out| {
        if length == 0 {
            return Ok(());
        }
        let width = window.map_or(n, |w| w.layout.elem_count());
        let window = window
            .map(|w| {
                w.values::<T>()
                    .map(|values| (values, w.layout.start_offset(), w.layout.stride()[0]))
            })
            .transpose()?;
        let offset = (n - width) / 2;
        let mut runner = Runner::new(n, options.norm, false)?;
        for (row, base) in x.layout.block_offsets(axis).enumerate() {
            for frame in 0..frames {
                let start = frame * options.hop_length;
                runner.data.fill(Complex::new(T::zero(), T::zero()));
                for i in 0..width {
                    let index = start + offset + i;
                    if index >= padding && index - padding < length {
                        let x = values[base + (index - padding) * step];
                        runner.data[offset + i].re =
                            window.map_or(x, |(w, start, step)| x * w[start + i * step]);
                    }
                }
                runner.run(out, row * bins * frames + frame, frames, bins, false);
            }
        }
        Ok(())
    })
}
