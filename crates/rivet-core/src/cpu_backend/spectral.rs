//! One RustFFT plan and one reusable workspace per operation. Signal lanes
//! can be arbitrarily strided, including zero-stride and overlapping views.
use super::math::FloatElement;
use crate::{
    DType, Error, FftNorm, Layout, Result, StftOptions, Storage, StridedIndex, Tensor, WithDType,
};
use rustfft::{Fft, FftNum, FftPlanner, num_complex::Complex};
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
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

// A one-sided RFFT is a truncated complex output. A one-sided
// IRFFT input instead expands its interior bins by conjugate symmetry.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum Domain {
    Real,
    Complex,
    Hermitian,
}

pub(crate) struct Mapping {
    pub(crate) input: Domain,
    pub(crate) output: Domain,
    pub(crate) inverse: bool,
    pub(crate) norm: FftNorm,
}

impl Mapping {
    fn new(kind: Transform, norm: FftNorm) -> Self {
        let (input, output, inverse) = match kind {
            Transform::Real | Transform::OneSided => (Domain::Real, Domain::Complex, false),
            Transform::Complex => (Domain::Complex, Domain::Complex, false),
            Transform::Inverse => (Domain::Complex, Domain::Complex, true),
            Transform::InverseReal => (Domain::Hermitian, Domain::Real, true),
        };
        Self {
            input,
            output,
            inverse,
            norm,
        }
    }

    #[cfg(feature = "autograd")]
    fn adjoint(self) -> Self {
        Self {
            input: self.output,
            output: self.input,
            inverse: !self.inverse,
            norm: adjoint_norm(self.norm),
        }
    }
}

#[cfg(feature = "autograd")]
fn adjoint_norm(norm: FftNorm) -> FftNorm {
    match norm {
        FftNorm::Forward => FftNorm::Backward,
        FftNorm::Backward => FftNorm::Forward,
        FftNorm::Ortho => FftNorm::Ortho,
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

    fn process(&mut self) {
        self.plan
            .process_with_scratch(&mut self.data, &mut self.scratch);
    }

    fn run(&mut self, out: &mut [T], base: usize, inner: usize, bins: usize, domain: Domain) {
        self.process();
        let n = self.data.len();
        for (i, v) in self.data[..bins].iter().enumerate() {
            let dest = base + i * inner;
            match domain {
                Domain::Real => out[dest] = v.re * self.scale,
                Domain::Complex => {
                    out[2 * dest] = v.re * self.scale;
                    out[2 * dest + 1] = v.im * self.scale;
                }
                Domain::Hermitian => {
                    // The adjoint of conjugate completion sums both partners.
                    // DC and the even Nyquist bin each have only a real input.
                    if i == 0 || i * 2 == n {
                        out[2 * dest] = v.re * self.scale;
                        out[2 * dest + 1] = T::zero();
                    } else {
                        let factor = self.scale + self.scale;
                        out[2 * dest] = v.re * factor;
                        out[2 * dest + 1] = v.im * factor;
                    }
                }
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
    let storage = result.storage.cpu_mut()?;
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
    transform_impl(x, shape, axis, n, Mapping::new(kind, norm))
}

#[cfg(feature = "autograd")]
pub(crate) fn transform_adjoint(
    grad: &Tensor,
    axis: usize,
    n: usize,
    width: usize,
    norm: FftNorm,
    kind: Transform,
) -> Result<Tensor> {
    let adjoint = Mapping::new(kind, norm).adjoint();
    let mut shape = grad.dims().to_vec();
    if adjoint.input != Domain::Real {
        shape.pop();
    }
    shape[axis] = width;
    if adjoint.output != Domain::Real {
        shape.push(2);
    }
    transform_impl(grad, shape, axis, n, adjoint)
}

fn transform_impl(
    x: &Tensor,
    shape: Vec<usize>,
    axis: usize,
    n: usize,
    map: Mapping,
) -> Result<Tensor> {
    #[cfg(feature = "nvidia-cuda")]
    if x.device().is_cuda() {
        return x.cuda_spectrum(shape.into(), axis, n, &map);
    }
    match x.dtype() {
        DType::F32 => signal::<f32>(x, shape, axis, n, map),
        DType::F64 => signal::<f64>(x, shape, axis, n, map),
        _ => unreachable!("checked FFT dtype"),
    }
}

fn signal<T: WithDType + FftNum + FloatElement>(
    x: &Tensor,
    shape: Vec<usize>,
    axis: usize,
    n: usize,
    map: Mapping,
) -> Result<Tensor> {
    let width = shape[axis];
    let rank = x.rank() - usize::from(map.input != Domain::Real);
    let mut dims = x.dims()[..rank].to_vec();
    let mut strides = x.stride()[..rank].to_vec();
    let available = dims.remove(axis);
    let step = strides.remove(axis);
    let limit = |domain| {
        if domain == Domain::Hermitian {
            n / 2 + 1
        } else {
            n
        }
    };
    let usable = available.min(limit(map.input));
    // The output allocation starts at zero. Truncated input samples have
    // zero cotangent, while gradients for implicit padding are discarded.
    let bins = width.min(limit(map.output));
    output::<T>(x, shape, |values, out| {
        // A zero-sized input can be zero-padded to a nonempty transform.
        // Do not form offsets into its empty storage.
        if usable == 0 {
            return Ok(());
        }
        let mut runner = Runner::new(n, map.norm, map.inverse)?;
        let inner = dims[axis..].iter().product::<usize>();
        let lanes = StridedIndex::new(&dims, &strides, x.layout().start_offset());
        for (lane, source) in lanes.enumerate() {
            runner.data.fill(Complex::new(T::zero(), T::zero()));
            for (i, v) in runner.data[..usable].iter_mut().enumerate() {
                let pos = source + i * step;
                v.re = values[pos];
                if map.input != Domain::Real {
                    v.im = values[pos + x.stride()[rank]];
                }
            }
            if map.input == Domain::Hermitian {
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
                (lane / inner) * width * inner + lane % inner,
                inner,
                bins,
                map.output,
            );
        }
        Ok(())
    })
}

pub(crate) fn frames(
    x: &Tensor,
    shape: Vec<usize>,
    options: StftOptions,
    window: Option<(&Storage, &Layout)>,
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
    window: Option<(&Storage, &Layout)>,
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
        let window = window
            .map(|(data, layout)| {
                let storage = data.cpu()?;
                Ok::<_, Error>((T::cpu_storage_as_slice(storage)?, layout))
            })
            .transpose()?;
        let width = window.map_or(n, |(_, layout)| layout.dims()[0]);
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
                        runner.data[offset + i].re = window.map_or(x, |(w, layout)| {
                            x * w[layout.start_offset() + i * layout.stride()[0]]
                        });
                    }
                }
                runner.run(
                    out,
                    row * bins * frames + frame,
                    frames,
                    bins,
                    Domain::Complex,
                );
            }
        }
        Ok(())
    })
}

#[cfg(feature = "autograd")]
pub(crate) fn frames_adjoint(
    grad: &Tensor,
    options: StftOptions,
    length: usize,
    width: usize,
    window_grad: bool,
    factor: Option<(crate::CpuStorageRef<'_>, &Layout)>,
) -> Result<Tensor> {
    match grad.dtype() {
        DType::F32 => overlap_add::<f32>(grad, options, length, width, window_grad, factor),
        DType::F64 => overlap_add::<f64>(grad, options, length, width, window_grad, factor),
        _ => unreachable!("checked STFT dtype"),
    }
}

#[cfg(feature = "autograd")]
fn overlap_add<T: WithDType + FftNum + FloatElement>(
    grad: &Tensor,
    options: StftOptions,
    length: usize,
    width: usize,
    window_grad: bool,
    factor: Option<(crate::CpuStorageRef<'_>, &Layout)>,
) -> Result<Tensor> {
    let axis = grad.rank() - 3;
    let shape = if window_grad {
        vec![width]
    } else {
        let mut shape = grad.dims()[..axis].to_vec();
        shape.push(length);
        shape
    };
    output::<T>(grad, shape, |values, out| {
        if length == 0 || grad.elem_count() == 0 {
            return Ok(());
        }
        let n = options.n_fft;
        let padding = if options.center { n / 2 } else { 0 };
        let offset = (n - width) / 2;
        let bins = grad.dims()[axis];
        let frames = grad.dims()[axis + 1];
        let strides = &grad.stride()[axis..];
        let mut runner = Runner::<T>::new(n, adjoint_norm(options.norm), true)?;
        // For dx the same window is reused on every lane. For dw the
        // opposite operand is a different strided signal on each lane.
        let (data, mut rows, step) = match factor {
            Some((storage, layout)) => {
                let last = layout.dims().len() - 1;
                (
                    T::cpu_storage_ref_as_slice(storage)?,
                    Some(layout.block_offsets(last)),
                    layout.stride()[last],
                )
            }
            None if window_grad => return Err(Error::StorageOutOfBounds),
            None => (&[][..], None, 0),
        };
        let mut origin = 0;
        for (lane, base) in grad.layout().block_offsets(axis).enumerate() {
            if (window_grad || lane == 0)
                && let Some(rows) = &mut rows
            {
                origin = rows.next().ok_or(Error::StorageOutOfBounds)?;
            }
            for frame in 0..frames {
                let first = base + frame * strides[1];
                for (k, bin) in runner.data[..bins].iter_mut().enumerate() {
                    let src = first + k * strides[0];
                    *bin = Complex::new(values[src], values[src + strides[2]]);
                }
                runner.data[bins..].fill(Complex::new(T::zero(), T::zero()));
                runner.process();
                let start = frame * options.hop_length + offset;
                for i in 0..width {
                    let Some(j) = (start + i).checked_sub(padding) else {
                        continue;
                    };
                    if j >= length {
                        break;
                    }
                    let q = runner.data[offset + i].re * runner.scale;
                    if window_grad {
                        out[i] = out[i] + q * data[origin + j * step];
                    } else {
                        let target = lane * length + j;
                        let dx = if rows.is_some() {
                            q * data[origin + i * step]
                        } else {
                            q
                        };
                        out[target] = out[target] + dx;
                    }
                }
            }
        }
        Ok(())
    })
}
