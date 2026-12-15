//! Radix-two butterflies over real/imaginary pairs. Bluestein converts
//! other lengths to a power-of-two convolution with a constant chirp.
use super::{Expr, invalid};
use crate::{DType, Device, Error, FftNorm, Result, StftOptions, Tensor, tensor::axis::resolve};

type Pair = (Expr, Expr);
fn product((a, b): Pair, (c, d): &Pair) -> Result<Pair> {
    Ok((a.mul(c)?.sub(&b.mul(d)?)?, a.mul(d)?.add(&b.mul(c)?)?))
}

fn phases(anchor: &Expr, n: usize, angle: impl Fn(usize) -> f64) -> Result<Pair> {
    let (imag, real): (Vec<_>, Vec<_>) = (0..n).map(|i| angle(i).sin_cos()).unzip();
    let table = |x: Vec<f64>| anchor.constant(&Tensor::from_vec(x, n, &Device::Cpu)?);
    Ok((table(real)?, table(imag)?))
}

fn radix2((re, im): Pair, n: usize, inverse: bool) -> Result<Pair> {
    if n == 1 {
        return Ok((re, im));
    }
    let axis = re.dims().len() - 1;
    let reverse = Tensor::from_vec(
        (0..n)
            .map(|i| (i.reverse_bits() >> (usize::BITS - n.trailing_zeros())) as i64)
            .collect(),
        n,
        &Device::Cpu,
    )?;
    let mut a = re.index_select(&reverse, axis)?;
    let mut b = im.index_select(&reverse, axis)?;
    let mut half = 1;
    while half < n {
        let mut shape = re.dims()[..axis].to_vec();
        shape.extend([n / (2 * half), 2, half]);
        let x = a.reshape(&shape[..])?;
        let y = b.reshape(&shape[..])?;
        let even = (x.get_on_dim(axis + 1, 0)?, y.get_on_dim(axis + 1, 0)?);
        let odd = (x.get_on_dim(axis + 1, 1)?, y.get_on_dim(axis + 1, 1)?);
        let sign = if inverse { 1. } else { -1. };
        let w = phases(&re, half, |k| {
            sign * std::f64::consts::PI * k as f64 / half as f64
        })?;
        let (r, i) = product(odd, &w)?;
        let merge = |u: Expr, v: Expr| {
            Expr::stack(&[&u.add(&v)?, &u.sub(&v)?], axis + 1)?.reshape(re.dims())
        };
        a = merge(even.0, r)?;
        b = merge(even.1, i)?;
        half *= 2;
    }
    Ok((a, b))
}

fn transform(input: Pair, n: usize, inverse: bool) -> Result<Pair> {
    if n.is_power_of_two() {
        return radix2(input, n, inverse);
    }
    let m = n
        .checked_mul(2)
        .and_then(usize::checked_next_power_of_two)
        .ok_or(Error::ShapeElementCountOverflow)?;
    let sign = if inverse { 1. } else { -1. };
    let angle = |k: usize| {
        sign * std::f64::consts::PI * ((k as u128 * k as u128) % (2 * n) as u128) as f64 / n as f64
    };
    let chirp = phases(&input.0, n, angle)?;
    let x = product(input, &chirp)?;
    let dim = x.0.dims().len() - 1;
    let pad = |x: Expr| x.pad_with_zeros(dim, 0, m - n);
    let a = radix2((pad(x.0)?, pad(x.1)?), m, false)?;
    // Only the coefficient table is transformed while tracing.
    let mut kernel = vec![0.; m.checked_mul(2).ok_or(Error::ShapeElementCountOverflow)?];
    for j in 0..m {
        let k = j.min(m - j);
        if k < n {
            let (s, c) = (-angle(k)).sin_cos();
            kernel[2 * j] = c;
            kernel[2 * j + 1] = s;
        }
    }
    let spectrum =
        Tensor::from_vec(kernel, [m, 2], &Device::Cpu)?.fft_complex(0, None, FftNorm::Backward)?;
    let coeff = |i| x_constant(&a.0, &spectrum, i, m);
    let b = (coeff(0)?, coeff(1)?);
    let (r, i) = radix2(product(a, &b)?, m, true)?;
    let crop = |x: Expr| x.narrow(dim, 0, n)?.div(&x.scalar(m as f64)?);
    product((crop(r)?, crop(i)?), &chirp)
}
fn x_constant(anchor: &Expr, spectrum: &Tensor, i: usize, m: usize) -> Result<Expr> {
    anchor.constant(&spectrum.get_on_dim(1, i)?.reshape(m)?)
}

impl Expr {
    pub fn fft(&self, dim: isize, n: Option<usize>, norm: FftNorm) -> Result<Self> {
        self.spectrum(dim, n, norm, false, false, false)
    }
    pub fn fft_complex(&self, dim: isize, n: Option<usize>, norm: FftNorm) -> Result<Self> {
        self.spectrum(dim, n, norm, true, false, false)
    }
    pub fn ifft(&self, dim: isize, n: Option<usize>, norm: FftNorm) -> Result<Self> {
        self.spectrum(dim, n, norm, true, true, false)
    }
    pub fn rfft(&self, dim: isize, n: Option<usize>, norm: FftNorm) -> Result<Self> {
        self.spectrum(dim, n, norm, false, false, true)
    }
    pub fn irfft(&self, dim: isize, n: Option<usize>, norm: FftNorm) -> Result<Self> {
        self.spectrum(dim, n, norm, true, true, true)
    }
    fn spectrum(
        &self,
        dim: isize,
        n: Option<usize>,
        norm: FftNorm,
        complex: bool,
        inverse: bool,
        half: bool,
    ) -> Result<Self> {
        if !matches!(self.spec.dtype, DType::F32 | DType::F64) {
            return Err(invalid("expected F32/F64 spectrum"));
        }
        let mut rank = self.dims().len();
        if complex {
            if self.dims().last() != Some(&2) {
                return Err(invalid("expected complex pair axis"));
            }
            rank -= 1;
        }
        let axis = resolve(dim, rank)?;
        let width = self.dim(axis)?;
        let n = n.unwrap_or(if inverse && half {
            width
                .saturating_sub(1)
                .checked_mul(2)
                .ok_or(Error::ShapeElementCountOverflow)?
        } else {
            width
        });
        if n == 0 {
            return Err(invalid("expected positive transform length"));
        }
        let last = rank - 1;
        let size = if half && inverse { n / 2 + 1 } else { n };
        let lane = |i| {
            let x = if complex {
                self.get_on_dim(rank, i)?
            } else {
                self.clone()
            };
            let x = x.to_dtype(DType::F64)?.swap_dims(axis, last)?;
            if width > size {
                x.narrow(last, 0, size)
            } else {
                x.pad_with_zeros(last, 0, size - width)
            }
        };
        let mut r = lane(0)?;
        let mut i = if complex {
            lane(1)?
        } else {
            r.scalar(0.)?.broadcast_as(r.dims())?
        };
        if half && inverse {
            let mirror = |x: &Self| x.narrow(last, 1, n - size)?.flip(&[last]);
            let tail_r = mirror(&r)?;
            let tail_i = mirror(&i)?.neg()?;
            let mask = Tensor::from_vec(
                (0..size).map(|k| u8::from(k > 0 && 2 * k != n)).collect(),
                size,
                &Device::Cpu,
            )?;
            i = i.constant(&mask)?.where_cond(&i, &i.scalar(0.)?)?;
            r = Self::cat(&[&r, &tail_r], last)?;
            i = Self::cat(&[&i, &tail_i], last)?;
        }
        let (r, i) = transform((r, i), n, inverse)?;
        let scale = match norm {
            FftNorm::Ortho => (n as f64).sqrt(),
            FftNorm::Forward if !inverse => n as f64,
            FftNorm::Backward if inverse => n as f64,
            _ => 1.,
        };
        let restore = |x: Self| {
            let x = if half && !inverse {
                x.narrow(last, 0, n / 2 + 1)?
            } else {
                x
            };
            x.div(&x.scalar(scale)?)?
                .swap_dims(axis, last)?
                .to_dtype(self.spec.dtype)
        };
        let real = restore(r)?;
        if inverse && half {
            return Ok(real);
        }
        Self::stack(&[&real, &restore(i)?], rank)
    }
    pub fn stft(&self, options: StftOptions, window: Option<&Self>) -> Result<Self> {
        let n = options.n_fft;
        let axis = self
            .dims()
            .len()
            .checked_sub(1)
            .ok_or_else(|| invalid("stft expects a signal"))?;
        if n == 0 || options.hop_length == 0 {
            return Err(invalid("invalid stft lengths"));
        }
        let pad = if options.center { n / 2 } else { 0 };
        let padded = self.pad_with_zeros(axis, pad, pad)?;
        let mut lanes = if padded.dim(axis)? < n {
            let mut dims = self.dims()[..axis].to_vec();
            dims.extend([0, n]);
            self.scalar(0.)?.broadcast_as(dims)?
        } else {
            padded.unfold(axis, n, options.hop_length)?
        };
        if let Some(w) = window {
            let len = w.dim(0)?;
            if w.dims().len() != 1 || len == 0 || len > n {
                return Err(invalid("invalid stft window"));
            }
            let before = (n - len) / 2;
            lanes = lanes
                .narrow(axis + 1, before, len)?
                .mul(w)?
                .pad_with_zeros(axis + 1, before, n - before - len)?;
        }
        let bins = if options.onesided {
            lanes.rfft(-1, None, options.norm)?
        } else {
            lanes.fft(-1, None, options.norm)?
        };
        bins.swap_dims(axis, axis + 1)
    }
}
