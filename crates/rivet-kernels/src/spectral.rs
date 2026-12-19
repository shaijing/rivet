//! FFT plans own scratch storage reused across all lanes of a transform.
use crate::float::FloatElement;
use rivet_host::{Error, Result};
use rustfft::{Fft, FftPlanner};
pub use rustfft::{FftNum, num_complex::Complex};
use std::sync::Arc;
/// Scaling of a forward or inverse transform of length n.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FftNorm {
    /// Forward is unscaled and inverse is divided by n.
    #[default]
    Backward,
    /// Forward is divided by n and inverse is unscaled.
    Forward,
    /// Divide both directions by sqrt(n).
    Ortho,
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

pub struct Runner<T> {
    plan: Arc<dyn Fft<T>>,
    data: Vec<Complex<T>>,
    scratch: Vec<Complex<T>>,
    scale: T,
}

impl<T: FftNum + FloatElement> Runner<T> {
    pub fn new(n: usize, norm: FftNorm, inverse: bool) -> Result<Self> {
        if n == 0 {
            return Err(Error::BufferLength {
                expected: 1,
                actual: 0,
            });
        }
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

    pub fn input_mut(&mut self) -> &mut [Complex<T>] {
        &mut self.data
    }

    pub fn run(&mut self, out: &mut [T], base: usize, inner: usize, bins: usize, real: bool) {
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
