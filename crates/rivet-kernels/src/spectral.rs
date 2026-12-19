//! FFT plans own scratch storage reused across all lanes of a transform.

use std::sync::Arc;

use rustfft::{Fft, FftPlanner};

use crate::buffer::{Error, Result};

use crate::Workspace;
use crate::float::FloatElement;

pub use rustfft::{FftNum, num_complex::Complex};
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

pub struct Runner<T> {
    plan: Arc<dyn Fft<T>>,
    data: Workspace<Complex<T>>,
    scratch: Workspace<Complex<T>>,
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
        let data = Workspace::filled(n, Complex::new(T::zero(), T::zero()))?;
        let mut planner = FftPlanner::new();
        let plan = if inverse {
            planner.plan_fft_inverse(n)
        } else {
            planner.plan_fft_forward(n)
        };
        let scratch = Workspace::filled(
            plan.get_inplace_scratch_len(),
            Complex::new(T::zero(), T::zero()),
        )?;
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
