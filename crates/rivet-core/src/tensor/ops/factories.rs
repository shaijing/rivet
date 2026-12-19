use super::element::ReduceElement;
use crate::tensor::ops::Eager;
use crate::tensor::{RangeElement, Tensor};
use crate::{DType, Device, Error, Result, TensorElement};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Factories;
    109: FullLike => Tensor::full_like, Factory, Fixed(1) -> Tensor [value] => preserve, Factory jvp(Zero) ir(Scalar "rivet.full_like") lowering(StableHlo);
    110: Eye => Tensor::eye, Factory, Fixed(0) -> Tensor [rows, cols, diagonal, dtype, device] => factory, Factory jvp(Independent);
    111: Linspace => Tensor::linspace, Factory, Fixed(0) -> Tensor [start, end, steps, endpoint, dtype, device] => factory, Factory jvp(Independent);
    112: Meshgrid => Tensor::meshgrid, View, Variadic(1) -> List [indexing] => join, NoKernel jvp(Custom) jet(Recurrence) ir(GridIndexing "rivet.meshgrid") lowering(Decomposition, cpu => meshgrid);
    113: CartesianGrid => Tensor::cartesian_grid, Composite, Variadic(1) -> Tensor [indexing] => join, NoKernel jvp(Composite) ir(GridIndexing "rivet.cartesian_grid") lowering(Decomposition, cpu);
    140: Logspace => Tensor::logspace, Factory, Fixed(0) -> Tensor [start, end, steps, base, endpoint, dtype, device] => factory, Factory jvp(Independent);
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GridIndexing {
    /// Matrix indexing, preserving input axis order.
    #[default]
    IJ,
    /// Cartesian indexing exchanges the first two output axes.
    XY,
}

/// A numeric endpoint that can be interpolated without converting integer
/// endpoints to floating point.
pub trait LinspaceElement: TensorElement {
    #[doc(hidden)]
    fn interpolate(start: Self, end: Self, index: usize, intervals: usize) -> Self;
}

macro_rules! integers {
    ($($t:ty),*) => {$(
        impl LinspaceElement for $t {
            fn interpolate(a: Self, b: Self, i: usize, n: usize) -> Self {
                // The allocation bounds n to isize::MAX. Both weighted terms
                // and their sum fit in i128 even for opposite i64 endpoints.
                ((i128::from(a) * (n - i) as i128 + i128::from(b) * i as i128)
                    / n as i128) as Self
            }
        }
    )*};
}
integers!(u8, u32, i16, i32, i64);

fn lerp(a: f64, b: f64, i: usize, n: usize) -> f64 {
    if i == 0 {
        return a;
    }
    if i == n {
        return b;
    }
    let t = i as f64 / n as f64;
    if a.is_sign_negative() == b.is_sign_negative() {
        (b - a).mul_add(t, a)
    } else {
        a * (1.0 - t) + b * t
    }
}

macro_rules! floats {
    ($($t:ty),*) => {$(
        impl LinspaceElement for $t {
            fn interpolate(a: Self, b: Self, i: usize, n: usize) -> Self {
                <Self as ReduceElement>::from_f64(lerp(f64::from(a), f64::from(b), i, n))
            }
        }
    )*};
}
floats!(half::bf16, half::f16, f32, f64);

impl Tensor {
    pub fn full_like<T: TensorElement>(&self, value: T) -> Result<Self> {
        bind(primitives::FullLike, [self], value)
    }

    /// Rectangular identity. Positive offsets select diagonals above the main diagonal.
    pub fn eye(
        rows: usize,
        cols: usize,
        diagonal: isize,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        bind(primitives::Eye, (), (rows, cols, diagonal, dtype, device))
    }

    /// Evenly spaced points. A single point is the start. Integer results
    /// truncate the exact rational interpolation toward zero.
    pub fn linspace<T: LinspaceElement>(
        start: T,
        end: T,
        steps: usize,
        endpoint: bool,
        device: &Device,
    ) -> Result<Self> {
        bind(
            primitives::Linspace,
            (),
            (start, end, steps, endpoint, device),
        )
    }

    /// Powers of a positive finite base at linearly spaced exponents.
    pub fn logspace(
        start: f64,
        end: f64,
        steps: usize,
        base: f64,
        endpoint: bool,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        bind(
            primitives::Logspace,
            (),
            (start, end, steps, base, endpoint, dtype, device),
        )
    }

    /// Broadcast rank-one inputs as shared coordinate views.
    pub fn meshgrid(inputs: &[&Self], indexing: GridIndexing) -> Result<Vec<Self>> {
        bind(primitives::Meshgrid, inputs, indexing)
    }

    /// Stack meshgrid components along a new final axis in input order.
    pub fn cartesian_grid(inputs: &[&Self], indexing: GridIndexing) -> Result<Self> {
        bind(primitives::CartesianGrid, inputs, indexing)
    }
}

impl<T: TensorElement> Eager<[&Tensor; 1], T> for primitives::FullLike {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], value: T) -> Result<Self::Output> {
        if T::DTYPE != this.dtype() {
            return Err(Error::UnexpectedDType {
                expected: this.dtype(),
                actual: T::DTYPE,
            });
        }
        Tensor::full(value, this.shape(), this.device())
    }
}

impl Eager<(), (usize, usize, isize, DType, &Device)> for primitives::Eye {
    type Output = Tensor;

    fn eager(
        self,
        (): (),
        (rows, cols, diagonal, dtype, device): (usize, usize, isize, DType, &Device),
    ) -> Result<Self::Output> {
        fn build<T: RangeElement>(
            rows: usize,
            cols: usize,
            diagonal: isize,
            device: &Device,
        ) -> Result<Tensor> {
            Tensor::from_exact_writer([rows, cols], device, |out| {
                if cols == 0 {
                    return Ok(());
                }
                for row in 0..rows {
                    if let Some(col) = row.checked_add_signed(diagonal).filter(|&i| i < cols) {
                        out.extend_repeated(T::zero(), col)?;
                        out.write_next(T::one())?;
                        out.extend_repeated(T::zero(), cols - col - 1)?;
                    } else {
                        out.extend_repeated(T::zero(), cols)?;
                    }
                }
                Ok(())
            })
        }
        numeric_type!(dtype, |T| build::<T>(rows, cols, diagonal, device))
    }
}

impl<T: LinspaceElement> Eager<(), (T, T, usize, bool, &Device)> for primitives::Linspace {
    type Output = Tensor;

    fn eager(
        self,
        (): (),
        (start, end, steps, endpoint, device): (T, T, usize, bool, &Device),
    ) -> Result<Self::Output> {
        let intervals = if endpoint {
            steps.saturating_sub(1).max(1)
        } else {
            steps
        };
        Tensor::from_exact_iter(
            (0..steps).map(|i| T::interpolate(start, end, i, intervals)),
            steps,
            device,
        )
    }
}

impl Eager<(), (f64, f64, usize, f64, bool, DType, &Device)> for primitives::Logspace {
    type Output = Tensor;

    fn eager(
        self,
        (): (),
        (start, end, steps, base, endpoint, dtype, device): (
            f64,
            f64,
            usize,
            f64,
            bool,
            DType,
            &Device,
        ),
    ) -> Result<Self::Output> {
        if !dtype.is_float() {
            return Err(Error::UnsupportedDTypeForOp {
                op: "logspace",
                dtype,
            });
        }
        if !base.is_finite() || base <= 0.0 {
            return Err(Error::InvalidArgument {
                op: "logspace",
                reason: "base must be finite and positive",
            });
        }
        let intervals = if endpoint {
            steps.saturating_sub(1).max(1)
        } else {
            steps
        };
        numeric_type!(dtype, |T| Tensor::from_exact_iter(
            (0..steps).map(|i| {
                <T as ReduceElement>::from_f64(base.powf(lerp(start, end, i, intervals)))
            }),
            steps,
            device
        ))
    }
}

impl Eager<&[&Tensor], GridIndexing> for primitives::Meshgrid {
    type Output = Vec<Tensor>;

    fn eager(self, inputs: &[&Tensor], indexing: GridIndexing) -> Result<Self::Output> {
        let first = inputs.first().ok_or(Error::EmptyTensorList)?;
        let mut dims = Vec::with_capacity(inputs.len());
        for x in inputs {
            if x.rank() != 1 {
                return Err(Error::InvalidRank {
                    expected: 1,
                    actual: x.rank(),
                });
            }
            if !x.device().same_device(first.device()) {
                return Err(Error::DeviceMismatch);
            }
            dims.push(x.dims()[0]);
        }
        let xy = indexing == GridIndexing::XY && dims.len() > 1;
        if xy {
            dims.swap(0, 1);
        }
        inputs
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let axis = if xy && i < 2 { 1 - i } else { i };
                let mut stride = vec![0; dims.len()];
                stride[axis] = x.stride()?[0];
                x.with_shared_storage(crate::Layout::new(
                    dims.clone().into(),
                    stride,
                    x.layout()?.start_offset(),
                )?)
            })
            .collect()
    }
}

impl Eager<&[&Tensor], GridIndexing> for primitives::CartesianGrid {
    type Output = Tensor;

    fn eager(self, inputs: &[&Tensor], indexing: GridIndexing) -> Result<Self::Output> {
        let views = Tensor::meshgrid(inputs, indexing)?;
        Tensor::stack(&views.iter().collect::<Vec<_>>(), inputs.len())
    }
}
