use super::{RangeElement, Tensor};
use crate::cpu_backend::utils::ReduceElement;
use crate::{DType, Device, Error, Result, Shape, WithDType};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GridIndexing {
    /// Matrix indexing, preserving input axis order.
    #[default]
    IJ,
    /// Cartesian indexing exchanges the first two output axes.
    XY,
}

impl GridIndexing {
    // Both Tensor and Expr insert singleton axes before broadcasting. XY
    // exchanges the first two dimensions without reordering the outputs.
    pub(crate) fn views<T>(
        self,
        inputs: &[&T],
        metadata: impl Fn(&T) -> (&Shape, &Device),
        view: impl Fn(&T, usize, &Shape) -> Result<T>,
    ) -> Result<Vec<T>> {
        let first = inputs.first().ok_or(Error::EmptyTensorList)?;
        let (_, device) = metadata(first);
        let mut dims = Vec::with_capacity(inputs.len());
        for x in inputs {
            let (shape, current) = metadata(x);
            if shape.rank() != 1 {
                return Err(Error::InvalidRank {
                    expected: 1,
                    actual: shape.rank(),
                });
            }
            if !current.same_device(device) {
                return Err(Error::DeviceMismatch);
            }
            dims.push(shape.dims()[0]);
        }
        let xy = self == Self::XY && dims.len() > 1;
        if xy {
            dims.swap(0, 1);
        }
        let shape = Shape::from(dims);
        inputs
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let axis = if xy && i < 2 { 1 - i } else { i };
                view(x, axis, &shape)
            })
            .collect()
    }
}

/// A numeric endpoint that can be interpolated without converting integer
/// endpoints to floating point.
pub trait LinspaceElement: WithDType {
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
    pub fn full_like<T: WithDType>(&self, value: T) -> Result<Self> {
        if T::DTYPE != self.dtype() {
            return Err(Error::UnexpectedDType {
                expected: self.dtype(),
                actual: T::DTYPE,
            });
        }
        Self::full(value, self.shape(), self.device())
    }

    /// Rectangular identity. Positive offsets select diagonals above the main diagonal.
    pub fn eye(
        rows: usize,
        cols: usize,
        diagonal: isize,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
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

    /// Evenly spaced points. A single point is the start. Integer results
    /// truncate the exact rational interpolation toward zero.
    pub fn linspace<T: LinspaceElement>(
        start: T,
        end: T,
        steps: usize,
        endpoint: bool,
        device: &Device,
    ) -> Result<Self> {
        let intervals = if endpoint {
            steps.saturating_sub(1).max(1)
        } else {
            steps
        };
        Self::from_exact_iter(
            (0..steps).map(|i| T::interpolate(start, end, i, intervals)),
            steps,
            device,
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
        numeric_type!(dtype, |T| Self::from_exact_iter(
            (0..steps).map(|i| {
                <T as ReduceElement>::from_f64(base.powf(lerp(start, end, i, intervals)))
            }),
            steps,
            device
        ))
    }

    /// Broadcast rank-one inputs as shared coordinate views.
    pub fn meshgrid(inputs: &[&Self], indexing: GridIndexing) -> Result<Vec<Self>> {
        indexing.views(
            inputs,
            |x| (x.shape(), x.device()),
            |x, axis, shape| {
                let mut stride = vec![0; shape.rank()];
                stride[axis] = x.stride()[0];
                let offset = x.layout().start_offset();
                #[cfg(feature = "autograd")]
                if x.requires_grad() {
                    // Keep zero strides even on length-one coordinate axes.
                    let mut lane = vec![1; shape.rank()];
                    lane[axis] = x.dims()[0];
                    return x
                        .reshape_layout(crate::Layout::new(lane.into(), stride, offset)?)?
                        .broadcast_as(shape);
                }
                x.with_shared_storage(crate::Layout::new(shape.clone(), stride, offset)?)
            },
        )
    }

    /// Stack meshgrid components along a new final axis in input order.
    pub fn cartesian_grid(inputs: &[&Self], indexing: GridIndexing) -> Result<Self> {
        let views = Self::meshgrid(inputs, indexing)?;
        Self::stack(&views.iter().collect::<Vec<_>>(), inputs.len())
    }
}
