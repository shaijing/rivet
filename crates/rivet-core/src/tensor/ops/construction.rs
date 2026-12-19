use crate::PjrtStorage;
use crate::tensor::ops::Eager;
use crate::tensor::{ConcreteTensor, Tensor, Tensor_, TensorId, TensorRepr, TensorSpec};
use crate::{DType, Device, Error, ExactOutput, Layout, Result, Shape, TensorElement};
use crate::{bind, primitives};
use std::ops::Add;
use std::sync::Arc;

crate::tensor::ops::define_ops! { Construction;
    31: Full => Tensor::full, Factory, Fixed(0) -> Tensor [value, shape, dtype, device] => factory, Factory jvp(Independent);
    32: Arange => Tensor::arange, Factory, Fixed(0) -> Tensor [start, end, dtype, device] => factory, Factory jvp(Independent);
    271: Zeros => Tensor::zeros, Factory, Fixed(0) -> Tensor [shape, dtype, device] => factory, Factory jvp(Independent);
    272: Ones => Tensor::ones, Factory, Fixed(0) -> Tensor [shape, dtype, device] => factory, Factory jvp(Independent);
    273: ZerosLike => Tensor::zeros_like, Factory, Fixed(1) -> Tensor [] => preserve, Factory jvp(Zero) ir(Plain "rivet.zeros_like") lowering(StableHlo);
    274: OnesLike => Tensor::ones_like, Factory, Fixed(1) -> Tensor [] => preserve, Factory jvp(Zero) ir(Plain "rivet.ones_like") lowering(StableHlo);
    275: ArangeStep => Tensor::arange_step, Factory, Fixed(0) -> Tensor [start, end, step, dtype, device] => factory, Factory jvp(Independent);
}

/// Numeric element contract used by [`Tensor::arange`] and
/// [`Tensor::arange_step`].
///
/// This is deliberately separate from `TensorElement`: dtype conversion and
/// storage access do not require ordering or arithmetic semantics.
pub trait RangeElement: TensorElement + PartialEq + PartialOrd + Add<Output = Self> {
    fn zero() -> Self;
    fn one() -> Self;
    fn checked_add(self, rhs: Self) -> Option<Self>;

    /// Validate the nonzero-step range and report its exact length if known.
    /// Floating-point ranges use repeated addition, so rounding determines
    /// how many elements are emitted.
    #[doc(hidden)]
    fn range_len(_start: Self, _end: Self, _step: Self) -> Result<Option<usize>> {
        Ok(None)
    }
}

macro_rules! impl_range_element_int {
    ($ty:ty) => {
        impl RangeElement for $ty {
            fn zero() -> Self {
                0
            }

            fn one() -> Self {
                1
            }

            fn checked_add(self, rhs: Self) -> Option<Self> {
                self.checked_add(rhs)
            }

            fn range_len(start: Self, end: Self, step: Self) -> Result<Option<usize>> {
                let distance = i128::from(end) - i128::from(start);
                let step = i128::from(step);
                if step == 0 {
                    return Err(Error::InvalidRangeStep);
                }
                if distance.signum() != step.signum() {
                    return Ok(Some(0));
                }
                let len = distance.unsigned_abs().div_ceil(step.unsigned_abs());
                usize::try_from(len)
                    .map(Some)
                    .map_err(|_| Error::RangeOverflow)
            }
        }
    };
}

macro_rules! impl_range_element_float {
    ($ty:ty) => {
        impl RangeElement for $ty {
            fn zero() -> Self {
                Self::default()
            }

            fn one() -> Self {
                Self::from(1u8)
            }

            fn checked_add(self, rhs: Self) -> Option<Self> {
                let next = self + rhs;
                next.is_finite().then_some(next)
            }

            fn range_len(start: Self, end: Self, step: Self) -> Result<Option<usize>> {
                if !start.is_finite() || !end.is_finite() || !step.is_finite() {
                    return Err(Error::RangeOverflow);
                }
                // Reject ranges larger than an addressable allocation before
                // the repeated-addition loop. Scale first if subtraction overflows.
                let (a, b, step) = (f64::from(start), f64::from(end), f64::from(step));
                let distance = b - a;
                let estimate = if distance.is_finite() {
                    distance / step
                } else {
                    b / step - a / step
                };
                if estimate > (isize::MAX as usize / size_of::<Self>()) as f64 {
                    return Err(Error::RangeOverflow);
                }
                Ok(None)
            }
        }
    };
}

impl_range_element_int!(u8);
impl_range_element_int!(u32);
impl_range_element_int!(i16);
impl_range_element_int!(i32);
impl_range_element_int!(i64);
impl_range_element_float!(f32);
impl_range_element_float!(f64);

impl_range_element_float!(half::bf16);
impl_range_element_float!(half::f16);

impl Tensor {
    fn from_validated_parts(
        storage: Arc<PjrtStorage>,
        layout: Layout,
        dtype: DType,
        device: Device,
    ) -> Self {
        let (shape, layout) = layout.into_parts();
        Self::from_concrete(
            TensorSpec::new(shape, dtype, device),
            ConcreteTensor { storage, layout },
        )
    }

    pub(in crate::tensor) fn from_concrete(spec: TensorSpec, value: ConcreteTensor) -> Self {
        debug_assert_eq!(spec.shape.rank(), value.layout.stride().len());
        Self(Arc::new(Tensor_ {
            id: TensorId::new(),
            spec,
            repr: TensorRepr::Concrete(value),
        }))
    }

    pub(in crate::tensor) fn from_parts_checked(
        storage: Arc<PjrtStorage>,
        layout: Layout,
        dtype: DType,
        device: Device,
    ) -> Result<Self> {
        if storage.dtype() != dtype {
            return Err(Error::UnexpectedDType {
                expected: dtype,
                actual: storage.dtype(),
            });
        }
        if !storage.device().same_device(&device) {
            return Err(Error::DeviceMismatch);
        }
        layout.as_ref().validate_for_storage(storage.len())?;
        Ok(Self::from_validated_parts(storage, layout, dtype, device))
    }

    /// Creates a view from a layout derived from this tensor's already-valid
    /// layout. Callers must only pass layouts produced by checked view
    /// transformations such as narrow, permute, or reshape.
    pub(in crate::tensor) fn with_shared_storage(&self, layout: Layout) -> Result<Self> {
        // A broadcast can overflow the logical byte count even when its
        // entire backing allocation is a single element.
        layout
            .as_ref()
            .checked_elem_count()?
            .checked_mul(self.dtype().size_in_bytes())
            .ok_or(Error::StorageOutOfBounds)?;
        Ok(Self::from_validated_parts(
            Arc::clone(self.storage_arc()?),
            layout,
            self.dtype(),
            self.device().clone(),
        ))
    }

    /// Wraps storage produced by an exact-size backend output.
    ///
    /// The backend has already validated the input layouts and allocated an
    /// output whose length is the checked element count of `shape`. This
    /// constructor derives dtype/device from storage and avoids rechecking
    /// those invariants at every Tensor operation boundary.
    pub(crate) fn from_exact_owned_storage(storage: PjrtStorage, shape: Shape) -> Result<Self> {
        let expected = shape.checked_elem_count()?;
        Self::from_counted_storage(storage, shape, expected)
    }

    // Constructors that already checked the shape before allocating can
    // reuse that count while still validating the backend's output length.
    fn from_counted_storage(storage: PjrtStorage, shape: Shape, expected: usize) -> Result<Self> {
        let actual = storage.len();
        if expected != actual {
            return Err(Error::ShapeMismatch { expected, actual });
        }
        let dtype = storage.dtype();
        let device = storage.device();
        Ok(Self::from_validated_parts(
            Arc::new(storage),
            Layout::contiguous(shape),
            dtype,
            device,
        ))
    }

    /// Creates a tensor from an owned, exactly-sized storage allocation.
    pub fn from_storage(
        storage: PjrtStorage,
        shape: impl Into<Shape>,
        device: &Device,
    ) -> Result<Self> {
        let shape = shape.into();
        let expected = shape.checked_elem_count()?;
        let actual = storage.len();
        if expected != actual {
            return Err(Error::ShapeMismatch { expected, actual });
        }
        if !storage.device().same_device(device) {
            return Err(Error::DeviceMismatch);
        }
        let dtype = storage.dtype();
        Ok(Self::from_validated_parts(
            Arc::new(storage),
            Layout::contiguous(shape),
            dtype,
            device.clone(),
        ))
    }

    #[inline]
    fn allocate(
        device: &Device,
        shape: Shape,
        count: usize,
        build: impl FnOnce(&Device, &Shape) -> Result<PjrtStorage>,
    ) -> Result<Self> {
        if !device.is_cpu() {
            let host = build(&Device::Cpu, &shape)?;
            let actual = host.len();
            if actual != count {
                return Err(Error::ShapeMismatch {
                    expected: count,
                    actual,
                });
            }
            let layout = Layout::contiguous(shape);
            let storage = host.to_device(layout.as_ref(), device)?;
            return Ok(Self::from_validated_parts(
                Arc::new(storage),
                layout,
                host.dtype(),
                device.clone(),
            ));
        }
        Self::from_counted_storage(build(device, &shape)?, shape, count)
    }

    pub fn from_vec<T, S>(data: Vec<T>, shape: S, device: &Device) -> Result<Self>
    where
        T: TensorElement,
        S: Into<Shape>,
    {
        let shape = shape.into();
        let expected = shape.checked_elem_count()?;
        Tensor::allocate(device, shape, expected, |device, _| {
            device.storage_from_vec(data)
        })
    }

    pub fn from_slice<T, S>(data: &[T], shape: S, device: &Device) -> Result<Self>
    where
        T: TensorElement,
        S: Into<Shape>,
    {
        let shape = shape.into();
        let expected = shape.checked_elem_count()?;
        Tensor::allocate(device, shape, expected, |device, _| {
            device.storage_from_slice(data)
        })
    }

    pub fn zeros<S>(shape: S, dtype: DType, device: &Device) -> Result<Self>
    where
        S: Into<Shape>,
    {
        bind(primitives::Zeros, (), (shape, dtype, device))
    }

    pub fn ones<S>(shape: S, dtype: DType, device: &Device) -> Result<Self>
    where
        S: Into<Shape>,
    {
        bind(primitives::Ones, (), (shape, dtype, device))
    }

    /// Creates a tensor filled with one scalar value.
    pub fn full<D, S>(value: D, shape: S, device: &Device) -> Result<Self>
    where
        D: TensorElement,
        S: Into<Shape>,
    {
        bind(primitives::Full, (), (value, shape, device))
    }

    /// Creates a one-dimensional tensor from an iterator.
    pub fn from_iter<D>(iter: impl IntoIterator<Item = D>, device: &Device) -> Result<Self>
    where
        D: TensorElement,
    {
        let values = iter.into_iter().collect::<Vec<_>>();
        let len = values.len();
        Self::from_vec(values, len, device)
    }

    /// Creates a tensor directly from an exact-size iterator.
    ///
    /// The iterator writes into the final aligned CPU allocation and does not
    /// materialize an intermediate `Vec`.
    pub fn from_exact_iter<T, I, S>(iter: I, shape: S, device: &Device) -> Result<Self>
    where
        T: TensorElement,
        I: IntoIterator<Item = T>,
        I::IntoIter: ExactSizeIterator,
        S: Into<Shape>,
    {
        let shape = shape.into();
        let iter = iter.into_iter();
        let expected = shape.checked_elem_count()?;
        let actual = iter.len();
        if expected != actual {
            return Err(Error::ShapeMismatch { expected, actual });
        }
        Tensor::allocate(device, shape, expected, |device, _| {
            device.storage_from_exact_iter(iter)
        })
    }

    /// Creates a tensor directly from an exact-size fallible iterator.
    pub fn from_exact_try_iter<T, I, S>(iter: I, shape: S, device: &Device) -> Result<Self>
    where
        T: TensorElement,
        I: IntoIterator<Item = Result<T>>,
        I::IntoIter: ExactSizeIterator,
        S: Into<Shape>,
    {
        let shape = shape.into();
        let iter = iter.into_iter();
        let expected = shape.checked_elem_count()?;
        let actual = iter.len();
        if expected != actual {
            return Err(Error::ShapeMismatch { expected, actual });
        }
        Tensor::allocate(device, shape, expected, |device, _| {
            device.storage_from_exact_try_iter(iter)
        })
    }

    /// Creates a tensor by writing exactly one value per shape element.
    ///
    /// The callback writes directly into the final aligned allocation.
    pub fn from_exact_fn<T, S, F>(shape: S, device: &Device, fill: F) -> Result<Self>
    where
        T: TensorElement,
        S: Into<Shape>,
        F: FnOnce(&mut dyn FnMut(T) -> Result<()>) -> Result<()>,
    {
        let shape = shape.into();
        let count = shape.checked_elem_count()?;
        Tensor::allocate(device, shape, count, |device, _| {
            device.storage_from_exact_fn(count, fill)
        })
    }

    /// Creates a tensor through a statically dispatched writer into the final
    /// aligned CPU allocation.
    pub fn from_exact_writer<T, S, F>(shape: S, device: &Device, fill: F) -> Result<Self>
    where
        T: TensorElement,
        S: Into<Shape>,
        F: FnOnce(&mut ExactOutput<T>) -> Result<()>,
    {
        let shape = shape.into();
        let count = shape.checked_elem_count()?;
        Tensor::allocate(device, shape, count, |device, _| {
            device.storage_from_exact_writer(count, fill)
        })
    }

    /// Creates values in the half-open interval `[start, end)` with step one.
    pub fn arange<D>(start: D, end: D, device: &Device) -> Result<Self>
    where
        D: RangeElement,
    {
        bind(primitives::Arange, (), (start, end, device))
    }

    /// Creates values in a half-open range using an explicit step.
    pub fn arange_step<D>(start: D, end: D, step: D, device: &Device) -> Result<Self>
    where
        D: RangeElement,
    {
        bind(primitives::ArangeStep, (), (start, end, step, device))
    }

    /// Creates a tensor filled with zeros and matching this tensor's shape,
    /// dtype, and device.
    pub fn zeros_like(&self) -> Result<Self> {
        bind(primitives::ZerosLike, [self], ())
    }

    /// Creates a tensor filled with ones and matching this tensor's shape,
    /// dtype, and device.
    pub fn ones_like(&self) -> Result<Self> {
        bind(primitives::OnesLike, [self], ())
    }
}

impl<S: Into<Shape>> Eager<(), (S, DType, &Device)> for primitives::Zeros {
    type Output = Tensor;

    fn eager(self, (): (), (shape, dtype, device): (S, DType, &Device)) -> Result<Self::Output> {
        let shape = shape.into();
        let expected = shape.checked_elem_count()?;
        Tensor::allocate(device, shape, expected, |device, shape| {
            device.zeros(shape, dtype)
        })
    }
}

impl<S: Into<Shape>> Eager<(), (S, DType, &Device)> for primitives::Ones {
    type Output = Tensor;

    fn eager(self, (): (), (shape, dtype, device): (S, DType, &Device)) -> Result<Self::Output> {
        let shape = shape.into();
        let expected = shape.checked_elem_count()?;
        Tensor::allocate(device, shape, expected, |device, shape| {
            device.ones(shape, dtype)
        })
    }
}

impl<D: TensorElement, S: Into<Shape>> Eager<(), (D, S, &Device)> for primitives::Full {
    type Output = Tensor;

    fn eager(self, (): (), (value, shape, device): (D, S, &Device)) -> Result<Self::Output> {
        let shape = shape.into();
        let count = shape.checked_elem_count()?;
        Tensor::allocate(device, shape, count, |device, _| {
            device.storage_from_exact_writer(count, |out| out.extend_repeated(value, count))
        })
    }
}

impl<D: RangeElement> Eager<(), (D, D, &Device)> for primitives::Arange {
    type Output = Tensor;

    fn eager(self, (): (), (start, end, device): (D, D, &Device)) -> Result<Self::Output> {
        Tensor::arange_step(start, end, D::one(), device)
    }
}

impl<D: RangeElement> Eager<(), (D, D, D, &Device)> for primitives::ArangeStep {
    type Output = Tensor;

    fn eager(self, (): (), (start, end, step, device): (D, D, D, &Device)) -> Result<Self::Output> {
        if step == D::zero() {
            return Err(Error::InvalidRangeStep);
        }

        if let Some(len) = D::range_len(start, end, step)? {
            let mut current = start;
            return Tensor::from_exact_writer(len, device, |output| {
                for _ in 0..len {
                    output.write_next(current)?;
                    current = current.checked_add(step).ok_or(Error::RangeOverflow)?;
                }
                Ok(())
            });
        }
        let increasing = step > D::zero();
        let mut current = start;
        let mut values = Vec::new();
        while if increasing {
            current < end
        } else {
            current > end
        } {
            values.push(current);
            let next = current.checked_add(step).ok_or(Error::RangeOverflow)?;
            if (increasing && next <= current) || (!increasing && next >= current) {
                return Err(Error::RangeOverflow);
            }
            current = next;
        }

        let len = values.len();
        Tensor::from_vec(values, len, device)
    }
}

impl Eager<[&Tensor; 1], ()> for primitives::ZerosLike {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (): ()) -> Result<Self::Output> {
        Tensor::zeros(this.shape().clone(), this.dtype(), this.device())
    }
}

impl Eager<[&Tensor; 1], ()> for primitives::OnesLike {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (): ()) -> Result<Self::Output> {
        Tensor::ones(this.shape().clone(), this.dtype(), this.device())
    }
}
