use std::sync::Arc;

use crate::backend::xla::PjrtBufferExt;
use crate::tensor::ops::Eager;
use crate::tensor::{ConcreteTensor, Tensor, Tensor_, TensorId, TensorRepr, TensorSpec};
use crate::{DType, Device, Error, ExactOutput, Layout, Result, Shape, TensorElement};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Construction;
    31: Full => Tensor::full, Factory, Fixed(0) -> Tensor [value, shape, dtype, device] => factory eager(shared all) jvp(Independent);
    32: Arange => Tensor::arange, Factory, Fixed(0) -> Tensor [start, end, dtype, device] => factory eager(shared all) jvp(Independent);
    271: Zeros => Tensor::zeros, Factory, Fixed(0) -> Tensor [shape, dtype, device] => factory eager(shared all) jvp(Independent);
    272: Ones => Tensor::ones, Factory, Fixed(0) -> Tensor [shape, dtype, device] => factory eager(shared all) jvp(Independent);
    273: ZerosLike => Tensor::zeros_like, Factory, Fixed(1) -> Tensor [] => preserve eager(shared all) jvp(Zero) batch(Elementwise) ir(Plain "rivet.zeros_like") lowering(StableHlo);
    274: OnesLike => Tensor::ones_like, Factory, Fixed(1) -> Tensor [] => preserve eager(shared all) jvp(Zero) batch(Elementwise) ir(Plain "rivet.ones_like") lowering(StableHlo);
    275: ArangeStep => Tensor::arange_step, Factory, Fixed(0) -> Tensor [start, end, step, dtype, device] => factory eager(shared all) jvp(Independent);
}

pub use rivet_kernels::factory::RangeElement;
impl Tensor {
    fn from_validated_parts(
        storage: rivet_pjrt::PjrtBuffer,
        layout: Layout,
        dtype: DType,
        device: Device,
    ) -> Self {
        let (shape, layout) = layout.into_parts();
        Self::from_concrete(
            TensorSpec::new(shape, dtype, device),
            ConcreteTensor::new(storage, layout),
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
        storage: rivet_pjrt::PjrtBuffer,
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
        if !storage.tensor_device().same_device(&device) {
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
            self.storage()?.clone(),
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
    pub(crate) fn from_exact_owned_storage(
        storage: rivet_pjrt::PjrtBuffer,
        shape: Shape,
    ) -> Result<Self> {
        let expected = shape.checked_elem_count()?;
        Self::from_counted_storage(storage, shape, expected)
    }

    // Constructors that already checked the shape before allocating can
    // reuse that count while still validating the backend's output length.
    fn from_counted_storage(
        storage: rivet_pjrt::PjrtBuffer,
        shape: Shape,
        expected: usize,
    ) -> Result<Self> {
        let actual = storage.len();
        if expected != actual {
            return Err(Error::ShapeMismatch { expected, actual });
        }
        let dtype = storage.dtype();
        let device = storage.tensor_device();
        Ok(Self::from_validated_parts(
            storage,
            Layout::contiguous(shape),
            dtype,
            device,
        ))
    }

    /// Creates a tensor from an owned, exactly-sized storage allocation.
    pub fn from_storage(
        storage: rivet_pjrt::PjrtBuffer,
        shape: impl Into<Shape>,
        device: &Device,
    ) -> Result<Self> {
        let shape = shape.into();
        let expected = shape.checked_elem_count()?;
        let actual = storage.len();
        if expected != actual {
            return Err(Error::ShapeMismatch { expected, actual });
        }
        if !storage.tensor_device().same_device(device) {
            return Err(Error::DeviceMismatch);
        }
        let dtype = storage.dtype();
        Ok(Self::from_validated_parts(
            storage,
            Layout::contiguous(shape),
            dtype,
            device.clone(),
        ))
    }

    /// Import aligned typed data directly into PJRT CPU, or upload it to CUDA.
    pub fn from_aligned_buffer<T: TensorElement>(
        data: crate::AlignedBuffer<T>,
        shape: impl Into<Shape>,
        device: &Device,
    ) -> Result<Self> {
        let shape = shape.into();
        let expected = shape.checked_elem_count()?;
        let actual = data.len();
        if actual != expected {
            return Err(Error::ShapeMismatch { expected, actual });
        }
        let storage = rivet_pjrt::PjrtBuffer::import(data, shape.dims(), *device)?;
        Ok(Self::from_validated_parts(
            storage,
            Layout::contiguous(shape),
            T::DTYPE,
            *device,
        ))
    }

    pub fn from_vec<T, S>(data: Vec<T>, shape: S, device: &Device) -> Result<Self>
    where
        T: TensorElement,
        S: Into<Shape>,
    {
        Self::from_slice(&data, shape, device)
    }

    pub fn from_slice<T, S>(data: &[T], shape: S, device: &Device) -> Result<Self>
    where
        T: TensorElement,
        S: Into<Shape>,
    {
        let shape = shape.into();
        let expected = shape.checked_elem_count()?;
        if data.len() != expected {
            return Err(Error::ShapeMismatch {
                expected,
                actual: data.len(),
            });
        }
        let storage = rivet_pjrt::PjrtBuffer::upload(
            bytemuck::cast_slice(data),
            T::DTYPE,
            shape.dims(),
            *device,
        )?;
        Ok(Self::from_validated_parts(
            storage,
            Layout::contiguous(shape),
            T::DTYPE,
            *device,
        ))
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
        Tensor::from_exact_writer(shape, device, |out| out.extend_exact(iter))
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
        Tensor::from_exact_writer(shape, device, |out| {
            for value in iter {
                out.write_next(value?)?;
            }
            Ok(())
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
        Tensor::from_exact_writer(shape, device, |out| fill(&mut |v| out.write_next(v)))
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
        let mut out = ExactOutput::new(count)?;
        fill(&mut out)?;
        Self::from_aligned_buffer(out.finish()?, shape, device)
    }

    /// Creates values in the half-open interval `[start, end)` with step one.
    pub fn arange<D>(start: D, end: D, device: &Device) -> Result<Self>
    where
        D: RangeElement + crate::TensorElement,
    {
        bind(primitives::Arange, (), (start, end, device))
    }

    /// Creates values in a half-open range using an explicit step.
    pub fn arange_step<D>(start: D, end: D, step: D, device: &Device) -> Result<Self>
    where
        D: RangeElement + crate::TensorElement,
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
        numeric_type!(dtype, |T| {
            let value = <T as rivet_kernels::ReduceElement>::from_f64(0.0);
            Tensor::from_exact_writer(shape, device, |out| out.extend_repeated(value, expected))
        })
    }
}

impl<S: Into<Shape>> Eager<(), (S, DType, &Device)> for primitives::Ones {
    type Output = Tensor;

    fn eager(self, (): (), (shape, dtype, device): (S, DType, &Device)) -> Result<Self::Output> {
        let shape = shape.into();
        let expected = shape.checked_elem_count()?;
        numeric_type!(dtype, |T| {
            let value = <T as rivet_kernels::ReduceElement>::from_f64(1.0);
            Tensor::from_exact_writer(shape, device, |out| out.extend_repeated(value, expected))
        })
    }
}

impl<D: TensorElement, S: Into<Shape>> Eager<(), (D, S, &Device)> for primitives::Full {
    type Output = Tensor;

    fn eager(self, (): (), (value, shape, device): (D, S, &Device)) -> Result<Self::Output> {
        let shape = shape.into();
        let count = shape.checked_elem_count()?;
        Tensor::from_exact_writer(shape, device, |out| out.extend_repeated(value, count))
    }
}

impl<D: RangeElement + crate::TensorElement> Eager<(), (D, D, &Device)> for primitives::Arange {
    type Output = Tensor;

    fn eager(self, (): (), (start, end, device): (D, D, &Device)) -> Result<Self::Output> {
        Tensor::arange_step(start, end, D::one(), device)
    }
}

impl<D: RangeElement + crate::TensorElement> Eager<(), (D, D, D, &Device)>
    for primitives::ArangeStep
{
    type Output = Tensor;

    fn eager(self, (): (), (start, end, step, device): (D, D, D, &Device)) -> Result<Self::Output> {
        if step == D::zero() {
            return Err(Error::InvalidRangeStep);
        }

        if let Some(len) = D::range_len(start, end, step)? {
            return Tensor::from_exact_writer(len, device, |out| {
                Ok(rivet_kernels::factory::write_range(
                    start,
                    step,
                    len,
                    &mut out.builder,
                )?)
            });
        }
        let values = rivet_kernels::factory::floating_range(start, end, step)?;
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
