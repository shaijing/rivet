use crate::{DType, ExactOutput, OpId, Result, Shape, Storage, TensorElement};

/// Independent host memory or a physical PJRT device.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Device {
    Host,
    #[default]
    Cpu,
    Cuda(usize),
}

impl Device {
    /// Query an operation without allocating tensor storage.
    pub fn op_info(&self, id: OpId) -> crate::OpInfo {
        crate::OpInfo {
            definition: id.primitive(),
            supported_dtypes: self.supported_dtypes(id),
        }
    }

    /// Iterate in registration order, optionally filtering by primary dtype.
    pub fn op_registry(&self, dtype: Option<DType>) -> impl Iterator<Item = crate::OpInfo> + '_ {
        crate::PRIMITIVES
            .iter()
            .filter(move |def| dtype.is_none_or(|t| self.supports(def.id, t)))
            .map(move |def| self.op_info(def.id))
    }

    pub fn is_host(&self) -> bool {
        matches!(self, Self::Host)
    }
    pub fn lowering_target(self) -> Option<crate::LoweringTarget> {
        match self {
            Self::Host => None,
            Self::Cpu => Some(crate::LoweringTarget::Cpu),
            Self::Cuda(_) => Some(crate::LoweringTarget::Cuda),
        }
    }

    pub fn is_cpu(&self) -> bool {
        matches!(self, Self::Cpu)
    }
    /// Whether CPU reads and exclusive host writes are available.
    pub fn is_host_accessible(&self) -> bool {
        matches!(self, Self::Host | Self::Cpu)
    }
    pub fn same_device(&self, rhs: &Self) -> bool {
        self == rhs
    }

    /// All supported primary data types, including views and composites.
    pub fn supported_dtypes(&self, op: OpId) -> &'static [DType] {
        crate::backend::xla::supported_dtypes(op, *self)
    }

    /// Query support for a data dtype. Shapes and auxiliary inputs are
    /// validated separately when the operation runs.
    pub fn supports(&self, op: OpId, dtype: DType) -> bool {
        self.supported_dtypes(op).contains(&dtype)
    }

    /// Registered operations supported for the primary data dtype.
    pub fn supported_ops(&self, dtype: DType) -> impl Iterator<Item = OpId> + '_ {
        OpId::all()
            .iter()
            .copied()
            .filter(move |&op| self.supports(op, dtype))
    }

    /// Wait for outstanding work on the physical device.
    pub fn synchronize(&self) -> Result<()> {
        crate::backend::xla::synchronize(*self)
    }

    pub(crate) fn zeros(&self, shape: &Shape, dtype: DType) -> Result<Storage> {
        Ok(Storage::from_host(rivet_host::zeros(shape.dims(), dtype)?))
    }

    pub(crate) fn ones(&self, shape: &Shape, dtype: DType) -> Result<Storage> {
        Ok(Storage::from_host(rivet_host::ones(shape.dims(), dtype)?))
    }

    pub(crate) fn storage_from_vec<T: TensorElement>(&self, data: Vec<T>) -> Result<Storage> {
        Ok(Storage::from_host(T::into_buffer(data)?))
    }

    pub(crate) fn storage_from_slice<T: TensorElement>(&self, data: &[T]) -> Result<Storage> {
        Ok(Storage::from_host(T::into_buffer_iter(
            data.iter().copied(),
        )?))
    }

    pub(crate) fn storage_from_exact_iter<T, I>(&self, data: I) -> Result<Storage>
    where
        T: TensorElement,
        I: ExactSizeIterator<Item = T>,
    {
        Ok(Storage::from_host(T::into_buffer_iter(data)?))
    }

    pub(crate) fn storage_from_exact_try_iter<T, I>(&self, data: I) -> Result<Storage>
    where
        T: TensorElement,
        I: ExactSizeIterator<Item = Result<T>>,
    {
        Ok(Storage::from_host(T::try_into_buffer_iter(data)?))
    }

    pub(crate) fn storage_from_exact_fn<T, F>(&self, len: usize, fill: F) -> Result<Storage>
    where
        T: TensorElement,
        F: FnOnce(&mut dyn FnMut(T) -> Result<()>) -> Result<()>,
    {
        self.storage_from_exact_writer(len, |out| fill(&mut |v| out.write_next(v)))
    }

    pub(crate) fn storage_from_exact_writer<T, F>(&self, len: usize, fill: F) -> Result<Storage>
    where
        T: TensorElement,
        F: FnOnce(&mut ExactOutput<T>) -> Result<()>,
    {
        let mut out = ExactOutput::new(len)?;
        fill(&mut out)?;
        Ok(Storage::from_host(rivet_host::HostBuffer::from(
            out.finish()?,
        )))
    }
}
