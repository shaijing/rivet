use crate::{DType, ExactOutput, OpId, PjrtStorage, Result, Shape, TensorElement};

/// Physical placement on the PJRT runtime.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Device {
    #[default]
    Cpu,
    Cuda(usize),
}

impl Device {
    /// Query an operation without allocating tensor storage.
    pub fn op_info(&self, id: OpId) -> crate::OpInfo {
        crate::OpInfo {
            definition: id.primitive(),
            kernel: self.kernel(id),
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

    pub fn is_cpu(&self) -> bool {
        matches!(self, Self::Cpu)
    }
    /// Whether CPU reads and exclusive host writes are available.
    pub fn is_host_accessible(&self) -> bool {
        matches!(self, Self::Cpu)
    }
    pub fn same_device(&self, rhs: &Self) -> bool {
        self == rhs
    }

    /// Look up a direct backend implementation. Views and composites have none.
    pub fn kernel(&self, _op: OpId) -> Option<&'static crate::backend::KernelDef> {
        None
    }

    /// Direct backend implementations in the public operation order.
    pub fn kernels(&self) -> impl Iterator<Item = &'static crate::backend::KernelDef> + '_ {
        OpId::ALL.iter().filter_map(|&id| self.kernel(id))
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

    pub(crate) fn zeros(&self, shape: &Shape, dtype: DType) -> Result<PjrtStorage> {
        Ok(PjrtStorage::from_host(crate::host_kernels::zeros(
            shape, dtype,
        )?))
    }

    pub(crate) fn ones(&self, shape: &Shape, dtype: DType) -> Result<PjrtStorage> {
        Ok(PjrtStorage::from_host(crate::host_kernels::ones(
            shape, dtype,
        )?))
    }

    pub(crate) fn storage_from_vec<T: TensorElement>(&self, data: Vec<T>) -> Result<PjrtStorage> {
        Ok(PjrtStorage::from_host(T::into_host_storage(data)?))
    }

    pub(crate) fn storage_from_slice<T: TensorElement>(&self, data: &[T]) -> Result<PjrtStorage> {
        Ok(PjrtStorage::from_host(T::into_host_storage_iter(
            data.iter().copied(),
        )?))
    }

    pub(crate) fn storage_from_exact_iter<T, I>(&self, data: I) -> Result<PjrtStorage>
    where
        T: TensorElement,
        I: ExactSizeIterator<Item = T>,
    {
        Ok(PjrtStorage::from_host(T::into_host_storage_iter(data)?))
    }

    pub(crate) fn storage_from_exact_try_iter<T, I>(&self, data: I) -> Result<PjrtStorage>
    where
        T: TensorElement,
        I: ExactSizeIterator<Item = Result<T>>,
    {
        Ok(PjrtStorage::from_host(T::try_into_host_storage_iter(data)?))
    }

    pub(crate) fn storage_from_exact_fn<T, F>(&self, len: usize, fill: F) -> Result<PjrtStorage>
    where
        T: TensorElement,
        F: FnOnce(&mut dyn FnMut(T) -> Result<()>) -> Result<()>,
    {
        Ok(PjrtStorage::from_host(T::into_host_storage_with(
            len, fill,
        )?))
    }

    pub(crate) fn storage_from_exact_writer<T, F>(&self, len: usize, fill: F) -> Result<PjrtStorage>
    where
        T: TensorElement,
        F: FnOnce(&mut ExactOutput<T>) -> Result<()>,
    {
        Ok(PjrtStorage::from_host(T::into_host_storage_writer(
            len, fill,
        )?))
    }
}
