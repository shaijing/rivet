#[cfg(feature = "cuda")]
use crate::backend::cuda;
use std::hash::{Hash, Hasher};

use crate::backend::{BackendDevice, native::CpuDevice};
use crate::{DType, ExactOutput, OpId, Result, Shape, Storage, TensorElement};

/// Logical device locations, separate from backend runtime handles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceLocation {
    Cpu,
    #[cfg(feature = "cuda")]
    Cuda(usize),
}

#[derive(Debug, Clone, Default)]
pub enum Device {
    #[default]
    Cpu,
    #[cfg(feature = "cuda")]
    Cuda(usize),
}

impl PartialEq for Device {
    fn eq(&self, rhs: &Self) -> bool {
        self.same_device(rhs)
    }
}

impl Eq for Device {}

impl Hash for Device {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.location().hash(state);
    }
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

    pub fn location(&self) -> DeviceLocation {
        match self {
            Self::Cpu => DeviceLocation::Cpu,
            #[cfg(feature = "cuda")]
            Self::Cuda(index) => DeviceLocation::Cuda(*index),
        }
    }

    pub fn is_cpu(&self) -> bool {
        matches!(self, Self::Cpu)
    }

    pub fn same_device(&self, rhs: &Self) -> bool {
        match (self, rhs) {
            (Self::Cpu, Self::Cpu) => true,
            #[cfg(feature = "cuda")]
            (Self::Cuda(a), Self::Cuda(b)) => a == b,
            #[cfg(feature = "cuda")]
            _ => false,
        }
    }

    /// Look up a direct backend implementation. Views and composites have none.
    pub fn kernel(&self, op: OpId) -> Option<&'static crate::backend::KernelDef> {
        match self {
            Self::Cpu => CpuDevice.kernel(op),
            #[cfg(feature = "cuda")]
            Self::Cuda(index) => cuda::CudaDevice::new(*index).kernel(op),
        }
    }

    /// Direct backend implementations in the public operation order.
    pub fn kernels(&self) -> impl Iterator<Item = &'static crate::backend::KernelDef> + '_ {
        OpId::ALL.iter().filter_map(|&id| self.kernel(id))
    }

    /// All supported primary data types, including views and composites.
    pub fn supported_dtypes(&self, op: OpId) -> &'static [DType] {
        match self {
            Self::Cpu => CpuDevice.supported_dtypes(op),
            #[cfg(feature = "cuda")]
            Self::Cuda(index) => cuda::CudaDevice::new(*index).supported_dtypes(op),
        }
    }

    /// Query support for a data dtype. Shapes and auxiliary inputs are
    /// validated separately when the operation runs.
    pub fn supports(&self, op: OpId, dtype: DType) -> bool {
        match self {
            Self::Cpu => CpuDevice.supports(op, dtype),
            #[cfg(feature = "cuda")]
            Self::Cuda(index) => cuda::CudaDevice::new(*index).supports(op, dtype),
        }
    }

    /// Registered operations supported for the primary data dtype.
    pub fn supported_ops(&self, dtype: DType) -> impl Iterator<Item = OpId> + '_ {
        OpId::all()
            .iter()
            .copied()
            .filter(move |&op| self.supports(op, dtype))
    }

    /// Waits for work submitted to this device. CPU is already synchronous.
    pub fn synchronize(&self) -> Result<()> {
        match self {
            Self::Cpu => CpuDevice.synchronize(),
            #[cfg(feature = "cuda")]
            Self::Cuda(index) => cuda::CudaDevice::new(*index).synchronize(),
        }
    }

    /// Allocates backend storage through the logical device dispatch boundary.
    ///
    /// Tensor constructors should use these helpers instead of matching on a
    /// concrete backend and wrapping the result in `Storage` themselves. This
    /// keeps backend allocation and runtime dispatch in one place.
    pub(crate) fn zeros(&self, shape: &Shape, dtype: DType) -> Result<Storage> {
        match self {
            Self::Cpu => Ok(Storage::Cpu(CpuDevice.zeros(shape, dtype)?)),
            #[cfg(feature = "cuda")]
            Self::Cuda(index) => Ok(cuda::CudaDevice::new(*index).zeros(shape, dtype)?.storage()),
        }
    }

    pub(crate) fn ones(&self, shape: &Shape, dtype: DType) -> Result<Storage> {
        match self {
            Self::Cpu => Ok(Storage::Cpu(CpuDevice.ones(shape, dtype)?)),
            #[cfg(feature = "cuda")]
            Self::Cuda(index) => Ok(cuda::CudaDevice::new(*index).ones(shape, dtype)?.storage()),
        }
    }

    pub(crate) fn storage_from_vec<T: TensorElement>(&self, data: Vec<T>) -> Result<Storage> {
        match self {
            Self::Cpu => Ok(Storage::Cpu(CpuDevice.storage_from_vec(data)?)),
            #[cfg(feature = "cuda")]
            Self::Cuda(index) => Ok(cuda::CudaDevice::new(*index)
                .storage_from_vec(data)?
                .storage()),
        }
    }

    pub(crate) fn storage_from_slice<T: TensorElement>(&self, data: &[T]) -> Result<Storage> {
        match self {
            Self::Cpu => Ok(Storage::Cpu(CpuDevice.storage_from_slice(data)?)),
            #[cfg(feature = "cuda")]
            Self::Cuda(index) => Ok(cuda::CudaDevice::new(*index)
                .storage_from_slice(data)?
                .storage()),
        }
    }

    pub(crate) fn storage_from_exact_iter<T, I>(&self, data: I) -> Result<Storage>
    where
        T: TensorElement,
        I: ExactSizeIterator<Item = T>,
    {
        match self {
            Self::Cpu => Ok(Storage::Cpu(T::into_cpu_storage_iter(data)?)),
            #[cfg(feature = "cuda")]
            Self::Cuda(index) => cuda::from_host(*index, T::into_cpu_storage_iter(data)?),
        }
    }

    pub(crate) fn storage_from_exact_try_iter<T, I>(&self, data: I) -> Result<Storage>
    where
        T: TensorElement,
        I: ExactSizeIterator<Item = Result<T>>,
    {
        match self {
            Self::Cpu => Ok(Storage::Cpu(T::try_into_cpu_storage_iter(data)?)),
            #[cfg(feature = "cuda")]
            Self::Cuda(index) => cuda::from_host(*index, T::try_into_cpu_storage_iter(data)?),
        }
    }

    pub(crate) fn storage_from_exact_fn<T, F>(&self, len: usize, fill: F) -> Result<Storage>
    where
        T: TensorElement,
        F: FnOnce(&mut dyn FnMut(T) -> Result<()>) -> Result<()>,
    {
        match self {
            Self::Cpu => Ok(Storage::Cpu(T::into_cpu_storage_with(len, fill)?)),
            #[cfg(feature = "cuda")]
            Self::Cuda(index) => cuda::from_host(*index, T::into_cpu_storage_with(len, fill)?),
        }
    }

    pub(crate) fn storage_from_exact_writer<T, F>(&self, len: usize, fill: F) -> Result<Storage>
    where
        T: TensorElement,
        F: FnOnce(&mut ExactOutput<T>) -> Result<()>,
    {
        match self {
            Self::Cpu => Ok(Storage::Cpu(T::into_cpu_storage_writer(len, fill)?)),
            #[cfg(feature = "cuda")]
            Self::Cuda(index) => cuda::from_host(*index, T::into_cpu_storage_writer(len, fill)?),
        }
    }
}
