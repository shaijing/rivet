use crate::backend::BackendStorage;
use crate::cpu_backend::CpuStorage;
use crate::ops::{BinaryOp, CmpOp, ReduceOp, UnaryOp};
use crate::{DType, Device, Error, Layout, Result, Shape, WithDType};

/// Backend storage. Storage itself is deliberately not `Clone`; cloning an
/// allocation is explicit through `try_clone`.
#[derive(Debug)]
pub enum Storage {
    Cpu(CpuStorage),
    #[cfg(feature = "nvidia-cuda")]
    Cuda(crate::CudaStorage),
}

impl Storage {
    pub(crate) fn cpu(&self) -> Result<&CpuStorage> {
        match self {
            Self::Cpu(data) => Ok(data),
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(_) => Err(Error::UnsupportedBackendOperation {
                op: "CPU storage access (copy to cpu first)",
            }),
        }
    }
    pub(crate) fn cpu_mut(&mut self) -> Result<&mut CpuStorage> {
        match self {
            Self::Cpu(data) => Ok(data),
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(_) => Err(Error::UnsupportedBackendOperation {
                op: "mutable CPU storage",
            }),
        }
    }

    // Keep backend matches explicit. Adding a new storage variant must add a
    // deliberate implementation branch to every operation rather than
    // silently falling back to the CPU backend.

    // Immutable CUDA allocations can be saved for backward even though
    // external mutable ownership transfer is restricted to CPU storage.
    #[cfg(feature = "autograd")]
    pub(crate) fn is_rivet_owned(&self) -> bool {
        match self {
            Self::Cpu(_) => true,
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(_) => true,
        }
    }

    /// Returns whether this backend can be handed to a mutable external
    /// consumer after all Rivet aliases have been removed.
    ///
    /// Read-only and externally owned backends must not be exposed through an
    /// ownership-transferring mutable interface, even when their `Arc` count
    /// happens to be one.
    pub fn can_transfer_exclusively(&self) -> bool {
        matches!(self, Self::Cpu(_))
    }

    pub(crate) fn binary(
        lhs: &Self,
        lhs_layout: &Layout,
        rhs: &Self,
        rhs_layout: &Layout,
        op: BinaryOp,
    ) -> Result<Self> {
        match (lhs, rhs) {
            #[cfg(feature = "nvidia-cuda")]
            (Self::Cuda(x), Self::Cuda(y)) => {
                x.binary(lhs_layout, y, rhs_layout, op).map(Self::Cuda)
            }
            (Self::Cpu(lhs), Self::Cpu(rhs)) => {
                Ok(Self::Cpu(lhs.binary(lhs_layout, rhs, rhs_layout, op)?))
            }
            #[cfg(feature = "nvidia-cuda")]
            _ => Err(Error::DeviceMismatch),
        }
    }

    pub(crate) fn binary_scalar<T: WithDType>(
        storage: &Self,
        layout: &Layout,
        scalar: T,
        op: BinaryOp,
    ) -> Result<Self> {
        match storage {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(x) => x.scalar(layout, scalar, op).map(Self::Cuda),
            Self::Cpu(storage) => Ok(Self::Cpu(storage.binary_scalar(layout, scalar, op)?)),
        }
    }

    pub(crate) fn matmul(
        lhs: &Self,
        lhs_layout: &Layout,
        rhs: &Self,
        rhs_layout: &Layout,
    ) -> Result<Self> {
        match (lhs, rhs) {
            #[cfg(feature = "nvidia-cuda")]
            (Self::Cuda(x), Self::Cuda(y)) => x.matmul(lhs_layout, y, rhs_layout).map(Self::Cuda),
            (Self::Cpu(lhs), Self::Cpu(rhs)) => {
                Ok(Self::Cpu(lhs.matmul(lhs_layout, rhs, rhs_layout)?))
            }
            #[cfg(feature = "nvidia-cuda")]
            _ => Err(Error::DeviceMismatch),
        }
    }

    pub(crate) fn affine(storage: &Self, layout: &Layout, mul: f64, add: f64) -> Result<Self> {
        match storage {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(x) => x.affine(layout, mul, add).map(Self::Cuda),
            Self::Cpu(storage) => Ok(Self::Cpu(storage.affine(layout, mul, add)?)),
        }
    }

    pub(crate) fn elu(storage: &Self, layout: &Layout, alpha: f64) -> Result<Self> {
        match storage {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(x) => x.numeric_unary(layout, "elu", alpha).map(Self::Cuda),
            Self::Cpu(storage) => Ok(Self::Cpu(storage.elu(layout, alpha)?)),
        }
    }

    pub(crate) fn powf(storage: &Self, layout: &Layout, exponent: f64) -> Result<Self> {
        match storage {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(x) => x.numeric_unary(layout, "powf", exponent).map(Self::Cuda),
            Self::Cpu(storage) => Ok(Self::Cpu(storage.powf(layout, exponent)?)),
        }
    }

    pub(crate) fn pow(
        lhs: &Self,
        lhs_layout: &Layout,
        rhs: &Self,
        rhs_layout: &Layout,
    ) -> Result<Self> {
        match (lhs, rhs) {
            (Self::Cpu(lhs), Self::Cpu(rhs)) => {
                Ok(Self::Cpu(lhs.pow(lhs_layout, rhs, rhs_layout)?))
            }
            #[cfg(feature = "nvidia-cuda")]
            (Self::Cuda(a), Self::Cuda(b)) => a
                .numeric_pair(lhs_layout, b, rhs_layout, "pow")
                .map(Self::Cuda),
            #[cfg(feature = "nvidia-cuda")]
            _ => Err(Error::DeviceMismatch),
        }
    }

    pub(crate) fn dot(
        lhs: &Self,
        lhs_layout: &Layout,
        rhs: &Self,
        rhs_layout: &Layout,
    ) -> Result<Self> {
        match (lhs, rhs) {
            (Self::Cpu(lhs), Self::Cpu(rhs)) => {
                Ok(Self::Cpu(lhs.dot(lhs_layout, rhs, rhs_layout)?))
            }
            #[cfg(feature = "nvidia-cuda")]
            (Self::Cuda(lhs), Self::Cuda(rhs)) => lhs
                .vector_scalar(lhs_layout, Some((rhs, rhs_layout)), false)
                .map(Self::Cuda),
            #[cfg(feature = "nvidia-cuda")]
            _ => Err(Error::DeviceMismatch),
        }
    }

    pub(crate) fn norm(storage: &Self, layout: &Layout) -> Result<Self> {
        match storage {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(s) => s.vector_scalar(layout, None, false).map(Self::Cuda),
            Self::Cpu(storage) => Ok(Self::Cpu(storage.norm(layout)?)),
        }
    }

    pub(crate) fn cumsum(storage: &Self, layout: &Layout, dim: usize) -> Result<Self> {
        match storage {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(_) => Err(Error::UnsupportedBackendOperation { op: "cumsum" }),
            Self::Cpu(storage) => Ok(Self::Cpu(storage.cumsum(layout, dim)?)),
        }
    }

    pub(crate) fn log_sum_exp(storage: &Self, layout: &Layout, dim: usize) -> Result<Self> {
        match storage {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(_) => Err(Error::UnsupportedBackendOperation { op: "log_sum_exp" }),
            Self::Cpu(storage) => Ok(Self::Cpu(storage.log_sum_exp(layout, dim)?)),
        }
    }

    pub(crate) fn flip(storage: &Self, layout: &Layout, dims: &[usize]) -> Result<Self> {
        match storage {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(storage) => storage.flip(layout, dims).map(Self::Cuda),
            Self::Cpu(storage) => Ok(Self::Cpu(storage.flip(layout, dims)?)),
        }
    }

    pub(crate) fn gather(
        storage: &Self,
        layout: &Layout,
        indexes: &Self,
        indexes_layout: &Layout,
        dim: usize,
    ) -> Result<Self> {
        match (storage, indexes) {
            (Self::Cpu(storage), Self::Cpu(indexes)) => Ok(Self::Cpu(storage.gather(
                layout,
                indexes,
                indexes_layout,
                dim,
            )?)),
            #[cfg(feature = "nvidia-cuda")]
            (Self::Cuda(a), Self::Cuda(ids)) => a
                .indexed(layout, (ids, indexes_layout), None, dim, "gather")
                .map(Self::Cuda),
            #[cfg(feature = "nvidia-cuda")]
            _ => Err(Error::DeviceMismatch),
        }
    }

    pub(crate) fn index_select(
        storage: &Self,
        layout: &Layout,
        indexes: &Self,
        indexes_layout: &Layout,
        dim: usize,
    ) -> Result<Self> {
        match (storage, indexes) {
            (Self::Cpu(storage), Self::Cpu(indexes)) => Ok(Self::Cpu(storage.index_select(
                layout,
                indexes,
                indexes_layout,
                dim,
            )?)),
            #[cfg(feature = "nvidia-cuda")]
            (Self::Cuda(a), Self::Cuda(ids)) => a
                .indexed(layout, (ids, indexes_layout), None, dim, "index_select")
                .map(Self::Cuda),
            #[cfg(feature = "nvidia-cuda")]
            _ => Err(Error::DeviceMismatch),
        }
    }

    pub(crate) fn scatter(
        (storage, layout): (&Self, &Layout),
        (indexes, indexes_layout): (&Self, &Layout),
        (source, source_layout): (&Self, &Layout),
        dim: usize,
        add: bool,
    ) -> Result<Self> {
        match (storage, indexes, source) {
            (Self::Cpu(storage), Self::Cpu(indexes), Self::Cpu(source)) => {
                Ok(Self::Cpu(storage.scatter(
                    layout,
                    (indexes, indexes_layout),
                    (source, source_layout),
                    dim,
                    add,
                )?))
            }
            #[cfg(feature = "nvidia-cuda")]
            (Self::Cuda(a), Self::Cuda(ids), Self::Cuda(src)) => a
                .indexed(
                    layout,
                    (ids, indexes_layout),
                    Some((src, source_layout)),
                    dim,
                    if add { "scatter_add" } else { "scatter" },
                )
                .map(Self::Cuda),
            #[cfg(feature = "nvidia-cuda")]
            _ => Err(Error::DeviceMismatch),
        }
    }

    pub(crate) fn index_add(
        storage: &Self,
        layout: &Layout,
        indexes: &Self,
        indexes_layout: &Layout,
        source: &Self,
        source_layout: &Layout,
        dim: usize,
    ) -> Result<Self> {
        match (storage, indexes, source) {
            (Self::Cpu(storage), Self::Cpu(indexes), Self::Cpu(source)) => Ok(Self::Cpu(
                storage.index_add(layout, indexes, indexes_layout, source, source_layout, dim)?,
            )),
            #[cfg(feature = "nvidia-cuda")]
            (Self::Cuda(a), Self::Cuda(ids), Self::Cuda(src)) => a
                .indexed(
                    layout,
                    (ids, indexes_layout),
                    Some((src, source_layout)),
                    dim,
                    "index_add",
                )
                .map(Self::Cuda),
            #[cfg(feature = "nvidia-cuda")]
            _ => Err(Error::DeviceMismatch),
        }
    }

    pub(crate) fn elementwise(
        &self,
        layout: &Layout,
        op: crate::ops::ElementwiseOp,
    ) -> Result<Self> {
        match self {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(x) => x.elementwise(layout, op).map(Self::Cuda),
            Self::Cpu(storage) => Ok(Self::Cpu(storage.elementwise(layout, op)?)),
        }
    }

    pub(crate) fn unary(storage: &Self, layout: &Layout, op: UnaryOp) -> Result<Self> {
        match storage {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(x) => x.unary(layout, op).map(Self::Cuda),
            Self::Cpu(storage) => Ok(Self::Cpu(storage.unary(layout, op)?)),
        }
    }

    pub(crate) fn cmp(
        lhs: &Self,
        lhs_layout: &Layout,
        rhs: &Self,
        rhs_layout: &Layout,
        op: CmpOp,
    ) -> Result<Self> {
        match (lhs, rhs) {
            (Self::Cpu(lhs), Self::Cpu(rhs)) => {
                Ok(Self::Cpu(lhs.cmp(lhs_layout, rhs, rhs_layout, op)?))
            }
            #[cfg(feature = "nvidia-cuda")]
            (Self::Cuda(x), Self::Cuda(y)) => x.cmp(lhs_layout, y, rhs_layout, op).map(Self::Cuda),
            #[cfg(feature = "nvidia-cuda")]
            _ => Err(Error::DeviceMismatch),
        }
    }

    pub(crate) fn cmp_scalar<T: WithDType>(
        storage: &Self,
        layout: &Layout,
        scalar: T,
        op: CmpOp,
    ) -> Result<Self> {
        match storage {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(x) => x.cmp_scalar(layout, scalar, op).map(Self::Cuda),
            Self::Cpu(storage) => Ok(Self::Cpu(storage.cmp_scalar(layout, scalar, op)?)),
        }
    }

    pub(crate) fn pad(
        &self,
        layout: &Layout,
        shape: &Shape,
        widths: &[(usize, usize)],
        mode: crate::PadMode,
    ) -> Result<Self> {
        match self {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(s) if mode == crate::PadMode::Zero => {
                s.pad_bits(layout, shape, widths, 0).map(Self::Cuda)
            }
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(_) => Err(Error::UnsupportedBackendOperation {
                op: "pad boundary mode",
            }),
            Self::Cpu(storage) => Ok(Self::Cpu(
                storage.pad_boundary(layout, shape, widths, mode)?,
            )),
        }
    }

    pub(crate) fn pad_constant<T: WithDType>(
        &self,
        layout: &Layout,
        shape: &Shape,
        widths: &[(usize, usize)],
        value: T,
    ) -> Result<Self> {
        match self {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(s) => s.pad_constant(layout, shape, widths, value).map(Self::Cuda),
            Self::Cpu(storage) => Ok(Self::Cpu(crate::cpu_backend::padding::pad_constant(
                T::cpu_storage_as_slice(storage)?,
                layout,
                shape,
                widths,
                value,
            )?)),
        }
    }

    pub(crate) fn where_cond(
        condition: &Self,
        condition_layout: &Layout,
        on_true: &Self,
        true_layout: &Layout,
        on_false: &Self,
        false_layout: &Layout,
    ) -> Result<Self> {
        match (condition, on_true, on_false) {
            (Self::Cpu(condition), Self::Cpu(on_true), Self::Cpu(on_false)) => {
                Ok(Self::Cpu(CpuStorage::where_cond(
                    condition,
                    condition_layout,
                    on_true,
                    true_layout,
                    on_false,
                    false_layout,
                )?))
            }
            #[cfg(feature = "nvidia-cuda")]
            (Self::Cuda(mask), Self::Cuda(a), Self::Cuda(b)) => a
                .select(true_layout, b, false_layout, mask, condition_layout)
                .map(Self::Cuda),
            #[cfg(feature = "nvidia-cuda")]
            _ => Err(Error::DeviceMismatch),
        }
    }

    pub(crate) fn reduce_dim(
        storage: &Self,
        layout: &Layout,
        dim: usize,
        keepdim: bool,
        op: ReduceOp,
    ) -> Result<Self> {
        match storage {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(x) => x.reduce(layout, Some(dim), op, false).map(Self::Cuda),
            Self::Cpu(storage) => Ok(Self::Cpu(storage.reduce_dim(layout, dim, keepdim, op)?)),
        }
    }

    pub(crate) fn reduce_all(storage: &Self, layout: &Layout, op: ReduceOp) -> Result<Self> {
        match storage {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(x) => x.reduce(layout, None, op, false).map(Self::Cuda),
            Self::Cpu(storage) => Ok(Self::Cpu(storage.reduce_all(layout, op)?)),
        }
    }

    pub(crate) fn arg_sort_last_dim(
        storage: &Self,
        layout: &Layout,
        descending: bool,
    ) -> Result<Self> {
        match storage {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(_) => Err(Error::UnsupportedBackendOperation {
                op: "arg_sort_last_dim",
            }),
            Self::Cpu(storage) => Ok(Self::Cpu(storage.arg_sort_last_dim(layout, descending)?)),
        }
    }

    pub(crate) fn mean_dim(
        storage: &Self,
        layout: &Layout,
        dim: usize,
        keepdim: bool,
    ) -> Result<Self> {
        match storage {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(x) => x
                .reduce(layout, Some(dim), ReduceOp::Sum, true)
                .map(Self::Cuda),
            Self::Cpu(storage) => Ok(Self::Cpu(storage.mean_dim(layout, dim, keepdim)?)),
        }
    }

    pub(crate) fn mean_all(storage: &Self, layout: &Layout) -> Result<Self> {
        match storage {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(x) => x.reduce(layout, None, ReduceOp::Sum, true).map(Self::Cuda),
            Self::Cpu(storage) => Ok(Self::Cpu(storage.mean_all(layout)?)),
        }
    }

    pub(crate) fn var_dim(
        storage: &Self,
        layout: &Layout,
        dim: usize,
        keepdim: bool,
    ) -> Result<Self> {
        match storage {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(_) => Err(Error::UnsupportedBackendOperation { op: "var_dim" }),
            Self::Cpu(storage) => Ok(Self::Cpu(storage.var_dim(layout, dim, keepdim)?)),
        }
    }

    /// Copies a logical view to a target device as a new contiguous storage.
    pub(crate) fn to_device(
        self: &std::sync::Arc<Self>,
        layout: &Layout,
        device: &Device,
    ) -> Result<Self> {
        // Explicit pairs force each new cross-backend route to choose a
        // transport or return UnsupportedBackendOperation.
        match (self.as_ref(), device) {
            #[cfg(feature = "nvidia-cuda")]
            (Self::Cpu(_), Device::Cuda(d)) => d.upload_shared(self, Some(layout)).map(Self::Cuda),
            #[cfg(feature = "nvidia-cuda")]
            (Self::Cuda(data), Device::Cpu) => data.download(layout).map(Self::Cpu),
            #[cfg(feature = "nvidia-cuda")]
            (Self::Cuda(data), Device::Cuda(d)) => data.copy_to(layout, d).map(Self::Cuda),
            (Self::Cpu(storage), Device::Cpu) => {
                Ok(Self::Cpu(storage.copy_to(layout, &crate::CpuDevice)?))
            }
        }
    }

    pub(crate) fn cat(
        inputs: &[(&Self, &Layout)],
        output_shape: &Shape,
        dim: usize,
    ) -> Result<Self> {
        if inputs.is_empty() {
            return Err(Error::EmptyTensorList);
        }
        #[cfg(feature = "nvidia-cuda")]
        if matches!(inputs[0].0, Self::Cuda(_)) {
            return crate::cuda_backend::join(inputs, output_shape, dim).map(Self::Cuda);
        }
        let cpu_inputs = inputs
            .iter()
            .map(|(storage, layout)| match storage {
                #[cfg(feature = "nvidia-cuda")]
                Self::Cuda(_) => Err(Error::UnsupportedBackendOperation { op: "cat" }),
                Self::Cpu(storage) => Ok((storage, *layout)),
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self::Cpu(CpuStorage::cat(&cpu_inputs, output_shape, dim)?))
    }

    pub(crate) fn stack_dim0(inputs: &[(&Self, &Layout)], output_shape: &Shape) -> Result<Self> {
        if inputs.is_empty() {
            return Err(Error::EmptyTensorList);
        }
        #[cfg(feature = "nvidia-cuda")]
        if matches!(inputs[0].0, Self::Cuda(_)) {
            return crate::cuda_backend::join(inputs, output_shape, 0).map(Self::Cuda);
        }
        let cpu_inputs = inputs
            .iter()
            .map(|(storage, layout)| match storage {
                #[cfg(feature = "nvidia-cuda")]
                Self::Cuda(_) => Err(Error::UnsupportedBackendOperation { op: "stack_dim0" }),
                Self::Cpu(storage) => Ok((storage, *layout)),
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self::Cpu(CpuStorage::stack_dim0(
            &cpu_inputs,
            output_shape,
        )?))
    }

    pub fn dtype(&self) -> DType {
        match self {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(x) => x.dtype(),
            Self::Cpu(storage) => storage.dtype(),
        }
    }

    pub fn device(&self) -> Device {
        match self {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(x) => Device::Cuda(x.device().clone()),
            Self::Cpu(_) => Device::Cpu,
        }
    }

    pub fn same_device(&self, rhs: &Self) -> bool {
        self.device().same_device(&rhs.device())
    }

    pub fn len(&self) -> usize {
        match self {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(x) => x.len(),
            Self::Cpu(storage) => storage.len(),
        }
    }

    /// Whether the backing allocation contains no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn try_clone(&self, layout: &Layout) -> Result<Self> {
        match self {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(x) => x.try_clone(layout).map(Self::Cuda),
            Self::Cpu(storage) => Ok(Self::Cpu(storage.try_clone(layout)?)),
        }
    }

    /// Convert/materialize a logical layout into contiguous storage.
    pub fn to_dtype(&self, layout: &Layout, dtype: DType) -> Result<Self> {
        match self {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(x) => x.to_dtype(layout, dtype).map(Self::Cuda),
            Self::Cpu(storage) => Ok(Self::Cpu(BackendStorage::to_dtype(storage, layout, dtype)?)),
        }
    }
}

/// Validates that every logical element address is representable by a storage
/// allocation. Empty layouts do not address any element and are therefore
/// valid even when their offset is beyond the end of the allocation.
pub(crate) fn validate_layout_for_storage(layout: &Layout, storage_len: usize) -> Result<()> {
    if layout.checked_elem_count()? == 0 {
        return Ok(());
    }

    let Some((_, max_offset)) = layout.storage_bounds() else {
        return Err(Error::StorageOutOfBounds);
    };
    if max_offset >= storage_len {
        return Err(Error::StorageOutOfBounds);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::BackendDevice;
    use crate::cpu_backend::CpuDevice;

    #[test]
    fn storage_keeps_the_cpu_payload_size() {
        assert_eq!(
            std::mem::size_of::<Storage>(),
            std::mem::size_of::<CpuStorage>(),
            "the storage dispatch boundary must not enlarge CPU allocations",
        );
    }

    #[test]
    fn cpu_storage_metadata_matches_the_logical_device() {
        let backend = CpuDevice;
        let shape = Shape::from(3);
        for dtype in [
            DType::U8,
            DType::U32,
            DType::I16,
            DType::I32,
            DType::I64,
            DType::BF16,
            DType::F16,
            DType::F32,
            DType::F64,
        ] {
            let storage = Storage::Cpu(backend.zeros(&shape, dtype).unwrap());
            assert_eq!(storage.dtype(), dtype);
            assert!(storage.device().same_device(&Device::Cpu));
            assert!(storage.same_device(&storage));
        }
    }
}
