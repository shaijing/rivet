use crate::Storage;
use crate::tensor::Tensor;
use crate::tensor::ops::Eager;
use crate::{DType, Device, Result};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Convert;
    25: Copy => Tensor::copy, Transfer, Fixed(1) -> Tensor [] => preserve jvp(Linear) batch(Elementwise) ir(Plain "rivet.copy") lowering(StableHlo);
    26: Cast => Tensor::to_dtype as "cast" aliases ["to_dtype", "astype"], Transfer, Fixed(1) -> Tensor [dtype] => special jvp(Linear) batch(Elementwise, DType) ir(Cast "rivet.cast") lowering(Decomposition);
    184: CopyManyTo => Tensor::copy_many_to, Transfer, Variadic(0) -> List [device] => join jvp(Custom) jet(Linear) ir(Placement "rivet.copy_many_to") lowering(StableHlo, cpu_all => meshgrid);
    305: Contiguous => Tensor::contiguous, Transfer, Fixed(1) -> Tensor [] => preserve jvp(Linear) batch(Elementwise) ir(Plain "rivet.contiguous") lowering(StableHlo);
    306: ForceContiguous => Tensor::force_contiguous, Transfer, Fixed(1) -> Tensor [] => preserve jvp(Linear) batch(Elementwise) ir(Plain "rivet.force_contiguous") lowering(StableHlo);
    312: ToDevice => Tensor::to_device, Transfer, Fixed(1) -> Tensor [device] => preserve jvp(Linear) ir(Placement "rivet.to_device") lowering(StableHlo, cpu_all);
    313: CopyTo => Tensor::copy_to, Transfer, Fixed(1) -> Tensor [device] => preserve jvp(Linear) ir(Placement "rivet.copy_to") lowering(StableHlo, cpu_all);
}

impl Tensor {
    /// Materialize logical values in independent host memory.
    pub fn host(&self) -> Result<Self> {
        self.to_device(&Device::Host)
    }

    /// Transfer to the selected GPU, preserving same-device views.
    pub fn cuda(&self, index: usize) -> Result<Self> {
        self.to_device(&Device::Cuda(index))
    }

    /// Transfer logical values to CPU storage, synchronizing as needed.
    pub fn cpu(&self) -> Result<Self> {
        self.to_device(&Device::Cpu)
    }

    /// Waits for all asynchronous work associated with this tensor's device.
    pub fn synchronize(&self) -> Result<()> {
        self.device().synchronize()
    }

    /// Same-device and Host-to-CPU transfers share storage and preserve
    /// strides and offset. Use copy_to for an independent contiguous result.
    pub fn to_device(&self, device: &Device) -> Result<Self> {
        bind(primitives::ToDevice, [self], device)
    }

    /// Copy the logical elements to independent contiguous storage, including
    /// when the target is the current device.
    pub fn copy_to(&self, device: &Device) -> Result<Self> {
        bind(primitives::CopyTo, [self], device)
    }

    /// Copy a batch synchronously in input order. Each output owns its storage.
    pub fn copy_many_to(tensors: &[Self], device: &Device) -> Result<Vec<Self>> {
        bind(primitives::CopyManyTo, tensors, device)
    }

    /// Copies the complete backing allocation and preserves this view's layout.
    pub fn copy(&self) -> Result<Self> {
        bind(primitives::Copy, [self], ())
    }

    /// Returns this handle for contiguous tensors, otherwise materializes the
    /// logical row-major order into exactly-sized storage.
    pub fn contiguous(&self) -> Result<Self> {
        bind(primitives::Contiguous, [self], ())
    }

    /// Materializes the logical tensor into a new contiguous allocation even
    /// when the input is already contiguous.
    pub fn force_contiguous(&self) -> Result<Self> {
        bind(primitives::ForceContiguous, [self], ())
    }

    pub fn to_dtype(&self, dtype: DType) -> Result<Self> {
        bind(primitives::Cast, [self], dtype)
    }
}

impl Eager<[&Tensor; 1], &Device> for primitives::ToDevice {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], device: &Device) -> Result<Self::Output> {
        if this.device().same_device(device) {
            return Ok(this.clone());
        }

        let layout = this.layout()?;
        let storage = this.storage()?.to_device(layout, device)?;
        if this.device().is_host() && device.is_cpu() {
            return Tensor::from_parts_checked(
                storage,
                layout.to_owned(),
                this.dtype(),
                Device::Cpu,
            );
        }
        Tensor::from_exact_owned_storage(storage, this.shape().clone())
    }
}

impl Eager<[&Tensor; 1], &Device> for primitives::CopyTo {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], device: &Device) -> Result<Self::Output> {
        let storage = match (this.storage()?, device) {
            (Storage::Host(host), Device::Cpu) => {
                Storage::upload(Device::Cpu, host, this.layout()?)?
            }
            _ => this.storage()?.to_device(this.layout()?, device)?,
        };
        Tensor::from_exact_owned_storage(storage, this.shape().clone())
    }
}

impl<T: std::borrow::Borrow<Tensor>> Eager<&[T], &Device> for primitives::CopyManyTo {
    type Output = Vec<Tensor>;

    fn eager(self, tensors: &[T], device: &Device) -> Result<Self::Output> {
        tensors
            .iter()
            .map(|tensor| tensor.borrow().copy_to(device))
            .collect()
    }
}

impl Eager<[&Tensor; 1], ()> for primitives::Copy {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (): ()) -> Result<Self::Output> {
        let storage = this.storage()?.copy(this.layout()?)?;
        Tensor::from_parts_checked(
            storage,
            this.layout()?.to_owned(),
            this.dtype(),
            this.device().clone(),
        )
    }
}

impl Eager<[&Tensor; 1], ()> for primitives::Contiguous {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (): ()) -> Result<Self::Output> {
        if this.is_contiguous() {
            return Ok(this.clone());
        }
        this.copy_to(this.device())
    }
}

impl Eager<[&Tensor; 1], ()> for primitives::ForceContiguous {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (): ()) -> Result<Self::Output> {
        this.copy_to(this.device())
    }
}

impl Eager<[&Tensor; 1], DType> for primitives::Cast {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], dtype: DType) -> Result<Self::Output> {
        if dtype == this.dtype() {
            return Ok(this.clone());
        }
        let storage = this.storage()?.to_dtype(this.layout()?, dtype)?;
        Tensor::from_exact_owned_storage(storage, this.shape().clone())
    }
}
