use super::{Result, Target};
use rivet_core::{DType, Device, Tensor, TensorSpec};
use rivet_pjrt::{BufferSpec, PjrtBuffer};

pub(super) fn host_spec(spec: &BufferSpec) -> TensorSpec {
    TensorSpec::new(spec.dims.clone(), spec.dtype.into(), Device::Cpu)
}

/// Immutable, reusable PJRT storage.
#[derive(Clone)]
pub struct XlaBuffer {
    pub(super) inner: PjrtBuffer,
    spec: TensorSpec,
}

impl XlaBuffer {
    pub fn spec(&self) -> &TensorSpec {
        &self.spec
    }
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        Ok(self.inner.to_bytes()?)
    }
    /// Borrow the same allocation through an ordinary Rivet tensor.
    pub fn to_device_tensor(&self) -> Result<Tensor> {
        Ok(Tensor::from_pjrt_buffer(self.inner.clone())?)
    }
    /// Materialize an independent native CPU tensor.
    pub fn to_tensor(&self) -> Result<Tensor> {
        Ok(self.to_device_tensor()?.cpu()?)
    }

    pub(super) fn matches(&self, target: &Target) -> bool {
        self.inner.belongs_to(&target.client)
    }
}

impl Target {
    pub(super) fn put(&self, x: &Tensor) -> Result<XlaBuffer> {
        let tensor = x.to_device(&self.device)?;
        Ok(tensor.to_pjrt_buffer()?.into())
    }

    pub(super) fn put_bytes(&self, data: &[u8], dims: &[usize], dtype: DType) -> Result<XlaBuffer> {
        let spec = BufferSpec {
            dims: dims.to_vec(),
            dtype: dtype.into(),
        };
        Ok(self.client.put_bytes(data, spec)?.into())
    }
}

impl From<PjrtBuffer> for XlaBuffer {
    fn from(inner: PjrtBuffer) -> Self {
        let spec = TensorSpec::new(
            inner.spec().dims.clone(),
            inner.spec().dtype.into(),
            inner.device().into(),
        );
        XlaBuffer { inner, spec }
    }
}
