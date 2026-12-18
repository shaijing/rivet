use super::{Result, Target};
use rivet_core::{DType, Device, Tensor, TensorSpec};
use rivet_pjrt::{BufferSpec, PjrtBuffer};
use std::borrow::Cow;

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
    /// Borrow complete device inputs for the duration of a synchronous call.
    /// Only uploads and packed views need an owned temporary buffer.
    pub(super) fn input<'a>(&self, x: &'a Tensor) -> Result<Cow<'a, PjrtBuffer>> {
        if x.device() == &self.device {
            if let Ok(buffer) = x.pjrt_buffer() {
                return Ok(Cow::Borrowed(buffer));
            }
            return Ok(Cow::Owned(x.to_pjrt_buffer()?));
        }
        Ok(Cow::Owned(x.to_device(&self.device)?.to_pjrt_buffer()?))
    }

    pub(super) fn put(&self, x: &Tensor) -> Result<XlaBuffer> {
        Ok(self.input(x)?.into_owned().into())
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::XlaClient;

    #[test]
    fn execution_borrows_exact_buffers_and_packs_views() -> Result<()> {
        let client = XlaClient::cpu()?;
        let x = Tensor::from_slice(&[1f32, 2., 3., 4.], (2, 2), client.device())?;
        let Cow::Borrowed(buffer) = client.target.input(&x)? else {
            panic!("complete PJRT inputs should be borrowed")
        };
        assert!(std::ptr::eq(buffer, x.pjrt_buffer()?));
        let view = x.t()?;
        let Cow::Owned(packed) = client.target.input(&view)? else {
            panic!("a transpose requires a packed buffer")
        };
        assert_eq!(packed.device(), buffer.device());
        assert!(!packed.same_allocation(buffer));
        Ok(())
    }
}
