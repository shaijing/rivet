use std::borrow::Cow;

use rivet_core::backend::xla::{pjrt_dtype, tensor_dtype};
use rivet_core::{DType, Device, Tensor, TensorSpec};
use rivet_pjrt::{BufferSpec, PjrtBuffer};

use crate::{Error, Result, Target};

pub(super) fn host_spec(spec: &BufferSpec) -> TensorSpec {
    TensorSpec::new(spec.dims.clone(), tensor_dtype(spec.dtype), Device::Cpu)
}

/// Immutable, reusable PJRT storage.
#[derive(Clone)]
pub struct XlaBuffer {
    pub(super) inner: Option<PjrtBuffer>,
    spec: TensorSpec,
}

impl XlaBuffer {
    pub fn spec(&self) -> &TensorSpec {
        &self.spec
    }
    pub(super) fn buffer(&self) -> Result<&PjrtBuffer> {
        self.inner.as_ref().ok_or(Error::Donated)
    }
    pub fn is_donated(&self) -> bool {
        self.inner.is_none()
    }
    pub fn is_ready(&self) -> Result<bool> {
        Ok(self.buffer()?.is_ready()?)
    }
    pub fn block_until_ready(&self) -> Result<()> {
        Ok(self.buffer()?.block_until_ready()?)
    }

    /// Move this handle, leaving only metadata behind.
    pub fn take(&mut self) -> Result<Self> {
        Ok(Self {
            spec: self.spec.clone(),
            inner: Some(self.inner.take().ok_or(Error::Donated)?),
        })
    }
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        Ok(self.buffer()?.to_bytes()?)
    }
    /// Borrow the same allocation through an ordinary Rivet tensor.
    pub fn to_device_tensor(&self) -> Result<Tensor> {
        Ok(Tensor::from_pjrt_buffer(self.buffer()?.clone())?)
    }
    /// Materialize an independent CPU tensor.
    pub fn to_tensor(&self) -> Result<Tensor> {
        Ok(self.to_device_tensor()?.copy_to(&Device::Cpu)?)
    }

    pub(super) fn matches(&self, target: &Target) -> bool {
        self.inner
            .as_ref()
            .is_some_and(|b| b.belongs_to(&target.client))
    }
}

impl Target {
    /// Borrow complete device inputs until PJRT accepts the launch.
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
        // An explicit host upload creates an independently donatable buffer.
        // Ordinary execution borrows the cached input instead.
        if x.device().is_host_accessible() {
            return Ok(x.copy_to(&self.device)?.to_pjrt_buffer()?.into());
        }
        Ok(self.input(x)?.into_owned().into())
    }

    pub(super) fn put_bytes(&self, data: &[u8], dims: &[usize], dtype: DType) -> Result<XlaBuffer> {
        let spec = BufferSpec {
            dims: dims.to_vec(),
            dtype: pjrt_dtype(dtype),
        };
        Ok(self.client.put_bytes(data, spec)?.into())
    }
}

impl From<PjrtBuffer> for XlaBuffer {
    fn from(inner: PjrtBuffer) -> Self {
        let spec = TensorSpec::new(
            inner.spec().dims.clone(),
            tensor_dtype(inner.spec().dtype),
            inner.device().into(),
        );
        XlaBuffer {
            inner: Some(inner),
            spec,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::XlaClient;
    use crate::buffer::*;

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
