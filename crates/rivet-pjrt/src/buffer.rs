use crate::{Error, PjrtClient, PjrtDevice, Result};
use ryft_pjrt::{Buffer, BufferType, ExecutionFence, Layout, TiledLayout};
use std::sync::Arc;

macro_rules! types {
    ($($variant:ident: $width:literal),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
        pub enum PjrtDType { $($variant,)+ }

        impl From<rivet_host::DType> for PjrtDType {
            fn from(dtype: rivet_host::DType) -> Self {
                match dtype { $(rivet_host::DType::$variant => Self::$variant,)+ }
            }
        }
        impl From<PjrtDType> for rivet_host::DType {
            fn from(dtype: PjrtDType) -> Self {
                match dtype { $(PjrtDType::$variant => Self::$variant,)+ }
            }
        }

        impl PjrtDType {
            pub fn size_in_bytes(self) -> usize {
                match self { $(Self::$variant => $width,)+ }
            }

            pub(super) fn element(self) -> BufferType {
                match self { $(Self::$variant => BufferType::$variant,)+ }
            }
        }

        pub(super) fn dtype(element: ryft_pjrt::protos::BufferType) -> Result<PjrtDType> {
            match element {
                $(ryft_pjrt::protos::BufferType::$variant => Ok(PjrtDType::$variant),)+
                _ => Err(Error::Signature("unsupported element type or nested tuple")),
            }
        }
    }
}

types! {
    U8: 1, U32: 4, I16: 2, I32: 4, I64: 8,
    F16: 2, BF16: 2, F32: 4, F64: 8,
}

/// Static shape and element type of a dense, row-major host buffer.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BufferSpec {
    pub dims: Vec<usize>,
    pub dtype: PjrtDType,
}

impl BufferSpec {
    pub fn byte_len(&self) -> Result<usize> {
        self.dims
            .iter()
            .try_fold(self.dtype.size_in_bytes(), |size, &dim| {
                if dim > i64::MAX as usize {
                    return Err(Error::Signature("invalid dimension"));
                }
                size.checked_mul(dim)
                    .ok_or(Error::Signature("tensor size overflow"))
            })
    }
    pub(super) fn dimensions(&self) -> Vec<u64> {
        self.dims.iter().map(|&n| n as u64).collect()
    }
}

// Keep static output metadata alive independently of the executable.
// Uploads already own their spec and need no additional allocation.
#[derive(Clone)]
pub(super) enum Metadata {
    Owned(BufferSpec),
    Output(Arc<[BufferSpec]>, usize),
}

impl Metadata {
    fn spec(&self) -> &BufferSpec {
        match self {
            Self::Owned(spec) => spec,
            Self::Output(outputs, i) => &outputs[*i],
        }
    }
}

/// Clones share the same immutable PJRT allocation.
#[derive(Clone)]
pub struct PjrtBuffer {
    inner: Option<Arc<Buffer<'static>>>,
    pub(super) recyclable: bool,
    fence: ExecutionFence,
    target: PjrtClient,
    metadata: Metadata,
}

impl Drop for PjrtBuffer {
    fn drop(&mut self) {
        if self.recyclable
            && let Some(buffer) = self.inner.take().and_then(Arc::into_inner)
            && matches!(self.is_ready(), Ok(true))
        {
            crate::pool::recycle(self.spec(), buffer);
        }
    }
}

impl PjrtBuffer {
    pub(super) fn inner(&self) -> &Arc<Buffer<'static>> {
        self.inner.as_ref().expect("live PJRT handle")
    }
    pub(super) fn into_inner(mut self) -> Arc<Buffer<'static>> {
        self.inner.take().expect("live PJRT handle")
    }

    pub fn spec(&self) -> &BufferSpec {
        self.metadata.spec()
    }
    pub fn device(&self) -> PjrtDevice {
        self.target.device()
    }
    pub fn is_unique(&self) -> bool {
        Arc::strong_count(self.inner()) == 1
    }
    pub fn same_allocation(&self, other: &Self) -> bool {
        Arc::ptr_eq(self.inner(), other.inner())
    }
    pub fn belongs_to(&self, target: &PjrtClient) -> bool {
        std::ptr::eq(self.target.client, target.client) && self.target.id == target.id
    }

    pub fn is_ready(&self) -> Result<bool> {
        Ok(self.fence.is_ready()?)
    }

    pub fn block_until_ready(&self) -> Result<()> {
        Ok(self.fence.block_until_ready()?)
    }

    /// Download dense row-major bytes in native byte order.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.block_until_ready()?;
        let order = (0..self.spec().dims.len() as u64).rev().collect();
        let layout = Layout::Tiled(TiledLayout::new(order, vec![]));
        let bytes = self.inner().copy_to_host(Some(layout))?.r#await()?;
        if bytes.len() != self.spec().byte_len()? {
            return Err(Error::Output("wrong host payload size"));
        }
        Ok(bytes)
    }
}

impl PjrtClient {
    /// Upload native-endian row-major data. The source can be dropped on return.
    pub fn put_bytes(&self, data: &[u8], spec: BufferSpec) -> Result<PjrtBuffer> {
        let expected = spec.byte_len()?;
        if expected != data.len() {
            return Err(Error::ByteLength {
                expected,
                actual: data.len(),
            });
        }
        let device = self.client.lookup_device(self.id)?;
        let buffer = self.client.buffer(
            data,
            spec.dtype.element(),
            spec.dimensions(),
            None,
            device,
            None,
        )?;
        let fence = ExecutionFence::new(vec![buffer.ready()?]);
        self.device().track(&fence);
        self.wrap(buffer, Metadata::Owned(spec), fence)
    }

    pub(super) fn wrap(
        &self,
        buffer: Buffer<'static>,
        metadata: Metadata,
        fence: ExecutionFence,
    ) -> Result<PjrtBuffer> {
        if buffer.device()?.id()? != self.id {
            return Err(Error::Output("wrong device"));
        }
        let spec = metadata.spec();
        if buffer.element_type()? != spec.dtype.element()
            || !buffer
                .dimensions()?
                .iter()
                .copied()
                .eq(spec.dims.iter().map(|&d| d as u64))
        {
            return Err(Error::Output("shape or dtype mismatch"));
        }
        Ok(PjrtBuffer {
            inner: Some(Arc::new(buffer)),
            recyclable: false,
            fence,
            target: self.clone(),
            metadata,
        })
    }
}
