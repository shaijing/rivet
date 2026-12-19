//! Rivet strides address logical row-major values. Direct CPU reads require
//! a checked dense physical layout. Accelerator memory stays opaque.

use std::{borrow::Cow, sync::LazyLock};

use once_cell::sync::OnceCell;

use rivet_pjrt::{BufferSpec, PjrtBuffer, PjrtClient, PjrtDType, PjrtDevice, PjrtView};

use crate::{DType, Device, Error, LayoutRef, Result, Tensor};

mod buffer;
mod view;
pub(crate) use crate::backend::xla::view::PjrtViewExt;
pub mod cache;
#[cfg(feature = "cuda-13")]
mod cuda;
mod diagnostic;
pub(crate) mod vendor_ffi;
pub use crate::backend::xla::vendor_ffi::VendorFfiRegistration;
mod lapack;

mod preflight;
mod primitive;

pub(crate) use crate::backend::xla::primitive::{CompileRule, compiles, supported_dtypes};
pub use crate::backend::xla::primitive::{clear_primitive_cache, primitive_cache_info};
macro_rules! dtype_mapping {
    ($($variant:ident),+) => {
        pub fn pjrt_dtype(dtype: DType) -> PjrtDType {
            match dtype { $(DType::$variant => PjrtDType::$variant,)+ }
        }
        pub fn tensor_dtype(dtype: PjrtDType) -> DType {
            match dtype { $(PjrtDType::$variant => DType::$variant,)+ }
        }
    };
}
dtype_mapping!(U8, U32, I16, I32, I64, F16, BF16, F32, F64);

/// CUDA registrations belong to the plugin shared across device ordinals.
pub fn cuda_client(index: usize) -> rivet_pjrt::Result<PjrtClient> {
    let client = PjrtClient::cuda(index)?;
    #[cfg(feature = "cuda-13")]
    {
        static REGISTERED: OnceCell<()> = OnceCell::new();
        REGISTERED.get_or_try_init(|| cuda::register(&client))?;
    }
    Ok(client)
}

/// Shared CPU runtime for both JIT and eager primitives, including standalone
/// modules exported with the CPU lowering target.
pub fn cpu_client() -> rivet_pjrt::Result<PjrtClient> {
    static CLIENT: OnceCell<PjrtClient> = OnceCell::new();
    CLIENT
        .get_or_try_init(|| -> rivet_pjrt::Result<_> {
            let client = PjrtClient::cpu()?;
            vendor_ffi::register(&client)?;
            Ok(client)
        })
        .cloned()
}

// A full-span view cannot slide. For smaller views even offset zero must
// use the dynamic ABI so the first and subsequent windows share one program.
pub(crate) fn needs_offset(layout: LayoutRef<'_>, len: usize) -> bool {
    layout
        .storage_bounds()
        .is_some_and(|(lo, hi)| hi - lo + 1 < len)
}

fn view_inputs(
    layout: LayoutRef<'_>,
    len: usize,
    device: Device,
) -> Result<(crate::Layout, Option<PjrtBuffer>)> {
    // Validate before removing the offset. DynamicSlice clamps bad starts.
    layout.validate_for_storage(len)?;
    let normalized = crate::Layout::new(layout.shape().clone(), layout.stride().to_vec(), 0)?;
    let offset = if needs_offset(layout, len) {
        let start = i64::try_from(layout.start_offset()).map_err(|_| Error::StorageOutOfBounds)?;
        Some(
            client(device)?
                .put_bytes(
                    &start.to_ne_bytes(),
                    BufferSpec {
                        dims: vec![],
                        dtype: pjrt_dtype(DType::I64),
                    },
                )
                .map_err(Error::Pjrt)?,
        )
    } else {
        None
    };
    Ok((normalized, offset))
}

/// Physical input layouts for one generated CPU executable. Never cache
/// tensor handles or data pointers with the compiled program.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct InputViews(pub(crate) Vec<(usize, Vec<usize>, crate::Layout)>);

impl InputViews {
    /// Borrow physical inputs only when the program needs a view prologue.
    pub fn collect<'a>(
        inputs: impl Iterator<Item = &'a Tensor> + Clone,
    ) -> Result<Option<(Self, Vec<Cow<'a, PjrtBuffer>>)>> {
        if !inputs.clone().any(|x| x.pjrt_buffer().is_err()) {
            return Ok(None);
        }
        let mut views = Vec::new();
        let mut offsets = Vec::new();
        let mut buffers = inputs
            .enumerate()
            .map(|(i, x)| {
                let storage = x.storage()?;
                let layout = x.layout()?;
                let buffer = storage.buffer();
                if !storage.matches(layout) {
                    if layout.checked_elem_count()?
                        > (isize::MAX as usize) / x.dtype().size_in_bytes()
                    {
                        return Err(Error::StorageOutOfBounds);
                    }
                    if let Some(window) = storage.borrow_cpu_window(layout)? {
                        return Ok(Cow::Owned(window));
                    }
                    let (base, offset) =
                        view_inputs(layout, storage.len(), buffer.device().into())?;
                    views.push((i, buffer.spec().dims.clone(), base));
                    offsets.extend(offset.map(Cow::Owned));
                }
                Ok(Cow::Borrowed(buffer))
            })
            .collect::<Result<Vec<_>>>()?;
        // Append scalars in view order, after the logical argument list.
        buffers.extend(offsets);
        Ok(Some((Self(views), buffers)))
    }
}

// Cache programs only. Aliases, inputs and execution results stay out of the cache.
#[derive(Clone, PartialEq, Eq)]
struct ViewKey {
    device: PjrtDevice,
    source: BufferSpec,
    layout: crate::Layout,
    dtype: DType,
}

static VIEWS: LazyLock<cache::Cache<ViewKey, rivet_pjrt::PjrtExecutable>> =
    LazyLock::new(cache::Cache::new);

impl From<PjrtDevice> for Device {
    fn from(device: PjrtDevice) -> Self {
        match device {
            PjrtDevice::Cpu => Self::Cpu,
            PjrtDevice::Cuda(i) => Self::Cuda(i),
        }
    }
}

pub(crate) fn synchronize(location: Device) -> Result<()> {
    client(location)?
        .device()
        .synchronize()
        .map_err(Error::Pjrt)
}

pub(crate) fn client(location: Device) -> Result<PjrtClient> {
    Ok(match location {
        Device::Cpu => cpu_client().map_err(Error::Pjrt)?,
        Device::Cuda(index) => cuda_client(index).map_err(Error::Pjrt)?,
    })
}

impl Tensor {
    /// Query just the producer of this XLA tensor, including through views.
    pub fn is_ready(&self) -> Result<bool> {
        self.storage()?.buffer().is_ready().map_err(Error::Pjrt)
    }

    pub fn block_until_ready(&self) -> Result<()> {
        self.storage()?
            .buffer()
            .block_until_ready()
            .map_err(Error::Pjrt)
    }

    /// Wait for the supplied producers without a PJRT device barrier.
    /// Visit the newest output first to avoid waking on each link of a chain.
    /// Finish all waits and report the first error in input order.
    pub fn block_until_ready_many(outputs: &[Tensor]) -> Result<()> {
        let mut result = Ok(());
        for output in outputs.iter().rev() {
            result = output.block_until_ready().and(result);
        }
        result
    }

    /// Share a PJRT allocation without downloading it.
    pub fn from_pjrt_buffer(buffer: PjrtBuffer) -> Result<Self> {
        let shape = buffer.spec().dims.clone().into();
        Self::from_exact_owned_storage(PjrtView::from_device_buffer(buffer)?, shape)
    }

    /// Borrow a PJRT handle only if it exactly represents the logical tensor.
    pub fn pjrt_buffer(&self) -> Result<&PjrtBuffer> {
        self.require_concrete()?;
        let x = self.storage()?;
        let buffer = x.buffer();
        if !x.matches(self.layout()?) {
            return Err(Error::UnsupportedBackendOperation {
                op: "borrow PJRT view (use to_pjrt_buffer)",
            });
        }
        Ok(buffer)
    }

    /// Share a complete buffer or materialize the logical view on its device.
    pub fn to_pjrt_buffer(&self) -> Result<PjrtBuffer> {
        Ok(self.pjrt_input()?.into_owned())
    }

    // Keep packed views alive through submission. Exact inputs need no
    // additional buffer handle, shape allocation or completion fence.
    fn pjrt_input(&self) -> Result<Cow<'_, PjrtBuffer>> {
        self.require_concrete()?;
        self.storage()?.dense_buffer(self.layout()?)
    }
}

#[cfg(test)]
mod tests {
    use crate::backend::xla::*;

    #[test]
    fn eager_inputs_borrow_exact_storage_and_pack_views() -> Result<()> {
        let x = Tensor::from_slice(&[1f32, 2., 3., 4.], (2, 2), &Device::Cpu)?;
        let Cow::Borrowed(exact) = x.pjrt_input()? else {
            panic!("unexpected copy of an exact input")
        };
        assert!(std::ptr::eq(exact, x.pjrt_buffer()?));
        let view = x.t()?;
        let Cow::Owned(packed) = view.pjrt_input()? else {
            panic!("a transpose needs its own packed buffer")
        };
        assert!(!packed.same_allocation(exact));
        let result = x.add(&view)?;
        drop((packed, view, x));
        assert_eq!(result.cpu()?.to_vec::<f32>()?, [2., 5., 5., 8.]);
        Ok(())
    }
}
