use super::{Error, Result};
use half::{bf16, f16};
use rivet_core::{CpuStorageRef, DType, Tensor, TensorSpec};
use ryft_pjrt::{Buffer, BufferType, Client, Device as PjrtDevice, Layout, TiledLayout};

fn dimensions(spec: &TensorSpec) -> Vec<u64> {
    spec.dims().iter().map(|&n| n as u64).collect()
}

// Keep PJRT element tags, storage variants and native word widths in sync.
macro_rules! buffer_types {
    ($($variant:ident: $ty:ty),+ $(,)?) => {
        fn element(dtype: DType) -> BufferType {
            match dtype {
                $(DType::$variant => BufferType::$variant,)+
            }
        }

        pub(super) fn dtype(element: ryft_pjrt::protos::BufferType) -> Result<DType> {
            match element {
                $(ryft_pjrt::protos::BufferType::$variant => Ok(DType::$variant),)+
                _ => Err(Error::Signature("unsupported element type or nested tuple")),
            }
        }

        fn bytes(storage: CpuStorageRef<'_>) -> &[u8] {
            match storage {
                $(CpuStorageRef::$variant(v) => bytemuck::cast_slice(v),)+
            }
        }

        fn decode(data: &[u8], spec: &TensorSpec) -> Result<Tensor> {
            let width = spec.dtype.size_in_bytes();
            if spec.shape.checked_elem_count()?.checked_mul(width) != Some(data.len()) {
                return Err(Error::Output("wrong host payload size"));
            }
            // PJRT returns byte-aligned storage. Decode into Rivet's aligned allocation.
            Ok(match spec.dtype {
                $(DType::$variant => Tensor::from_exact_iter(
                    data.chunks_exact(width).map(|v| {
                        <$ty>::from_ne_bytes(v.try_into().expect("dtype width"))
                    }),
                    spec.dims(),
                    &spec.device,
                )?,)+
            })
        }
    }
}

buffer_types! {
    U8: u8, U32: u32, I16: i16, I32: i32, I64: i64,
    F16: f16, BF16: bf16, F32: f32, F64: f64,
}

pub(super) fn upload<'a>(
    client: &'a Client<'static>,
    device: PjrtDevice<'a>,
    x: &Tensor,
) -> Result<Buffer<'a>> {
    let x = x.cpu()?.contiguous()?;
    // Borrowed PJRT host buffers only have to live through the upload call.
    Ok(x.with_cpu_storage(|storage, layout| {
        let (start, end) = layout
            .contiguous_offsets()
            .ok_or(rivet_core::Error::StorageOutOfBounds)?;
        let width = x.dtype().size_in_bytes();
        let data = bytes(storage)
            .get(start * width..end * width)
            .ok_or(rivet_core::Error::StorageOutOfBounds)?;
        Ok(client.buffer(
            data,
            element(x.dtype()),
            dimensions(x.spec()),
            None,
            device,
            None,
        ))
    })??)
}

pub(super) fn download(buffer: &Buffer<'_>, spec: &TensorSpec) -> Result<Tensor> {
    if buffer.element_type()? != element(spec.dtype) || buffer.dimensions()? != dimensions(spec) {
        return Err(Error::Output("shape or dtype mismatch"));
    }
    let order = (0..spec.dims().len() as u64).rev().collect();
    let layout = Layout::Tiled(TiledLayout::new(order, vec![]));
    let data = buffer.copy_to_host(Some(layout))?.r#await()?;
    decode(&data, spec)
}
