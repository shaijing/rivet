//! Typed storage and device transfers for the CubeCL CUDA runtime.
use half::{bf16, f16};

// Resolve storage element types once per transfer or kernel launch.
macro_rules! storage_types {
    ($($ty:ident: $variant:ident),+ $(,)?) => {
        pub(crate) const ALL: &[DType] = &[$(DType::$variant),+];

        macro_rules! with_dtype {
            ($dtype:expr, |$elem:ident| $body:expr) => {{
                match $dtype {
                    $(DType::$variant => {
                        type $elem = $ty;
                        $body
                    }),+
                }
            }};
        }
    };
}
crate::tensor::for_each_dtype!(@list storage_types);

// Signed arithmetic wraps in the corresponding unsigned type. Half inputs
// accumulate in f32 for scans and reductions.
macro_rules! accumulate {
    ($dtype:expr, $launch:ident) => {
        match $dtype {
            DType::U8 => $launch!(u8, u8),
            DType::I16 => $launch!(i16, u16),
            DType::U32 => $launch!(u32, u32),
            DType::I32 => $launch!(i32, u32),
            DType::I64 => $launch!(i64, u64),
            DType::F16 => $launch!(f16, f32),
            DType::BF16 => $launch!(bf16, f32),
            DType::F32 => $launch!(f32, f32),
            DType::F64 => $launch!(f64, f64),
        }
    };
}

mod axis;
mod join;
mod kernels;
mod masks;
mod matrix;
mod point;
mod reduction;
mod registry;
mod sampling;

use crate::backend::{BackendDevice, BackendStorage};
use crate::{
    CpuStorage, DType, Device, Error, KernelDef, Layout, LayoutRef, OpId, Result, Shape, Storage,
    Tensor, TensorElement,
};
pub use cubecl::cuda::CudaDevice;
use cubecl::{cuda::CudaRuntime, prelude::*, server::Handle};
pub(crate) use registry::{FLOAT, INT, MASK, bind, dtypes, unsupported};
use registry::{kernel, supported_dtypes};

/// Number of CUDA devices visible to CubeCL.
pub fn cuda_device_count() -> usize {
    CudaRuntime::enumerate_devices(0, &Default::default()).len()
}

fn device(index: usize) -> Result<CudaDevice> {
    if index >= cuda_device_count() {
        return Err(Error::Cuda(format!("device {index} unavailable")));
    }
    Ok(CudaDevice::new(index))
}

impl BackendDevice for CudaDevice {
    type Storage = CudaStorage;

    fn kernel(&self, op: OpId) -> Option<&'static KernelDef> {
        kernel(op)
    }
    fn supported_dtypes(&self, op: OpId) -> &'static [DType] {
        supported_dtypes(op)
    }

    fn synchronize(&self) -> Result<()> {
        let client = CudaRuntime::client(&device(self.index)?);
        cubecl::future::block_on(client.sync()).map_err(|e| Error::Cuda(e.to_string()))
    }

    fn zeros(&self, shape: &Shape, dtype: DType) -> Result<CudaStorage> {
        fill(self.index, shape, dtype, false)
    }
    fn ones(&self, shape: &Shape, dtype: DType) -> Result<CudaStorage> {
        fill(self.index, shape, dtype, true)
    }

    fn storage_from_vec<T: TensorElement>(&self, data: Vec<T>) -> Result<CudaStorage> {
        self.storage_from_slice(&data)
    }
    fn storage_from_slice<T: TensorElement>(&self, data: &[T]) -> Result<CudaStorage> {
        let device = device(self.index)?;
        with_dtype!(T::DTYPE, |Elem| {
            if std::any::TypeId::of::<T>() != std::any::TypeId::of::<Elem>() {
                return Err(Error::UnsupportedDTypeForOp {
                    op: "cuda",
                    dtype: T::DTYPE,
                });
            }
            // SAFETY: the TypeId check proves element type, size and alignment agree.
            let values =
                unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<Elem>(), data.len()) };
            CudaStorage::upload(device, values)
        })
    }
}

/// Dense typed allocation. Logical shapes, offsets and strides live on Tensor.
#[derive(Debug)]
pub struct CudaStorage {
    device: CudaDevice,
    handle: Handle,
    dtype: DType,
    pub(crate) len: usize,
}

fn bytes(len: usize, dtype: DType) -> Result<usize> {
    len.checked_mul(dtype.size_in_bytes())
        .filter(|&b| b <= u32::MAX as usize)
        .ok_or(Error::ShapeElementCountOverflow)
}

pub(crate) fn from_host(index: usize, storage: CpuStorage) -> Result<Storage> {
    let len = storage.len();
    upload(
        index,
        &Storage::Cpu(storage),
        Layout::contiguous(len).as_ref(),
    )
}

pub(crate) fn upload(index: usize, storage: &Storage, layout: LayoutRef<'_>) -> Result<Storage> {
    let device = device(index)?;
    bytes(layout.checked_elem_count()?, storage.dtype())?;
    let packed;
    let (src, start, end) = if let Some((start, end)) = layout.contiguous_offsets() {
        (storage, start, end)
    } else {
        let Storage::Cpu(cpu) = storage else {
            return Err(Error::DeviceMismatch);
        };
        packed = Storage::Cpu(cpu.copy_logical(layout)?);
        (&packed, 0, packed.len())
    };
    with_dtype!(storage.dtype(), |Elem| {
        let values = src
            .as_slice::<Elem>()?
            .get(start..end)
            .ok_or(Error::StorageOutOfBounds)?;
        Ok(CudaStorage::upload(device, values)?.storage())
    })
}

#[cube(launch)]
fn gather<T: Numeric>(src: &Array<T>, meta: &Array<u32>, out: &mut Array<T>) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        let mut linear = i;
        let mut offset = usize::cast_from(meta[0]);
        let mut j = 1usize;
        while j < meta.len() {
            let dim = usize::cast_from(meta[j]);
            offset += linear % dim * usize::cast_from(meta[j + 1]);
            linear /= dim;
            j += 2;
        }
        out[i] = src[offset];
    }
}

#[cube(launch)]
fn constant<T: Numeric>(out: &mut Array<T>, #[comptime] one: bool) {
    if ABSOLUTE_POS < out.len() {
        if one {
            out[ABSOLUTE_POS] = T::from_int(1);
        } else {
            out[ABSOLUTE_POS] = T::from_int(0);
        }
    }
}

fn fill(index: usize, shape: &Shape, dtype: DType, one: bool) -> Result<CudaStorage> {
    let out = CudaStorage::empty(device(index)?, shape.checked_elem_count()?, dtype)?;
    if out.len > 0 {
        with_dtype!(dtype, |Elem| constant::launch::<Elem, CudaRuntime>(
            &out.client(),
            out.grid(),
            CubeDim::new_1d(256),
            out.arg(),
            one
        ));
    }
    Ok(out)
}

// The CPU conversion contract uses an f64 intermediate and saturating Rust
// integer casts. CUDA float-to-integer casts alone do not guarantee this.
#[cube(launch)]
fn convert<I: Numeric, O: Numeric, F: Float<WithScalar<bool> = bool>>(
    src: &Array<I>,
    out: &mut Array<O>,
    #[comptime] integer: bool,
) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        let value = F::cast_from(src[i]);
        if integer {
            if value.is_nan() {
                out[i] = O::from_int(0);
            } else if value >= F::cast_from(O::max_value()) {
                out[i] = O::max_value();
            } else if value <= F::cast_from(O::min_value()) {
                out[i] = O::min_value();
            } else {
                out[i] = O::cast_from(value);
            }
        } else {
            out[i] = O::cast_from(value);
        }
    }
}

impl CudaStorage {
    fn upload<T: TensorElement + CubeElement>(device: CudaDevice, data: &[T]) -> Result<Self> {
        let len = data.len();
        let dtype = T::DTYPE;
        bytes(len, dtype)?;
        let client = CudaRuntime::client(&device);
        let handle = if len == 0 {
            client.empty(dtype.size_in_bytes())
        } else {
            client.create_from_slice(T::as_bytes(data))
        };
        Ok(Self {
            device,
            handle,
            dtype,
            len,
        })
    }
    pub(crate) fn storage(self) -> Storage {
        Storage::Cuda(Box::new(self))
    }
    fn tensor(self, shape: Shape) -> Result<Tensor> {
        Tensor::from_exact_owned_storage(self.storage(), shape)
    }
    fn client(&self) -> ComputeClient<CudaRuntime> {
        CudaRuntime::client(&self.device)
    }
    fn empty(device: CudaDevice, len: usize, dtype: DType) -> Result<Self> {
        let handle =
            CudaRuntime::client(&device).empty(bytes(len, dtype)?.max(dtype.size_in_bytes()));
        Ok(Self {
            device,
            handle,
            dtype,
            len,
        })
    }
    fn arg(&self) -> ArrayArg<CudaRuntime> {
        // SAFETY: allocations are private and sized for len values of self.dtype.
        unsafe { ArrayArg::from_raw_parts(self.handle.clone(), self.len) }
    }
    fn grid(&self) -> CubeCount {
        CubeCount::Static(self.len.div_ceil(256) as u32, 1, 1)
    }
    fn matrix(&self, m: usize, n: usize) -> TensorBinding<CudaRuntime> {
        // SAFETY: both operands and output are packed batches with a nonempty matrix shape.
        let batch = self.len / (m * n);
        assert_eq!(self.len, batch * m * n);
        unsafe {
            TensorBinding::from_raw_parts(
                self.handle.clone(),
                cubecl::zspace::Strides::new(&[m * n, n, 1]),
                cubecl::zspace::Shape::new([batch, m, n]),
            )
        }
    }
    fn pack(&self, layout: LayoutRef<'_>) -> Result<Self> {
        layout.validate_for_storage(self.len)?;
        let out = Self::empty(
            self.device.clone(),
            layout.checked_elem_count()?,
            self.dtype,
        )?;
        if out.len == 0 {
            return Ok(out);
        }
        // Reverse axes so a row-major index can be decomposed least significant first.
        let mut meta = vec![layout.start_offset() as u32];
        for (&d, &s) in layout.dims().iter().zip(layout.stride()).rev() {
            if d > 1 {
                meta.extend([d as u32, s as u32]);
            }
        }
        let c = self.client();
        let h = c.create_from_slice(u32::as_bytes(&meta));
        // SAFETY: h holds exactly meta.len() u32 elements.
        let arg = unsafe { ArrayArg::from_raw_parts(h, meta.len()) };
        // Gather as raw words to preserve bit patterns, including NaN payloads.
        macro_rules! copy_words {
            ($word:ty) => {
                gather::launch::<$word, CudaRuntime>(
                    &c,
                    out.grid(),
                    CubeDim::new_1d(256),
                    self.arg(),
                    arg,
                    out.arg(),
                )
            };
        }
        match self.dtype.size_in_bytes() {
            1 => copy_words!(u8),
            2 => copy_words!(u16),
            4 => copy_words!(u32),
            8 => copy_words!(u64),
            _ => unreachable!(),
        }
        Ok(out)
    }
    fn dense(x: &Tensor) -> Result<Self> {
        let Storage::Cuda(gpu) = x.storage()? else {
            return Err(Error::DeviceMismatch);
        };
        gpu.logical(x.layout()?)
    }
    fn logical(&self, layout: LayoutRef<'_>) -> Result<Self> {
        if layout.contiguous_offsets() == Some((0, self.len)) {
            Ok(Self {
                device: self.device.clone(),
                handle: self.handle.clone(),
                len: self.len,
                dtype: self.dtype,
            })
        } else {
            self.pack(layout)
        }
    }
    pub(crate) fn download(&self, layout: LayoutRef<'_>) -> Result<Storage> {
        let src = self.logical(layout)?;
        if src.len == 0 {
            return Device::Cpu.zeros(&Shape::from(0), src.dtype);
        }
        let data = src
            .client()
            .read_one(src.handle)
            .map_err(|e| Error::Cuda(e.to_string()))?;
        with_dtype!(src.dtype, |Elem| Device::Cpu
            .storage_from_slice(Elem::from_bytes(&data)))
    }
}

impl BackendStorage for CudaStorage {
    type Device = CudaDevice;
    fn dtype(&self) -> DType {
        self.dtype
    }
    fn device(&self) -> &CudaDevice {
        &self.device
    }

    fn try_clone(&self, layout: LayoutRef<'_>) -> Result<Self> {
        layout.validate_for_storage(self.len)?;
        self.pack(Layout::contiguous(self.len).as_ref())
    }
    fn to_dtype(&self, layout: LayoutRef<'_>, dtype: DType) -> Result<Self> {
        if dtype == self.dtype {
            return self.pack(layout);
        }
        layout.validate_for_storage(self.len)?;
        let out = Self::empty(self.device.clone(), layout.checked_elem_count()?, dtype)?;
        if out.len > 0 {
            let src = self.logical(layout)?;
            with_dtype!(src.dtype, |Input| with_dtype!(dtype, |Output| {
                convert::launch::<Input, Output, f64, CudaRuntime>(
                    &src.client(),
                    out.grid(),
                    CubeDim::new_1d(256),
                    src.arg(),
                    out.arg(),
                    dtype.is_int(),
                )
            }));
        }
        Ok(out)
    }
    fn copy_to(&self, layout: LayoutRef<'_>, target: &CudaDevice) -> Result<Self> {
        if target != &self.device {
            return Err(Error::UnsupportedBackendOperation {
                op: "CUDA peer copy",
            });
        }
        self.pack(layout)
    }
}
