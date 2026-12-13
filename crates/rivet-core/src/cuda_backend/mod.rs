//! CUDA storage, ordering, explicit transfers and interleaved complex FFTs.
//! The driver and math libraries are loaded only by actual CUDA operations.
// One list binds Rust element types to their device allocations. Keep the
// matches exhaustive so adding a DType requires a storage implementation.
macro_rules! cuda_types {
    ($define:ident) => {
        $define! {
            U8: u8, U32: u32, I16: i16, I32: i32, I64: i64,
            BF16: half::bf16, F16: half::f16, F32: f32, F64: f64
        }
    };
}

macro_rules! define_buffers {
    ($($kind:ident: $ty:ty),+) => {
        pub(crate) enum Buffer {
            $($kind(DeviceBuffer<$ty>)),+
        }

        impl Buffer {
            fn dtype(&self) -> DType {
                match self { $(Self::$kind(_) => DType::$kind),+ }
            }

            /// The caller must initialize every element on this device's stream before exposing the buffer.
            unsafe fn for_full_write(device: &CudaDevice, n: usize, dtype: DType) -> Result<Self> {
                Ok(match dtype {
                    $(DType::$kind => Self::$kind(device.allocate(n)?)),+
                })
            }

            pub(crate) fn zeros(device: &CudaDevice, n: usize, dtype: DType) -> Result<Self> {
                Ok(match dtype {
                    $(DType::$kind => Self::$kind(device.allocate_zeroed(n)?)),+
                })
            }

        }

        macro_rules! with_buffer {
            ($buf:expr, |$x:ident| $body:expr) => {
                match $buf { $(Buffer::$kind($x) => $body),+ }
            };
        }
    };
}
cuda_types!(define_buffers);

impl Buffer {
    fn len(&self) -> usize {
        with_buffer!(self, |x| x.len())
    }
    fn bytes(&self) -> usize {
        with_buffer!(self, |x| x.num_bytes())
    }
    fn context(&self) -> &Arc<cuda_core::Context> {
        with_buffer!(self, |x| x.context())
    }
    #[cfg(feature = "autograd")]
    pub(crate) fn program_ptr(&self) -> Result<u64> {
        match self {
            Self::F32(_) | Self::F64(_) => Ok(self.ptr()),
            _ => Err(Error::UnsupportedBackendOperation {
                op: "CUDA program dtype",
            }),
        }
    }
    pub(crate) fn ptr(&self) -> u64 {
        with_buffer!(self, |x| x.cu_deviceptr())
    }
}

impl Debug for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Buffer")
            .field("dtype", &self.dtype())
            .field("len", &self.len())
            .finish()
    }
}

mod comparison;
pub(crate) mod cudnn;
mod device;
mod dispatch;
mod fft;
pub(crate) mod gemm;
mod indexing;
pub(crate) use indexing::join;
pub(crate) mod launch;
mod module;
mod optim;
pub use optim::CudaSgdOptions;
mod ordering;
mod padding;
mod reductions;
mod spectral;
mod storage;
mod ternary;
mod transfer;
use crate::{ComplexDType, ComplexTensor, DType, Device, Error, FftNorm, Result, Shape, Tensor};
use cuda_core::DeviceBuffer;
use device::Counters;
pub use device::{CudaDevice, CudaEvent, CudaStats};
use std::{
    fmt::Debug,
    sync::{Arc, atomic::Ordering::Relaxed},
};
pub use storage::CudaStorage;

pub(crate) fn cuda_error(e: impl Debug) -> Error {
    Error::Cuda(format!("{e:?}"))
}

fn unavailable(name: &str) -> Error {
    Error::Cuda(format!("could not load {name}"))
}

#[derive(Debug)]
struct Allocation {
    data: Buffer,
    counters: Arc<Counters>,
}
impl Drop for Allocation {
    fn drop(&mut self) {
        self.counters
            .live_bytes
            .fetch_sub(self.data.bytes(), Relaxed);
    }
}

/// Immutable contiguous storage. Cloning the handle shares its allocation.
#[derive(Clone, Debug)]
pub struct CudaTensor {
    allocation: Arc<Allocation>,
    shape: Shape,
    device: CudaDevice,
    #[cfg(feature = "autograd")]
    history: Option<Arc<crate::autograd::graph::Node>>,
}

fn checked_len(shape: &Shape, dtype: DType) -> Result<usize> {
    let len = shape.checked_elem_count()?;
    len.checked_mul(dtype.size_in_bytes())
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(Error::ShapeElementCountOverflow)?;
    Ok(len)
}

impl CudaTensor {
    pub fn device(&self) -> &CudaDevice {
        &self.device
    }
    pub fn shape(&self) -> &Shape {
        &self.shape
    }
    pub fn dims(&self) -> &[usize] {
        self.shape.dims()
    }
    pub fn dtype(&self) -> DType {
        self.buffer().dtype()
    }
    pub fn elem_count(&self) -> usize {
        self.buffer().len()
    }
    pub fn storage_bytes(&self) -> usize {
        self.buffer().bytes()
    }
    pub(crate) fn buffer(&self) -> &Buffer {
        &self.allocation.data
    }
    pub fn requires_grad(&self) -> bool {
        #[cfg(feature = "autograd")]
        {
            self.history.is_some()
        }
        #[cfg(not(feature = "autograd"))]
        {
            false
        }
    }
    pub fn detach(&self) -> Self {
        Self {
            #[cfg(feature = "autograd")]
            history: None,
            ..self.clone()
        }
    }
    // Only the graph edge is retained. No CPU allocation is kept by the
    // transfer itself and no device values are copied back to record it.
    pub(crate) fn with_source(self, _t: &Tensor) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if _t.requires_grad() && crate::autograd::is_grad_enabled() {
            let output = Self::placeholder(_t)?
                .record_shape(_t, || crate::autograd::ShapeRule::Copy(Device::Cpu))?;
            return Ok(Self {
                history: output.history().cloned(),
                ..self
            });
        }
        Ok(self)
    }
    #[cfg(feature = "autograd")]
    fn placeholder(t: &Tensor) -> Result<Tensor> {
        Tensor::zeros((), t.dtype(), &Device::Cpu)?.broadcast_as(t.shape())
    }
    #[cfg(feature = "autograd")]
    // The proxy carries the correct edge and logical shape but no values.
    // Read kernel inputs from buffer(), never from this metadata view.
    pub(crate) fn source(&self) -> Result<Tensor> {
        Ok(Tensor::zeros((), self.dtype(), &Device::Cpu)?
            .broadcast_as(self.shape())?
            .with_history(self.history.clone()))
    }
    pub fn to_cpu(&self) -> Result<Tensor> {
        let d = self.device();
        let t = with_buffer!(self.buffer(), |x| Tensor::from_vec(
            x.to_host_vec(&d.stream).map_err(cuda_error)?,
            self.shape(),
            &Device::Cpu,
        )?);
        d.counters
            .download_bytes
            .fetch_add(self.storage_bytes(), Relaxed);
        d.counters.synchronizations.fetch_add(1, Relaxed);
        #[cfg(feature = "autograd")]
        if self.requires_grad() {
            return t.record_shape(&self.source()?, || {
                crate::autograd::ShapeRule::Copy(Device::Cpu)
            });
        }
        Ok(t)
    }
    pub fn copy_to(&self, d: &CudaDevice) -> Result<Self> {
        let buffer = self.copy_buffer(d)?;
        d.counters.copy_bytes.fetch_add(buffer.bytes(), Relaxed);
        let result = d.wrap(self.shape.clone(), buffer)?;
        #[cfg(feature = "autograd")]
        if self.requires_grad() {
            return result.with_source(&self.source()?);
        }
        Ok(result)
    }
}

/// Interleaved CUDA complex storage. Dimensions exclude the component axis.
#[derive(Clone, Debug)]
pub struct CudaComplexTensor {
    packed: CudaTensor,
    shape: Shape,
}
impl CudaComplexTensor {
    pub fn from_packed(packed: CudaTensor) -> Result<Self> {
        if !matches!(packed.dtype(), DType::F32 | DType::F64) {
            return Err(Error::UnsupportedDTypeForOp {
                op: "cuda_complex",
                dtype: packed.dtype(),
            });
        }
        let [dims @ .., 2] = packed.dims() else {
            return Err(Error::InvalidArgument {
                op: "cuda_complex",
                reason: "expected trailing axis of length two",
            });
        };
        let shape = dims.into();
        Ok(Self { packed, shape })
    }
    pub fn packed(&self) -> &CudaTensor {
        &self.packed
    }
    pub fn device(&self) -> &CudaDevice {
        self.packed.device()
    }
    pub fn shape(&self) -> &Shape {
        &self.shape
    }
    pub fn dims(&self) -> &[usize] {
        self.shape.dims()
    }
    pub fn dtype(&self) -> ComplexDType {
        if self.packed.dtype() == DType::F32 {
            ComplexDType::C64
        } else {
            ComplexDType::C128
        }
    }
    pub fn copy_to(&self, device: &CudaDevice) -> Result<Self> {
        Self::from_packed(self.packed.copy_to(device)?)
    }
    pub fn to_cpu(&self) -> Result<ComplexTensor> {
        ComplexTensor::from_packed(self.packed.to_cpu()?)
    }
    pub fn fft(&self, dim: isize, n: Option<usize>, norm: FftNorm) -> Result<Self> {
        self.transform(dim, n, norm, false)
    }
    pub fn ifft(&self, dim: isize, n: Option<usize>, norm: FftNorm) -> Result<Self> {
        self.transform(dim, n, norm, true)
    }
    /// Real-inner-product transpose of a length-preserving complex transform.
    pub fn fft_adjoint(&self, dim: isize, norm: FftNorm, inverse: bool) -> Result<Self> {
        let adjoint = match norm {
            FftNorm::Forward => FftNorm::Backward,
            FftNorm::Backward => FftNorm::Forward,
            FftNorm::Ortho => FftNorm::Ortho,
        };
        self.transform(dim, None, adjoint, !inverse)
    }
    fn resized_buffer(&self, axis: usize, len: usize) -> Result<(Shape, Buffer)> {
        let width = self.dims()[axis];
        let mut dims = self.packed.dims().to_vec();
        dims[axis] = len;
        let shape = Shape::from(dims);
        let count = checked_len(&shape, self.packed.dtype())?;
        let d = self.device();
        let buffer = if count == 0 {
            Buffer::zeros(d, 0, self.packed.dtype())?
        } else {
            let inner = self.dims()[axis + 1..].iter().product::<usize>();
            let outer = count / 2 / len / inner;
            let src_width = if width == 0 { 0 } else { width * inner * 2 };
            let dst_width = len * inner * 2;
            let dst = match self.packed.buffer() {
                Buffer::F32(src) => Buffer::F32(d.prepare_fft(src, outer, src_width, dst_width)?),
                Buffer::F64(src) => Buffer::F64(d.prepare_fft(src, outer, src_width, dst_width)?),
                _ => {
                    return Err(Error::UnsupportedBackendOperation {
                        op: "CUDA FFT dtype",
                    });
                }
            };
            d.counters
                .copy_bytes
                .fetch_add(self.packed.storage_bytes().min(dst.bytes()), Relaxed);
            dst
        };
        Ok((shape, buffer))
    }
    fn transform(
        &self,
        dim: isize,
        n: Option<usize>,
        norm: FftNorm,
        inverse: bool,
    ) -> Result<Self> {
        let rank = self.shape.rank();
        let axis = if dim < 0 {
            rank.checked_sub(dim.unsigned_abs())
        } else {
            ((dim as usize) < rank).then_some(dim as usize)
        }
        .ok_or(Error::InvalidAxis { axis: dim, rank })?;
        let len = n.unwrap_or(self.dims()[axis]);
        if len == 0 {
            return Err(Error::InvalidArgument {
                op: "cuda_fft",
                reason: "expected positive FFT length",
            });
        }
        let (shape, mut buffer) = self.resized_buffer(axis, len)?;
        let d = self.device();
        if buffer.len() != 0 {
            let inner = self.dims()[axis + 1..].iter().product::<usize>();
            let scale = match norm {
                FftNorm::Ortho => 1. / (len as f64).sqrt(),
                FftNorm::Forward if !inverse => 1. / len as f64,
                FftNorm::Backward if inverse => 1. / len as f64,
                _ => 1.,
            };
            d.fft_in_place(&mut buffer, len, inner, inverse, scale)?;
        }
        let packed = d.wrap(shape, buffer)?;
        #[cfg(feature = "autograd")]
        let packed = if self.packed.requires_grad() && crate::autograd::is_grad_enabled() {
            let proxy =
                Tensor::zeros((), packed.dtype(), &Device::Cpu)?.broadcast_as(packed.shape())?;
            let proxy = proxy.record([&self.packed.source()?], || {
                Ok(crate::autograd::VjpRule::cuda_fft(CudaFftRule {
                    device: d.clone(),
                    axis,
                    len,
                    width: self.dims()[axis],
                    norm,
                    inverse,
                    adjoint: false,
                }))
            })?;
            CudaTensor {
                history: proxy.history().cloned(),
                ..packed
            }
        } else {
            packed
        };
        Self::from_packed(packed)
    }
}

/// A cuFFT transform is linear, requiring no stored device activation.
/// Its transpose first transforms at the forward FFT length, then undoes
/// the input crop/padding. Higher orders alternate the same pair of maps.
#[cfg(feature = "autograd")]
#[derive(Clone)]
pub(crate) struct CudaFftRule {
    device: CudaDevice,
    axis: usize,
    len: usize,
    width: usize,
    norm: FftNorm,
    inverse: bool,
    adjoint: bool,
}

#[cfg(feature = "autograd")]
impl CudaFftRule {
    fn evaluate(&self, slot: &Tensor, adjoint: bool) -> Result<Tensor> {
        // Only the host interpreter owns the AD slot. Its value is
        // transferred once each way, without recursively recording the
        // implementation. The single edge below retains outer derivatives.
        let input = CudaComplexTensor::from_packed(self.device.upload(&slot.with_history(None))?)?;
        let axis = self.axis as isize;
        let value = if adjoint {
            let transformed = input.fft_adjoint(axis, self.norm, self.inverse)?;
            if self.width == self.len {
                transformed.packed
            } else {
                let (shape, data) = transformed.resized_buffer(self.axis, self.width)?;
                self.device.wrap(shape, data)?
            }
        } else {
            input
                .transform(axis, Some(self.len), self.norm, self.inverse)?
                .packed
        };
        value.to_cpu()?.record([slot], || {
            Ok(crate::autograd::VjpRule::cuda_fft(Self {
                adjoint,
                ..self.clone()
            }))
        })
    }
    pub(crate) fn apply(&self, seed: &Tensor) -> Result<Vec<Tensor>> {
        Ok(vec![self.evaluate(seed, !self.adjoint)?])
    }
    pub(crate) fn push(&self, ds: &[Option<&Tensor>]) -> Result<Tensor> {
        let [Some(d)] = ds else {
            return Err(Error::Cuda("expected one FFT tangent".into()));
        };
        self.evaluate(d, self.adjoint)
    }
    pub(crate) fn bytes(&self) -> usize {
        0
    }
}

#[cfg(feature = "autograd")]
impl CudaTensor {
    /// Callers must arrange ordered access on the allocation's own stream.
    pub(crate) fn exclusive_buffer(&mut self) -> Option<&mut Buffer> {
        Arc::get_mut(&mut self.allocation).map(|a| &mut a.data)
    }
}
