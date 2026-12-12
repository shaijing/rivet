//! CUDA storage, ordering, explicit transfers and interleaved complex FFTs.
//! The driver and math libraries are loaded only by actual CUDA operations.
use crate::{
    ComplexDType, ComplexTensor, DType, Device, Error, FftNorm, Result, Shape, Tensor, WithDType,
};
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtrMut, DeviceRepr};
use std::{
    fmt::Debug,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicUsize, Ordering::Relaxed},
    },
};

pub(crate) fn cuda_error(e: impl Debug) -> Error {
    Error::Cuda(format!("{e:?}"))
}

fn unavailable(name: &str) -> Error {
    Error::Cuda(format!("could not load {name}"))
}

fn driver() -> Result<()> {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    // SAFETY: cudarc probes only the installed vendor driver names. It
    // releases the temporary library without retaining function pointers.
    if *AVAILABLE.get_or_init(|| unsafe { cudarc::driver::sys::is_culib_present() }) {
        Ok(())
    } else {
        Err(unavailable("CUDA driver"))
    }
}

#[derive(Debug, Default)]
struct Counters {
    upload_bytes: AtomicUsize,
    download_bytes: AtomicUsize,
    copy_bytes: AtomicUsize,
    kernels: AtomicUsize,
    allocations: AtomicUsize,
    live_bytes: AtomicUsize,
    peak_bytes: AtomicUsize,
    synchronizations: AtomicUsize,
}

/// Cumulative transfers and tensor allocation totals for a stream family.
/// Live/peak bytes count owned tensor storage, not allocator reservations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaStats {
    pub upload_bytes: usize,
    pub download_bytes: usize,
    pub copy_bytes: usize,
    pub kernels: usize,
    pub allocations: usize,
    pub live_bytes: usize,
    pub peak_bytes: usize,
    pub synchronizations: usize,
}

#[derive(Clone, Debug)]
pub struct CudaDevice {
    stream: Arc<CudaStream>,
    counters: Arc<Counters>,
}

#[derive(Clone, Debug)]
pub struct CudaEvent {
    inner: Arc<cudarc::driver::CudaEvent>,
    counters: Arc<Counters>,
}

impl CudaEvent {
    pub fn synchronize(&self) -> Result<()> {
        self.inner.synchronize().map_err(cuda_error)?;
        self.counters.synchronizations.fetch_add(1, Relaxed);
        Ok(())
    }
    pub fn is_complete(&self) -> Result<bool> {
        self.inner.context().bind_to_thread().map_err(cuda_error)?;
        self.inner.try_is_complete().map_err(cuda_error)
    }
}

#[derive(Debug)]
pub(crate) enum Buffer {
    F32(CudaSlice<f32>),
    F64(CudaSlice<f64>),
}
impl Buffer {
    fn len(&self) -> usize {
        match self {
            Self::F32(x) => x.len(),
            Self::F64(x) => x.len(),
        }
    }
    fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::F64(_) => DType::F64,
        }
    }
    fn bytes(&self) -> usize {
        match self {
            Self::F32(x) => x.num_bytes(),
            Self::F64(x) => x.num_bytes(),
        }
    }
    fn stream(&self) -> &Arc<CudaStream> {
        match self {
            Self::F32(x) => x.stream(),
            Self::F64(x) => x.stream(),
        }
    }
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

impl CudaDevice {
    pub fn count() -> Result<usize> {
        driver()?;
        Ok(CudaContext::device_count().map_err(cuda_error)? as usize)
    }
    pub fn new(ordinal: usize) -> Result<Self> {
        if ordinal >= Self::count()? {
            return Err(Error::Cuda(format!(
                "invalid CUDA device ordinal {ordinal}"
            )));
        }
        let context = CudaContext::new(ordinal).map_err(cuda_error)?;
        let stream = context.new_stream().map_err(cuda_error)?;
        Ok(Self {
            stream,
            counters: Arc::default(),
        })
    }
    pub fn ordinal(&self) -> usize {
        self.context().ordinal()
    }
    pub fn name(&self) -> Result<String> {
        self.context().name().map_err(cuda_error)
    }
    pub fn has_async_alloc(&self) -> bool {
        self.context().has_async_alloc()
    }
    /// Driver pool (used bytes, high-water mark) shared by the device.
    /// No synchronization or reset is implied by a query.
    pub fn pool_bytes(&self) -> Result<(u64, u64)> {
        use cudarc::driver::{result, sys::CUmemPool_attribute as Attr};
        let ctx = self.context();
        if !ctx.has_async_alloc() {
            return Err(Error::Cuda("CUDA memory pools are unavailable".into()));
        }
        ctx.bind_to_thread().map_err(cuda_error)?;
        let mut used = 0u64;
        let mut peak = 0u64;
        // SAFETY: the live context owns a valid device. The two documented
        // byte counters both expect a pointer to an unsigned 64-bit value.
        unsafe {
            let pool = result::device::get_mem_pool(ctx.cu_device()).map_err(cuda_error)?;
            result::mem_pool::get_attribute(
                pool,
                Attr::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
                (&raw mut used).cast(),
            )
            .map_err(cuda_error)?;
            result::mem_pool::get_attribute(
                pool,
                Attr::CU_MEMPOOL_ATTR_USED_MEM_HIGH,
                (&raw mut peak).cast(),
            )
            .map_err(cuda_error)?;
        }
        Ok((used, peak))
    }
    pub fn same_context(&self, other: &Self) -> bool {
        self.context() == other.context()
    }
    pub(crate) fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }
    pub(crate) fn context(&self) -> &Arc<CudaContext> {
        self.stream().context()
    }
    pub(crate) fn count_kernel(&self) {
        self.counters.kernels.fetch_add(1, Relaxed);
    }
    pub fn stats(&self) -> CudaStats {
        let c = &self.counters;
        CudaStats {
            upload_bytes: c.upload_bytes.load(Relaxed),
            download_bytes: c.download_bytes.load(Relaxed),
            copy_bytes: c.copy_bytes.load(Relaxed),
            allocations: c.allocations.load(Relaxed),
            live_bytes: c.live_bytes.load(Relaxed),
            peak_bytes: c.peak_bytes.load(Relaxed),
            kernels: c.kernels.load(Relaxed),
            synchronizations: c.synchronizations.load(Relaxed),
        }
    }
    pub fn fork(&self) -> Result<Self> {
        Ok(Self {
            stream: self.stream.fork().map_err(cuda_error)?,
            counters: self.counters.clone(),
        })
    }
    pub fn record_event(&self) -> Result<CudaEvent> {
        Ok(CudaEvent {
            inner: Arc::new(self.stream.record_event(None).map_err(cuda_error)?),
            counters: self.counters.clone(),
        })
    }
    pub fn wait(&self, event: &CudaEvent) -> Result<()> {
        self.stream.wait(&event.inner).map_err(cuda_error)
    }
    pub fn synchronize(&self) -> Result<()> {
        self.stream.synchronize().map_err(cuda_error)?;
        self.counters.synchronizations.fetch_add(1, Relaxed);
        Ok(())
    }
    pub fn zeros(&self, shape: impl Into<Shape>, dtype: DType) -> Result<CudaTensor> {
        let shape = shape.into();
        let n = checked_len(&shape, dtype)?;
        let data = match dtype {
            DType::F32 => Buffer::F32(self.stream.alloc_zeros(n).map_err(cuda_error)?),
            DType::F64 => Buffer::F64(self.stream.alloc_zeros(n).map_err(cuda_error)?),
            _ => {
                return Err(Error::UnsupportedDTypeForOp {
                    op: "cuda_zeros",
                    dtype,
                });
            }
        };
        self.wrap(shape, data)
    }
    pub(crate) fn wrap(&self, shape: Shape, data: Buffer) -> Result<CudaTensor> {
        if data.stream().context() != self.context() {
            return Err(Error::DeviceMismatch);
        }
        if checked_len(&shape, data.dtype())? != data.len() {
            return Err(Error::Cuda(
                "CUDA buffer length disagrees with tensor shape".into(),
            ));
        }
        let c = &self.counters;
        let bytes = data.bytes();
        let live = c.live_bytes.fetch_add(bytes, Relaxed) + bytes;
        c.peak_bytes.fetch_max(live, Relaxed);
        c.allocations.fetch_add(1, Relaxed);
        Ok(CudaTensor {
            shape,
            device: self.clone(),
            allocation: Arc::new(Allocation {
                data,
                counters: c.clone(),
            }),
            #[cfg(feature = "autograd")]
            history: None,
        })
    }
    #[cfg(feature = "autograd")]
    pub(crate) fn upload_indices(&self, ids: &[u64]) -> Result<CudaSlice<u64>> {
        let buf = self.stream.clone_htod(ids).map_err(cuda_error)?;
        self.counters
            .upload_bytes
            .fetch_add(buf.num_bytes(), Relaxed);
        Ok(buf)
    }
    fn upload_raw<T: WithDType + DeviceRepr>(&self, t: &Tensor) -> Result<CudaSlice<T>> {
        t.with_cpu_storage_inner(|storage, layout| {
            let values = T::cpu_storage_ref_as_slice(storage)?;
            if let Some((start, end)) = layout.contiguous_offsets() {
                return self
                    .stream
                    .clone_htod(&values[start..end])
                    .map_err(cuda_error);
            }
            let dense = layout
                .strided_index()
                .map(|i| values[i])
                .collect::<Vec<_>>();
            self.stream.clone_htod(&dense).map_err(cuda_error)
        })
    }
    pub fn upload(&self, t: &Tensor) -> Result<CudaTensor> {
        checked_len(t.shape(), t.dtype())?;
        let data = match t.dtype() {
            DType::F32 => Buffer::F32(self.upload_raw(t)?),
            DType::F64 => Buffer::F64(self.upload_raw(t)?),
            dtype => {
                return Err(Error::UnsupportedDTypeForOp {
                    op: "cuda_upload",
                    dtype,
                });
            }
        };
        self.counters.upload_bytes.fetch_add(data.bytes(), Relaxed);
        self.wrap(t.shape().clone(), data)?.with_source(t)
    }
    pub fn upload_complex(&self, t: &ComplexTensor) -> Result<CudaComplexTensor> {
        CudaComplexTensor::from_packed(self.upload(t.packed())?)
    }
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
        let t = match self.buffer() {
            Buffer::F32(x) => Tensor::from_vec(
                d.stream.clone_dtoh(x).map_err(cuda_error)?,
                self.shape(),
                &Device::Cpu,
            )?,
            Buffer::F64(x) => Tensor::from_vec(
                d.stream.clone_dtoh(x).map_err(cuda_error)?,
                self.shape(),
                &Device::Cpu,
            )?,
        };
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
    fn finish_copy(&self, d: &CudaDevice, done: &cudarc::driver::CudaEvent) -> Result<()> {
        // The source stream must not free or donate the buffer while the
        // destination is reading. A failed fence needs a synchronous drain.
        if let Err(err) = done
            .record(d.stream())
            .and_then(|()| self.device.stream.wait(done))
        {
            if let Err(sync) = d.synchronize() {
                // Neither ordering mechanism succeeded. Pin just the allocation
                // rather than risk reusing it during a pending device read.
                std::mem::forget(self.allocation.clone());
                return Err(Error::Cuda(format!(
                    "copy fence failed: {err:?}, drain failed: {sync}"
                )));
            }
            return Err(cuda_error(err));
        }
        Ok(())
    }
    pub fn copy_to(&self, d: &CudaDevice) -> Result<Self> {
        // Reserve the completion event before submitting any peer reads.
        let done = (!Arc::ptr_eq(&d.stream, &self.device.stream))
            .then(|| d.context().new_event(None))
            .transpose()
            .map_err(cuda_error)?;
        let buffer = match self.buffer() {
            Buffer::F32(x) => Buffer::F32(d.stream.clone_dtod(x).map_err(cuda_error)?),
            Buffer::F64(x) => Buffer::F64(d.stream.clone_dtod(x).map_err(cuda_error)?),
        };
        if let Some(done) = done {
            self.finish_copy(d, &done)?;
        }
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
            match self.dtype() {
                ComplexDType::C64 => Buffer::F32(d.stream.null().map_err(cuda_error)?),
                ComplexDType::C128 => Buffer::F64(d.stream.null().map_err(cuda_error)?),
            }
        } else {
            let inner = self.dims()[axis + 1..].iter().product::<usize>();
            let outer = count / 2 / len / inner;
            let src_width = if width == 0 { 0 } else { width * inner * 2 };
            let dst_width = len * inner * 2;
            let dst = match self.packed.buffer() {
                Buffer::F32(src) => Buffer::F32(d.prepare_fft(src, outer, src_width, dst_width)?),
                Buffer::F64(src) => Buffer::F64(d.prepare_fft(src, outer, src_width, dst_width)?),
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

impl CudaDevice {
    fn prepare_fft<T: DeviceRepr + cudarc::driver::ValidAsZeroBits>(
        &self,
        src: &CudaSlice<T>,
        outer: usize,
        from: usize,
        to: usize,
    ) -> Result<CudaSlice<T>> {
        if from == to {
            return self.stream.clone_dtod(src).map_err(cuda_error);
        }
        let mut out = self.stream.alloc_zeros(outer * to).map_err(cuda_error)?;
        let n = from.min(to);
        if n != 0 {
            for i in 0..outer {
                let src = src.slice(i * from..i * from + n);
                let mut dst = out.slice_mut(i * to..i * to + n);
                self.stream
                    .memcpy_dtod(&src, &mut dst)
                    .map_err(cuda_error)?;
            }
        }
        Ok(out)
    }

    fn fft_in_place(
        &self,
        buffer: &mut Buffer,
        n: usize,
        inner: usize,
        inverse: bool,
        scale: f64,
    ) -> Result<()> {
        use cudarc::{
            cublas,
            cufft::{self, CudaFft, FftDirection, sys::cufftType},
        };
        // SAFETY: probing vendor libraries neither calls user code nor keeps
        // any symbols from the temporary handles.
        if !unsafe { cufft::sys::is_culib_present() } {
            return Err(unavailable("cuFFT"));
        }
        if scale != 1. && !unsafe { cublas::sys::is_culib_present() } {
            return Err(unavailable("cuBLAS"));
        }
        self.context().bind_to_thread().map_err(cuda_error)?;
        let single = matches!(buffer, Buffer::F32(_));
        let (ty, scalar_bytes) = match buffer {
            Buffer::F32(_) => (cufftType::CUFFT_C2C, 4),
            Buffer::F64(_) => (cufftType::CUFFT_Z2Z, 8),
        };
        let direction = if inverse {
            FftDirection::Inverse
        } else {
            FftDirection::Forward
        };
        let block = n * inner * 2;
        let len = buffer.len();
        let fft_len = i32::try_from(n).map_err(|_| Error::ShapeElementCountOverflow)?;
        let stride = i32::try_from(inner).map_err(|_| Error::ShapeElementCountOverflow)?;
        let runs = i32::try_from(len / 2 / n).map_err(|_| Error::ShapeElementCountOverflow)?;
        let contiguous = inner == 1;
        let plan = if contiguous {
            CudaFft::plan_1d(fft_len, ty, runs, self.stream.clone())
        } else {
            i32::try_from(n * inner).map_err(|_| Error::ShapeElementCountOverflow)?;
            CudaFft::plan_many(
                &[fft_len],
                Some(&[fft_len]),
                stride,
                1,
                Some(&[fft_len]),
                stride,
                1,
                ty,
                stride,
                self.stream.clone(),
            )
        }
        .map_err(cuda_error)?;
        let (base, _fence) = match buffer {
            Buffer::F32(x) => x.device_ptr_mut(&self.stream),
            Buffer::F64(x) => x.device_ptr_mut(&self.stream),
        };
        let step = if contiguous { len } else { block };
        for start in (0..len).step_by(step) {
            let addr = base + (start * scalar_bytes) as u64;
            // SAFETY: the exclusively borrowed, interleaved allocation is
            // CUDA-aligned. Each launch covers exactly one chunk of n*inner
            // complex values (or all contiguous chunks). cuFFT supports
            // identical input/output pointers for C2C and Z2Z. The pointer
            // guard records completion on this same stream after scaling.
            unsafe {
                match single {
                    true => cufft::result::exec_c2c(
                        plan.handle(),
                        addr as *mut _,
                        addr as *mut _,
                        direction as i32,
                    ),
                    false => cufft::result::exec_z2z(
                        plan.handle(),
                        addr as *mut _,
                        addr as *mut _,
                        direction as i32,
                    ),
                }
            }
            .map_err(cuda_error)?;
            self.count_kernel();
        }
        if scale != 1. {
            let blas = cublas::CudaBlas::new(self.stream.clone()).map_err(cuda_error)?;
            // SAFETY: the fresh handle is in host pointer mode. The scalar
            // is copied during submission. len real elements at stride one
            // exactly span the borrowed allocation on the cuFFT stream.
            unsafe {
                match single {
                    true => cublas::sys::cublasSscal_v2_64(
                        *blas.handle(),
                        len as i64,
                        &(scale as f32),
                        base as *mut f32,
                        1,
                    ),
                    false => cublas::sys::cublasDscal_v2_64(
                        *blas.handle(),
                        len as i64,
                        &scale,
                        base as *mut f64,
                        1,
                    ),
                }
            }
            .result()
            .map_err(cuda_error)?;
            self.count_kernel();
        }
        Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;
    use cudarc::driver::{result::DriverError, sys::cudaError_enum};

    #[test]
    fn failed_copy_fence_drains_destination_before_returning() -> Result<()> {
        let src = CudaDevice::new(0)?;
        let dst = src.fork()?;
        let x = src.zeros(256, DType::F32)?;
        let done = dst.context().new_event(None).map_err(cuda_error)?;
        let Buffer::F32(data) = x.buffer() else {
            unreachable!()
        };
        let _copy = dst.stream.clone_dtod(data).map_err(cuda_error)?;
        let before = dst.stats().synchronizations;
        dst.context()
            .record_err::<()>(Err(DriverError(cudaError_enum::CUDA_ERROR_INVALID_VALUE)));
        assert!(x.finish_copy(&dst, &done).is_err());
        assert_eq!(dst.stats().synchronizations, before + 1);
        assert_eq!(Arc::strong_count(&x.allocation), 1);
        x.copy_to(&dst)?;
        assert_eq!(dst.stats().synchronizations, before + 1);
        Ok(())
    }
}
