//! Each buffer is allocated, used and retired on its owning stream. The only
//! exception is a destination-stream copy, ordered in both directions below.
use super::{Buffer, CudaDevice, CudaTensor, cuda_error};
use crate::{Error, Layout, Result, Storage, WithDType};
use cuda_core::{
    Context, DeviceAllocation, DeviceBuffer, DeviceCopy, Event, IntoResult, RawDeviceBuffer,
    Stream, memory, sys,
};
use std::sync::Arc;

// DeviceBuffer's default deallocator uses a background worker. Enqueue the
// free immediately instead so a tight sequence of tensors can reuse the pool
// on the next allocation, even while the host is ahead of GPU execution.
struct StreamAllocation {
    ptr: sys::CUdeviceptr,
    bytes: usize,
    stream: Arc<Stream>,
}

// SAFETY: the allocation and its owning stream stay live together. All
// accesses use this stream or the two-way copy fence in copy_buffer.
unsafe impl DeviceAllocation for StreamAllocation {
    fn device_ptr(&self) -> sys::CUdeviceptr {
        self.ptr
    }
    fn len_bytes(&self) -> usize {
        self.bytes
    }
    fn context(&self) -> Arc<Context> {
        self.stream.context().clone()
    }
}

impl Drop for StreamAllocation {
    fn drop(&mut self) {
        let ctx = self.stream.context();
        // SAFETY: one owner releases this malloc_async allocation on its
        // original stream after all users, including peer copies.
        ctx.record_err(
            ctx.bind_to_thread()
                .and_then(|()| unsafe { memory::free_async(self.ptr, self.stream.cu_stream()) }),
        );
    }
}

impl CudaDevice {
    // Only the initializing methods below can observe unwritten storage.
    pub(super) fn allocate<T: DeviceCopy>(&self, n: usize) -> Result<DeviceBuffer<T>> {
        let bytes = n
            .checked_mul(size_of::<T>())
            .filter(|&v| v <= isize::MAX as usize)
            .ok_or(Error::ShapeElementCountOverflow)?;
        if bytes == 0 || !self.has_async_alloc() {
            return DeviceBuffer::zeroed(self.stream(), n).map_err(cuda_error);
        }
        self.context().bind_to_thread().map_err(cuda_error)?;
        // SAFETY: nonempty checked extent and a bound, retained stream.
        let ptr =
            unsafe { memory::malloc_async(self.stream.cu_stream(), bytes) }.map_err(cuda_error)?;
        let owner = Arc::new(StreamAllocation {
            ptr,
            bytes,
            stream: self.stream.clone(),
        });
        let storage = RawDeviceBuffer::foreign(owner, bytes);
        // SAFETY: full aligned allocation with no aliases. The caller
        // initializes every element before the first read on this stream.
        unsafe { DeviceBuffer::from_storage_copy(storage, n) }.map_err(cuda_error)
    }

    pub(super) fn allocate_zeroed<T: DeviceCopy>(&self, n: usize) -> Result<DeviceBuffer<T>> {
        let buf = self.allocate(n)?;
        if self.has_async_alloc() && buf.num_bytes() != 0 {
            // SAFETY: the allocation just created is private to this stream.
            unsafe {
                memory::memset_d8_async(
                    buf.cu_deviceptr(),
                    0,
                    buf.num_bytes(),
                    self.stream.cu_stream(),
                )
            }
            .map_err(cuda_error)?;
        }
        Ok(buf)
    }

    pub(super) fn upload_view<T: DeviceCopy + WithDType>(
        &self,
        data: &Arc<Storage>,
        layout: Option<&Layout>,
    ) -> Result<DeviceBuffer<T>> {
        match layout {
            None => self.upload_host(data.clone(), |s| T::cpu_storage_as_slice(s.cpu()?)),
            Some(l) if l.elem_count() == 0 => self.allocate(0),
            Some(l) => {
                if let Some((start, end)) = l.contiguous_offsets() {
                    self.upload_host(data.clone(), |s| {
                        Ok(&T::cpu_storage_as_slice(s.cpu()?)?[start..end])
                    })
                } else {
                    let src = T::cpu_storage_as_slice(data.cpu()?)?;
                    let packed = l.strided_index().map(|i| src[i]).collect::<Vec<_>>();
                    self.upload_host(Arc::new(packed), |v| Ok(v.as_slice()))
                }
            }
        }
    }

    // The backing data must stay at a stable address when the owner moves.
    // The Arc keeps the backing storage stationary through completion.
    pub(super) fn upload_host<T: DeviceCopy, O: Send + Sync + 'static>(
        &self,
        owner: Arc<O>,
        view: impl FnOnce(&O) -> Result<&[T]>,
    ) -> Result<DeviceBuffer<T>> {
        let src = view(&owner)?;
        let buf = self.allocate(src.len())?;
        if buf.num_bytes() != 0 {
            self.context().bind_to_thread().map_err(cuda_error)?;
            // SAFETY: identical element types and lengths. The completion
            // event keeps the immutable heap storage alive through the DMA.
            unsafe {
                memory::memcpy_htod_async(
                    buf.cu_deviceptr(),
                    src.as_ptr(),
                    buf.num_bytes(),
                    self.stream.cu_stream(),
                )
            }
            .map_err(cuda_error)?;
            cuda_core::completion::retain_until_complete(owner, &self.stream)
                .map_err(cuda_error)?;
        }
        Ok(buf)
    }
}

impl Buffer {
    fn copy_destination(&self, dst: &CudaDevice) -> Result<Self> {
        macro_rules! allocate_like {
            ($($kind:ident: $ty:ty),+) => {
                match self { $(Self::$kind(src) => Self::$kind(dst.allocate(src.len())?)),+ }
            };
        }
        Ok(cuda_types!(allocate_like))
    }
}

impl CudaTensor {
    pub(super) fn copy_buffer(&self, dst: &CudaDevice) -> Result<Buffer> {
        if self.elem_count() == 0 || Arc::ptr_eq(dst.stream(), self.device.stream()) {
            return self.enqueue_copy(dst);
        }
        let done = dst
            .context()
            .new_event_with_flags(None)
            .map_err(cuda_error)?;
        dst.wait(&self.device.record_event()?)?;
        let buffer = self.enqueue_copy(dst)?;
        self.finish_copy(dst, &done)?;
        Ok(buffer)
    }

    fn enqueue_copy(&self, dst: &CudaDevice) -> Result<Buffer> {
        let out = self.buffer().copy_destination(dst)?;
        if out.len() != 0 {
            dst.context().bind_to_thread().map_err(cuda_error)?;
            // SAFETY: the fresh destination has the source dtype and extent.
            // copy_buffer orders the read after production and before reuse.
            unsafe {
                if self.device.same_context(dst) {
                    memory::memcpy_dtod_async(
                        out.ptr(),
                        self.buffer().ptr(),
                        out.bytes(),
                        dst.stream.cu_stream(),
                    )
                } else {
                    sys::cuMemcpyPeerAsync(
                        out.ptr(),
                        dst.context().cu_ctx(),
                        self.buffer().ptr(),
                        self.device.context().cu_ctx(),
                        out.bytes(),
                        dst.stream.cu_stream(),
                    )
                    .result()
                }
            }
            .map_err(cuda_error)?;
        }
        Ok(out)
    }

    fn finish_copy(&self, dst: &CudaDevice, done: &Event) -> Result<()> {
        if let Err(err) = done
            .record(dst.stream())
            .map_err(cuda_error)
            .and_then(|()| self.device.wait_inner(done))
        {
            if let Err(sync) = dst.synchronize() {
                // Without either fence the source may still be in use.
                std::mem::forget(self.allocation.clone());
                return Err(Error::Cuda(format!(
                    "copy fence failed: {err}, drain failed: {sync}"
                )));
            }
            return Err(err);
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::DType;
    use cuda_core::{DriverError, sys};

    #[test]
    fn failed_copy_fence_drains_destination_before_returning() -> Result<()> {
        let src = CudaDevice::new(0)?;
        let dst = src.fork()?;
        let x = src.zeros(256, DType::F32)?;
        let done = dst
            .context()
            .new_event_with_flags(None)
            .map_err(cuda_error)?;
        dst.wait(&src.record_event()?)?;
        let _copy = x.enqueue_copy(&dst)?;
        let before = dst.stats().synchronizations;
        dst.context().record_err::<()>(Err(DriverError(
            sys::cudaError_enum_CUDA_ERROR_INVALID_VALUE,
        )));
        assert!(x.finish_copy(&dst, &done).is_err());
        assert_eq!(dst.stats().synchronizations, before + 1);
        assert_eq!(Arc::strong_count(&x.allocation), 1);
        x.copy_to(&dst)?;
        assert_eq!(dst.stats().synchronizations, before + 1);
        Ok(())
    }
}
