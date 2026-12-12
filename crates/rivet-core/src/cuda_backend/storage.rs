//! Device allocations for ordinary tensors. Layout and differentiation history
//! belong to Tensor, including when multiple views refer to one allocation.
use super::{Allocation, Buffer, CudaDevice, CudaTensor, checked_len, cuda_error, gemm};
use crate::{
    CpuStorage, CpuStorageRef, DType, Error, Layout, Result, Shape, WithDType,
    backend::{BackendDevice, BackendStorage},
    storage::validate_layout_for_storage,
};
use cudarc::{
    driver::{CudaFunction, DeviceRepr, LaunchConfig, PushKernelArg},
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
use std::sync::Arc;

#[derive(Debug)]
pub struct CudaStorage {
    allocation: Arc<Allocation>,
    device: Arc<CudaDevice>,
}

impl CudaStorage {
    // Only private, history-free kernel results cross this boundary.
    pub(super) fn from_buffer(t: CudaTensor) -> Self {
        debug_assert!(!t.requires_grad());
        Self {
            allocation: t.allocation,
            device: Arc::new(t.device),
        }
    }
}

// Matches View in kernels/layout.cu. All strides and offsets count elements.
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct View {
    offset: u64,
    rank: u64,
    dims: [u64; 32],
    strides: [u64; 32],
}
// SAFETY: fixed-width integers, fully initialized and no padding.
unsafe impl DeviceRepr for View {}
impl View {
    fn checked(len: usize, l: &Layout) -> Result<Self> {
        validate_layout_for_storage(l, len)?;
        let mut view = Self {
            offset: l.start_offset() as u64,
            ..Self::default()
        };
        if !l.is_contiguous() {
            if l.dims().len() > 32 {
                return Err(Error::UnsupportedBackendOperation {
                    op: "CUDA strided rank > 32",
                });
            }
            view.rank = l.dims().len() as u64;
            for (i, (&n, &s)) in l.dims().iter().zip(l.stride()).enumerate() {
                view.dims[i] = n as u64;
                view.strides[i] = s as u64;
            }
        }
        Ok(view)
    }
}

impl CudaDevice {
    pub(crate) fn upload_storage(
        &self,
        data: &CpuStorage,
        layout: Option<&Layout>,
    ) -> Result<CudaStorage> {
        fn gather<'a, T: Copy>(
            s: &'a [T],
            layout: Option<&Layout>,
        ) -> Result<std::borrow::Cow<'a, [T]>> {
            let Some(l) = layout else { return Ok(s.into()) };
            validate_layout_for_storage(l, s.len())?;
            if l.elem_count() == 0 {
                return Ok(s[..0].into());
            }
            Ok(if let Some((i, j)) = l.contiguous_offsets() {
                s[i..j].into()
            } else {
                l.strided_index().map(|i| s[i]).collect()
            })
        }
        let buffer = match data.as_ref() {
            CpuStorageRef::F32(x) => Buffer::F32(
                self.stream
                    .clone_htod(gather(x, layout)?.as_ref())
                    .map_err(cuda_error)?,
            ),
            CpuStorageRef::F64(x) => Buffer::F64(
                self.stream
                    .clone_htod(gather(x, layout)?.as_ref())
                    .map_err(cuda_error)?,
            ),
            _ => {
                return Err(Error::UnsupportedDTypeForOp {
                    op: "cuda_upload",
                    dtype: data.dtype(),
                });
            }
        };
        self.counters
            .upload_bytes
            .fetch_add(buffer.bytes(), std::sync::atomic::Ordering::Relaxed);
        self.wrap(buffer.len().into(), buffer)
            .map(CudaStorage::from_buffer)
    }

    fn kernel(&self, name: &str, dtype: DType) -> Result<CudaFunction> {
        let cache = &self.counters.eager;
        let module = if let Some(module) = cache.get() {
            module
        } else {
            // SAFETY: probe the vendor library before using dynamic bindings.
            if !unsafe { cudarc::nvrtc::sys::is_culib_present() } {
                return Err(Error::Cuda("NVRTC is unavailable".into()));
            }
            // The source and compiler options are independent of the stream.
            // Share the PTX, but load a module in each owning context.
            static PTX: std::sync::OnceLock<std::result::Result<cudarc::nvrtc::Ptx, String>> =
                std::sync::OnceLock::new();
            let ptx = PTX
                .get_or_init(|| {
                    compile_ptx_with_opts(
                        concat!(
                            include_str!("kernels/layout.cu"),
                            "\n",
                            include_str!("kernels/elementwise.cu"),
                            "\n",
                            include_str!("kernels/comparison.cu"),
                            "\n",
                            include_str!("kernels/reduction.cu")
                        ),
                        CompileOptions {
                            fmad: Some(false),
                            ..Default::default()
                        },
                    )
                    .map_err(|e| format!("{e:?}"))
                })
                .as_ref()
                .map_err(|e| Error::Cuda(e.clone()))?;
            let module = self
                .context()
                .load_module(ptx.clone())
                .map_err(cuda_error)?;
            cache.get_or_init(|| module)
        };
        let suffix = match dtype {
            DType::F32 => "f32",
            DType::F64 => "f64",
            DType::U8 => "u8",
            DType::I64 => "i64",
            _ => {
                return Err(Error::UnsupportedDTypeForOp {
                    op: "cuda_kernel",
                    dtype,
                });
            }
        };
        module
            .load_function(&format!("{name}_{suffix}"))
            .map_err(cuda_error)
    }
}

impl BackendStorage for CudaStorage {
    type Device = CudaDevice;
    fn dtype(&self) -> DType {
        self.allocation.data.dtype()
    }
    fn device(&self) -> &CudaDevice {
        &self.device
    }
    fn try_clone(&self, _: &Layout) -> Result<Self> {
        self.raw(self.len().into())
            .copy_to(self.device())
            .map(CudaStorage::from_buffer)
    }
    fn to_dtype(&self, l: &Layout, dtype: DType) -> Result<Self> {
        if dtype == self.dtype() {
            return self.copy_to(l, self.device());
        }
        if !matches!(dtype, DType::F32 | DType::F64) || self.dtype() == DType::I64 {
            return Err(Error::UnsupportedDTypeForOp {
                op: "cuda_cast",
                dtype,
            });
        }
        self.launch(l, dtype, l.checked_elem_count()?, Kernel::Cast)
    }
    fn copy_to(&self, l: &Layout, d: &CudaDevice) -> Result<Self> {
        validate_layout_for_storage(l, self.len())?;
        if l.is_contiguous() && l.start_offset() == 0 && l.elem_count() == self.len() {
            return self
                .raw(l.shape().clone())
                .copy_to(d)
                .map(CudaStorage::from_buffer);
        }
        let packed = self.eval(l, None, "copy", 0., 0.)?;
        if Arc::ptr_eq(d.stream(), self.device.stream()) {
            Ok(packed)
        } else {
            packed
                .raw(l.shape().clone())
                .copy_to(d)
                .map(CudaStorage::from_buffer)
        }
    }
}

pub(super) enum Kernel<'a> {
    Select {
        rhs: &'a CudaStorage,
        right: &'a Layout,
        mask: &'a CudaStorage,
        condition: &'a Layout,
    },
    Eval {
        rhs: Option<(&'a CudaStorage, &'a Layout)>,
        op: &'static str,
        alpha: f64,
        beta: f64,
    },
    Reduce {
        width: u64,
        inner: u64,
        name: &'static str,
    },
    Fold(&'a Layout),
    Cast,
}

impl CudaStorage {
    pub(crate) fn len(&self) -> usize {
        self.allocation.data.len()
    }
    fn raw(&self, shape: Shape) -> CudaTensor {
        CudaTensor {
            allocation: self.allocation.clone(),
            device: self.device.as_ref().clone(),
            shape,
            #[cfg(feature = "autograd")]
            history: None,
        }
    }
    fn dense(&self, l: &Layout, d: &CudaDevice) -> Result<CudaTensor> {
        validate_layout_for_storage(l, self.len())?;
        if l.is_contiguous()
            && l.start_offset() == 0
            && l.elem_count() == self.len()
            && Arc::ptr_eq(self.device.stream(), d.stream())
        {
            return Ok(self.raw(l.shape().clone()));
        }
        Ok(self.copy_to(l, d)?.raw(l.shape().clone()))
    }
    // Preserve broadcast and strided views when the producer uses this stream.
    // A different stream requires an ordered copy retained through launch.
    fn operand<'a>(
        &'a self,
        layout: &Layout,
        device: &CudaDevice,
        copy: &'a mut Option<CudaTensor>,
    ) -> Result<(&'a Buffer, View)> {
        if !self.device.same_context(device) {
            return Err(Error::DeviceMismatch);
        }
        if Arc::ptr_eq(self.device.stream(), device.stream()) {
            Ok((&self.allocation.data, View::checked(self.len(), layout)?))
        } else {
            let dense = copy.insert(self.dense(layout, device)?);
            Ok((dense.buffer(), View::default()))
        }
    }
    pub(crate) fn download(&self, l: &Layout) -> Result<CpuStorage> {
        let x = self.dense(l, self.device())?;
        let data = match x.buffer() {
            Buffer::U8(s) => {
                u8::into_cpu_storage(self.device.stream.clone_dtoh(s).map_err(cuda_error)?)?
            }
            Buffer::I64(s) => {
                i64::into_cpu_storage(self.device.stream.clone_dtoh(s).map_err(cuda_error)?)?
            }
            Buffer::F32(s) => {
                f32::into_cpu_storage(self.device.stream.clone_dtoh(s).map_err(cuda_error)?)?
            }
            Buffer::F64(s) => {
                f64::into_cpu_storage(self.device.stream.clone_dtoh(s).map_err(cuda_error)?)?
            }
        };
        use std::sync::atomic::Ordering::Relaxed;
        self.device
            .counters
            .download_bytes
            .fetch_add(x.storage_bytes(), Relaxed);
        self.device.counters.synchronizations.fetch_add(1, Relaxed);
        Ok(data)
    }
    pub(crate) fn matmul(&self, x: &Layout, rhs: &Self, y: &Layout) -> Result<Self> {
        let mut dims = x.dims().to_vec();
        *dims.last_mut().ok_or(Error::DeviceMismatch)? =
            *y.dims().last().ok_or(Error::DeviceMismatch)?;
        let shape = Shape::from(dims);
        if checked_len(&shape, self.dtype())? == 0 || x.elem_count() == 0 {
            return BackendDevice::zeros(self.device(), &shape, self.dtype());
        }
        let plan = gemm::Plan::for_operands(x.shape(), y.shape())
            .ok_or(Error::UnsupportedBackendOperation { op: "cuda_matmul" })?;
        let d = self.device();
        let handle = gemm::Plan::handle(d)?;
        plan.run(&handle, d, &self.dense(x, d)?, &rhs.dense(y, d)?, &shape)
            .map(CudaStorage::from_buffer)
    }
    pub(super) fn eval(
        &self,
        l: &Layout,
        rhs: Option<(&Self, &Layout)>,
        op: &'static str,
        alpha: f64,
        beta: f64,
    ) -> Result<Self> {
        self.launch(
            l,
            self.dtype(),
            l.checked_elem_count()?,
            Kernel::Eval {
                rhs,
                op,
                alpha,
                beta,
            },
        )
    }
    pub(crate) fn fold(&self, source: &Layout, positions: &Layout, len: usize) -> Result<Self> {
        if positions.dims() != source.dims() {
            return Err(Error::ShapeMismatchBinary {
                lhs: source.dims().to_vec(),
                rhs: positions.dims().to_vec(),
            });
        }
        validate_layout_for_storage(positions, len)?;
        self.launch(source, self.dtype(), len, Kernel::Fold(positions))
    }
    pub(super) fn launch(
        &self,
        l: &Layout,
        dtype: DType,
        n: usize,
        kernel: Kernel<'_>,
    ) -> Result<Self> {
        let d = self.device();
        let x = View::checked(self.len(), l)?;
        let output_len = n;
        if !matches!(self.dtype(), DType::F32 | DType::F64)
            && !matches!(kernel, Kernel::Eval { op: "copy", .. })
            && !(matches!(kernel, Kernel::Cast) && self.dtype() == DType::U8)
        {
            return Err(Error::UnsupportedDTypeForOp {
                op: "cuda_kernel",
                dtype: self.dtype(),
            });
        }
        checked_len(&Shape::from(n), dtype)?;
        let mut output = match dtype {
            DType::U8 => d.wrap(
                n.into(),
                Buffer::U8(d.stream.alloc_zeros(n).map_err(cuda_error)?),
            )?,
            DType::I64 => d.wrap(
                n.into(),
                Buffer::I64(d.stream.alloc_zeros(n).map_err(cuda_error)?),
            )?,
            _ => d.zeros(n, dtype)?,
        };
        // Fold scatters each input element into a zeroed destination.
        let n = if matches!(kernel, Kernel::Fold(_)) {
            l.checked_elem_count()?
        } else {
            n
        };
        if n == 0 {
            return Ok(Self::from_buffer(output));
        }
        let (name, blocks) = match kernel {
            Kernel::Fold(_) => ("fold", n.div_ceil(256)),
            Kernel::Select { .. } => ("select", n.div_ceil(256)),
            Kernel::Cast if self.dtype() == DType::U8 => ("mask_cast", n.div_ceil(256)),
            Kernel::Cast => ("cast", n.div_ceil(256)),
            Kernel::Eval { op, .. } => (op, n.div_ceil(256)),
            Kernel::Reduce { name, .. } => (name, n),
        };
        let f = d.kernel(
            name,
            if name == "mask_cast" {
                dtype
            } else {
                self.dtype()
            },
        )?;
        let mut launch = d.stream.launch_builder(&f);
        match &mut Arc::get_mut(&mut output.allocation)
            .expect("fresh CUDA allocation")
            .data
        {
            Buffer::U8(v) => launch.arg(v),
            Buffer::I64(v) => launch.arg(v),
            Buffer::F32(v) => launch.arg(v),
            Buffer::F64(v) => launch.arg(v),
        };
        match &self.allocation.data {
            Buffer::U8(v) => launch.arg(v),
            Buffer::I64(v) => launch.arg(v),
            Buffer::F32(v) => launch.arg(v),
            Buffer::F64(v) => launch.arg(v),
        };
        let count = n as u64;
        let y;
        let mut copied = None;
        let mut copied_mask = None;
        let mask_view;
        match &kernel {
            Kernel::Eval {
                rhs,
                op: _,
                alpha,
                beta,
            } => {
                let (other, r) = rhs.unwrap_or((self, l));
                if other.dtype() != self.dtype() || r.dims() != l.dims() {
                    return Err(Error::DeviceMismatch);
                }
                let input;
                (input, y) = other.operand(r, d, &mut copied)?;
                match input {
                    Buffer::U8(v) => launch.arg(v),
                    Buffer::I64(v) => launch.arg(v),
                    Buffer::F32(v) => launch.arg(v),
                    Buffer::F64(v) => launch.arg(v),
                };
                launch.arg(&x).arg(&y).arg(&count).arg(alpha).arg(beta);
            }
            Kernel::Select {
                rhs,
                right,
                mask,
                condition,
            } => {
                let selected;
                let mask_data;
                (selected, y) = rhs.operand(right, d, &mut copied)?;
                (mask_data, mask_view) = mask.operand(condition, d, &mut copied_mask)?;
                match selected {
                    Buffer::F32(v) => launch.arg(v),
                    Buffer::F64(v) => launch.arg(v),
                    _ => return Err(Error::DeviceMismatch),
                };
                let Buffer::U8(m) = mask_data else {
                    return Err(Error::DeviceMismatch);
                };
                launch.arg(m).arg(&x).arg(&y).arg(&mask_view).arg(&count);
            }
            Kernel::Reduce { width, inner, .. } => {
                launch.arg(&x).arg(&count).arg(width).arg(inner);
            }
            Kernel::Fold(positions) => {
                y = View::checked(output_len, positions)?;
                launch.arg(&x).arg(&y).arg(&count);
            }
            Kernel::Cast => {
                launch.arg(&x).arg(&count);
            }
        }
        let cfg = LaunchConfig {
            grid_dim: (blocks.min(65535) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: validated views bound every read. The entry point selects
        // the matching argument list and types; all operands share a stream.
        // Outputs are fresh. Fold uses atomic addition for overlapping windows.
        unsafe { launch.launch(cfg) }.map_err(cuda_error)?;
        d.count_kernel();
        Ok(Self::from_buffer(output))
    }
}

pub(super) fn scalar_value<T: WithDType>(v: T) -> Result<f64> {
    let value = &v as &dyn std::any::Any;
    value
        .downcast_ref::<f64>()
        .copied()
        .or_else(|| value.downcast_ref::<f32>().map(|&x| f64::from(x)))
        .ok_or(Error::UnsupportedDTypeForOp {
            op: "cuda_scalar",
            dtype: T::DTYPE,
        })
}
