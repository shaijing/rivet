//! Device allocations for ordinary tensors. Layout and differentiation history
//! belong to Tensor, including when multiple views refer to one allocation.
use super::launch::Params;
use super::{Allocation, Buffer, CudaDevice, CudaTensor, checked_len, cuda_error, gemm};
use crate::{
    CpuStorage, DType, Error, Layout, Result, Shape, Storage, WithDType,
    backend::{BackendDevice, BackendStorage},
    storage::validate_layout_for_storage,
};
use cuda_core::{DeviceCopy, Function, LaunchConfig};
use std::sync::Arc;

#[derive(Debug)]
pub struct CudaStorage {
    pub(super) allocation: Arc<Allocation>,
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

// Matches View in rivet-kernels. All strides and offsets count elements.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(super) struct View {
    offset: u64,
    rank: u64,
    dims: [u64; 32],
    strides: [u64; 32],
}
// SAFETY: fixed-width integers, fully initialized and no padding.
unsafe impl DeviceCopy for View {}
impl View {
    pub(super) fn checked(len: usize, l: &Layout) -> Result<Self> {
        Self::checked_with_axes(len, l, false)
    }

    pub(super) fn checked_with_axes(len: usize, l: &Layout, keep_axes: bool) -> Result<Self> {
        validate_layout_for_storage(l, len)?;
        let mut view = Self {
            offset: l.start_offset() as u64,
            ..Self::default()
        };
        if keep_axes || !l.is_contiguous() {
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

fn kernel_suffix(dtype: DType) -> &'static str {
    match dtype {
        DType::U8 => "u8",
        DType::U32 => "u32",
        DType::I16 => "i16",
        DType::I32 => "i32",
        DType::I64 => "i64",
        DType::BF16 => "bf16",
        DType::F16 => "f16",
        DType::F32 => "f32",
        DType::F64 => "f64",
    }
}

impl CudaDevice {
    pub(crate) fn upload_storage(&self, data: CpuStorage) -> Result<CudaStorage> {
        self.upload_shared(&Arc::new(Storage::Cpu(data)), None)
    }

    pub(crate) fn upload_shared(
        &self,
        data: &Arc<Storage>,
        layout: Option<&Layout>,
    ) -> Result<CudaStorage> {
        let cpu = data.cpu()?;
        if let Some(l) = layout {
            validate_layout_for_storage(l, cpu.len())?;
        }
        macro_rules! upload {
            ($($kind:ident: $ty:ty),+) => {
                match cpu.dtype() {
                    $(DType::$kind => Buffer::$kind(self.upload_view::<$ty>(data, layout)?)),+
                }
            };
        }
        let buffer = cuda_types!(upload);
        self.counters
            .upload_bytes
            .fetch_add(buffer.bytes(), std::sync::atomic::Ordering::Relaxed);
        self.wrap(buffer.len().into(), buffer)
            .map(CudaStorage::from_buffer)
    }

    pub(super) fn ones_storage(&self, shape: &Shape, dtype: DType) -> Result<CudaStorage> {
        let count = super::checked_len(shape, dtype)?;
        // SAFETY: the fill kernel writes every element before the buffer is
        // wrapped as a tensor. Empty buffers have no elements to initialize.
        let output = unsafe { Buffer::for_full_write(self, count, dtype)? };
        let n = count as u64;
        if n != 0 {
            let f = self.kernel("ones", dtype)?;
            let mut launch = Params::default();
            let out = output.ptr();
            launch.arg(&out);
            launch.arg(&n);
            // SAFETY: the dtype selects the matching kernel and n is the allocation length.
            unsafe {
                launch.launch(
                    self,
                    &f,
                    LaunchConfig {
                        grid_dim: (n.div_ceil(256).min(65535) as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    },
                )
            }?;
        }
        self.wrap(shape.clone(), output)
            .map(CudaStorage::from_buffer)
    }

    pub(super) fn kernel(&self, name: &str, dtype: DType) -> Result<Function> {
        self.state
            .modules
            .get_or_load_func(self.context(), name, kernel_suffix(dtype))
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
    Flip(u32),
    Fold(&'a Layout),
    Cast,
}

impl CudaStorage {
    pub(crate) fn len(&self) -> usize {
        self.allocation.data.len()
    }
    pub(super) fn raw(&self, shape: Shape) -> CudaTensor {
        CudaTensor {
            allocation: self.allocation.clone(),
            device: self.device.as_ref().clone(),
            shape,
            #[cfg(feature = "autograd")]
            history: None,
        }
    }
    pub(super) fn dense(&self, l: &Layout, d: &CudaDevice) -> Result<CudaTensor> {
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
    pub(super) fn operand<'a>(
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
        let data = with_buffer!(x.buffer(), |s| WithDType::into_cpu_storage(
            s.to_host_vec(&self.device.stream).map_err(cuda_error)?
        )?);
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
    pub(crate) fn vector_scalar(
        &self,
        layout: &Layout,
        rhs: Option<(&Self, &Layout)>,
        l1: bool,
    ) -> Result<Self> {
        if !matches!(self.dtype(), DType::F32 | DType::F64) {
            return Err(Error::UnsupportedDTypeForOp {
                op: "cuda_vector_scalar",
                dtype: self.dtype(),
            });
        }
        let device = self.device();
        let lhs = self.dense(layout, device)?;
        let rhs = rhs.map(|(t, l)| t.dense(l, device)).transpose()?;
        gemm::Blas::vector_scalar(device, &lhs, rhs.as_ref(), l1).map(Self::from_buffer)
    }

    pub(crate) fn affine_matmul(
        &self,
        left: &Layout,
        rhs: &Self,
        right: &Layout,
        seed: Option<(&Self, &Layout)>,
        shape: &Shape,
        (alpha, beta): (f64, f64),
    ) -> Result<Self> {
        let device = self.device();
        let len = checked_len(shape, self.dtype())?;
        let (alpha, beta) = match self.dtype() {
            DType::F32 => (f64::from(alpha as f32), f64::from(beta as f32)),
            DType::F64 => (alpha, beta),
            dtype => {
                return Err(Error::UnsupportedDTypeForOp {
                    op: "cuda_affine_matmul",
                    dtype,
                });
            }
        };
        let seed = seed.filter(|_| beta != 0.);
        if len == 0 || alpha == 0. || left.checked_elem_count()? == 0 {
            return match seed {
                Some((add, layout)) if len != 0 => {
                    let add = add.copy_to(layout, device)?;
                    add.scalar(
                        &Layout::contiguous(shape.clone()),
                        beta,
                        crate::ops::BinaryOp::Mul,
                    )
                }
                _ => BackendDevice::zeros(device, shape, self.dtype()),
            };
        }
        let plan = gemm::Plan::for_operands(left.shape(), right.shape()).ok_or(
            Error::UnsupportedBackendOperation {
                op: "cuda_affine_matmul",
            },
        )?;
        let seed = seed
            .map(|(add, layout)| add.dense(layout, device)?.copy_buffer(device))
            .transpose()?;
        let handle = gemm::Plan::handle(device)?;
        plan.run_scaled(
            &handle,
            device,
            (&self.dense(left, device)?, &rhs.dense(right, device)?),
            shape,
            seed,
            (alpha, beta),
        )
        .map(Self::from_buffer)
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
        let x = View::checked_with_axes(self.len(), l, matches!(kernel, Kernel::Flip(_)))?;
        let output_len = n;
        if !matches!(self.dtype(), DType::F32 | DType::F64)
            && !matches!(
                kernel,
                Kernel::Eval { op: "copy", .. }
                    | Kernel::Cast
                    | Kernel::Flip(_)
                    | Kernel::Select { .. }
            )
        {
            return Err(Error::UnsupportedDTypeForOp {
                op: "cuda_kernel",
                dtype: self.dtype(),
            });
        }
        let output = d.zeros(n, dtype)?;
        // Fold scatters each input element into a zeroed destination.
        let n = if matches!(kernel, Kernel::Fold(_)) {
            l.checked_elem_count()?
        } else {
            n
        };
        if n == 0 {
            return Ok(Self::from_buffer(output));
        }
        let cast_name;
        let (name, blocks) = match kernel {
            Kernel::Fold(_) => ("fold", n.div_ceil(256)),
            Kernel::Flip(_) => ("flip", n.div_ceil(256)),
            Kernel::Select { .. } => ("select", n.div_ceil(256)),
            Kernel::Cast => {
                cast_name = format!("cast_to_{}", kernel_suffix(dtype));
                (cast_name.as_str(), n.div_ceil(256))
            }
            Kernel::Eval { op, .. } => (op, n.div_ceil(256)),
            Kernel::Reduce { name, .. } => (name, n),
        };
        let f = d.kernel(name, self.dtype())?;
        let mut launch = Params::default();
        let out = output.buffer().ptr();
        let lhs = self.allocation.data.ptr();
        let rhs_ptr;
        let mask_ptr;
        launch.arg(&out).arg(&lhs);
        let count = n as u64;
        let y;
        let mut copied = None;
        let mut copied_mask = None;
        let mask_view;
        let f16c;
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
                rhs_ptr = input.ptr();
                launch.arg(&rhs_ptr);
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
                rhs_ptr = selected.ptr();
                mask_ptr = mask_data.ptr();
                launch
                    .arg(&rhs_ptr)
                    .arg(&mask_ptr)
                    .arg(&x)
                    .arg(&y)
                    .arg(&mask_view)
                    .arg(&count);
            }
            Kernel::Reduce { width, inner, .. } => {
                launch.arg(&x).arg(&count).arg(width).arg(inner);
            }
            Kernel::Fold(positions) => {
                y = View::checked(output_len, positions)?;
                launch.arg(&x).arg(&y).arg(&count);
            }
            Kernel::Flip(reverse) => {
                launch.arg(&x).arg(&count).arg(reverse);
            }
            Kernel::Cast => {
                // Match half::f16::from_f64 on hosts that use F16C.
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                {
                    f16c = u32::from(std::is_x86_feature_detected!("f16c"));
                }
                #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
                {
                    f16c = 0u32;
                }
                launch.arg(&x).arg(&count).arg(&f16c);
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
        unsafe { launch.launch(d, &f, cfg) }?;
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
