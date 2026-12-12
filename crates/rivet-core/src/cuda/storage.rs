//! Device allocations for ordinary tensors. Layout and differentiation history
//! belong to Tensor, including when multiple views refer to one allocation.
use super::{Allocation, Buffer, CudaDevice, CudaTensor, checked_len, cuda_error, gemm};
use crate::{
    BackendOp, CpuStorage, CpuStorageRef, DType, Error, Layout, Result, Shape, WithDType,
    backend::{BackendDevice, BackendStorage},
    ops::{BinaryOp, ReduceOp, UnaryOp},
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
    fn from_buffer(t: CudaTensor) -> Self {
        debug_assert!(!t.requires_grad());
        Self {
            allocation: t.allocation,
            device: Arc::new(t.device),
        }
    }
}

// Matches View in eager.cu. All strides and offsets count elements.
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
                        include_str!("eager.cu"),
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
        let suffix = if dtype == DType::F32 { "f32" } else { "f64" };
        module
            .load_function(&format!("{name}_{suffix}"))
            .map_err(cuda_error)
    }

    #[cfg(feature = "autograd")]
    pub(crate) fn supports_derivative(&self, op: BackendOp, dtype: DType, _order: usize) -> bool {
        use BackendOp::*;
        self.supports(op, dtype)
            && matches!(
                op,
                Add | Sub
                    | Mul
                    | Div
                    | AddScalar
                    | SubScalar
                    | MulScalar
                    | DivScalar
                    | Affine
                    | Mean
                    | MeanAll
                    | MeanKeepdim
                    | BroadcastDiv
                    | BroadcastSub
                    | BroadcastMatmul
                    | Neg
                    | Square
                    | Sum
                    | SumAll
                    | SumKeepdim
                    | Narrow
                    | Fold
                    | Unfold
                    | Dot
                    | Matmul
                    | Transpose
                    | Reshape
                    | Copy
                    | CopyTo
                    | ToDevice
                    | BroadcastAs
                    | BroadcastAdd
                    | BroadcastMul
                    | Cast
            )
    }
}

impl BackendDevice for CudaDevice {
    type Storage = CudaStorage;
    fn supports(&self, op: BackendOp, dtype: DType) -> bool {
        use BackendOp::*;
        matches!(dtype, DType::F32 | DType::F64)
            && matches!(
                op,
                Add | Sub
                    | Mul
                    | Div
                    | Neg
                    | Abs
                    | Square
                    | Affine
                    | AddScalar
                    | SubScalar
                    | MulScalar
                    | DivScalar
                    | Sum
                    | SumAll
                    | SumKeepdim
                    | Mean
                    | MeanAll
                    | MeanKeepdim
                    | Narrow
                    | Fold
                    | Unfold
                    | Dot
                    | Matmul
                    | BroadcastMatmul
                    | BroadcastAs
                    | BroadcastLeft
                    | BroadcastAdd
                    | BroadcastSub
                    | BroadcastMul
                    | BroadcastDiv
                    | Transpose
                    | Permute
                    | Reshape
                    | View
                    | Contiguous
                    | ForceContiguous
                    | Squeeze
                    | Unsqueeze
                    | Copy
                    | CopyTo
                    | CopyManyTo
                    | ToDevice
                    | Cast
            )
    }
    fn synchronize(&self) -> Result<()> {
        CudaDevice::synchronize(self)
    }
    fn zeros(&self, shape: &Shape, dtype: DType) -> Result<CudaStorage> {
        self.zeros(shape, dtype).map(CudaStorage::from_buffer)
    }
    fn ones(&self, shape: &Shape, dtype: DType) -> Result<CudaStorage> {
        let base = BackendDevice::zeros(self, &Shape::from(()), dtype)?;
        base.affine(&Layout::contiguous(()).broadcast_as(shape)?, 0., 1.)
    }
    fn storage_from_vec<T: WithDType>(&self, data: Vec<T>) -> Result<CudaStorage> {
        self.upload_storage(&T::into_cpu_storage(data)?, None)
    }
    fn storage_from_slice<T: WithDType>(&self, data: &[T]) -> Result<CudaStorage> {
        self.upload_storage(&T::into_cpu_storage_iter(data.iter().copied())?, None)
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
        let packed = self.eval(l, None, 0, 0., 0.)?;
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

enum Kernel<'a> {
    Eval {
        rhs: Option<(&'a CudaStorage, &'a Layout)>,
        op: i32,
        alpha: f64,
        beta: f64,
    },
    Reduce {
        width: u64,
        inner: u64,
        mean: i32,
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
    pub(crate) fn download(&self, l: &Layout) -> Result<CpuStorage> {
        let x = self.dense(l, self.device())?;
        let data = match x.buffer() {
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
    pub(crate) fn reduce(
        &self,
        l: &Layout,
        axis: Option<usize>,
        op: ReduceOp,
        mean: bool,
    ) -> Result<Self> {
        if op != ReduceOp::Sum {
            return Err(Error::UnsupportedBackendOperation {
                op: "CUDA reduction",
            });
        }
        let (n, width, inner) = if let Some(i) = axis {
            let mut dims = l.dims().to_vec();
            let width = dims.remove(i);
            let n = Shape::from(dims).checked_elem_count()?;
            let inner = if n == 0 {
                1
            } else {
                l.dims()[i + 1..].iter().product()
            };
            (n, width, inner)
        } else {
            (1, l.checked_elem_count()?, 1)
        };
        if mean && width == 0 {
            return Err(Error::EmptyReduction {
                op: if axis.is_some() { "mean" } else { "mean_all" },
                dim: axis.unwrap_or(0),
            });
        }
        self.launch(
            l,
            self.dtype(),
            n,
            Kernel::Reduce {
                width: width as u64,
                inner: inner as u64,
                mean: mean.into(),
            },
        )
    }
    pub(crate) fn binary(&self, l: &Layout, y: &Self, r: &Layout, op: BinaryOp) -> Result<Self> {
        let code = match op {
            BinaryOp::Add => 1,
            BinaryOp::Sub => 2,
            BinaryOp::Mul => 3,
            BinaryOp::Div => 4,
            _ => return Err(Error::UnsupportedBackendOperation { op: "CUDA extrema" }),
        };
        self.eval(l, Some((y, r)), code, 0., 0.)
    }
    pub(crate) fn scalar<T: WithDType>(&self, l: &Layout, v: T, op: BinaryOp) -> Result<Self> {
        let code = match op {
            BinaryOp::Add => 8,
            BinaryOp::Sub => 9,
            BinaryOp::Mul => 10,
            BinaryOp::Div => 11,
            _ => return Err(Error::UnsupportedBackendOperation { op: "CUDA extrema" }),
        };
        let val = &v as &dyn std::any::Any;
        let alpha = val
            .downcast_ref::<f64>()
            .copied()
            .or_else(|| val.downcast_ref::<f32>().map(|&x| f64::from(x)))
            .ok_or(Error::UnsupportedDTypeForOp {
                op: "cuda_scalar",
                dtype: T::DTYPE,
            })?;
        self.eval(l, None, code, alpha, 0.)
    }
    pub(crate) fn affine(&self, l: &Layout, a: f64, b: f64) -> Result<Self> {
        self.eval(l, None, 5, a, b)
    }
    pub(crate) fn unary(&self, l: &Layout, op: UnaryOp) -> Result<Self> {
        self.eval(
            l,
            None,
            match op {
                UnaryOp::Neg => 6,
                UnaryOp::Abs => 7,
            },
            0.,
            0.,
        )
    }
    fn eval(
        &self,
        l: &Layout,
        rhs: Option<(&Self, &Layout)>,
        op: i32,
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
    fn launch(&self, l: &Layout, dtype: DType, n: usize, kernel: Kernel<'_>) -> Result<Self> {
        let d = self.device();
        let x = View::checked(self.len(), l)?;
        let output_len = n;
        let mut output = d.zeros(n, dtype)?;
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
            Kernel::Cast => ("cast", n.div_ceil(256)),
            Kernel::Eval { .. } => ("eval", n.div_ceil(256)),
            Kernel::Reduce { .. } => ("reduce", n),
        };
        let f = d.kernel(name, self.dtype())?;
        let mut launch = d.stream.launch_builder(&f);
        match &mut Arc::get_mut(&mut output.allocation)
            .expect("fresh CUDA allocation")
            .data
        {
            Buffer::F32(v) => launch.arg(v),
            Buffer::F64(v) => launch.arg(v),
        };
        match &self.allocation.data {
            Buffer::F32(v) => launch.arg(v),
            Buffer::F64(v) => launch.arg(v),
        };
        let count = n as u64;
        let y;
        let copied;
        match &kernel {
            Kernel::Eval {
                rhs,
                op,
                alpha,
                beta,
            } => {
                let (other, r) = rhs.unwrap_or((self, l));
                if other.dtype() != self.dtype()
                    || r.dims() != l.dims()
                    || !other.device.same_context(d)
                {
                    return Err(Error::DeviceMismatch);
                }
                let input = if Arc::ptr_eq(other.device.stream(), d.stream()) {
                    y = View::checked(other.len(), r)?;
                    &other.allocation.data
                } else {
                    copied = other.dense(r, d)?;
                    y = View::default();
                    copied.buffer()
                };
                match input {
                    Buffer::F32(v) => launch.arg(v),
                    Buffer::F64(v) => launch.arg(v),
                };
                launch
                    .arg(&x)
                    .arg(&y)
                    .arg(&count)
                    .arg(op)
                    .arg(alpha)
                    .arg(beta);
            }
            Kernel::Reduce { width, inner, mean } => {
                launch.arg(&x).arg(&count).arg(width).arg(inner).arg(mean);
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
