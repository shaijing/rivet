//! Asynchronous, single-device execution of static Rivet programs on OpenXLA CPU or CUDA 13.

use std::sync::Arc;

use sha2::{Digest, Sha256};

use rivet_core::backend::xla::cache::CacheInfo;
use rivet_core::backend::xla::{InputViews, cache};
use rivet_core::{DType, Device, FrozenProgram, Program, Tensor, TensorSpec};
use rivet_pjrt::{PjrtClient, PjrtExecutable};

mod buffer;
mod donation;
mod jit;

pub use rivet_pjrt::{CpuPoolInfo, ffi};

pub use crate::buffer::XlaBuffer;
pub use crate::jit::{
    Jit, JitArg, JitCache, JitOptions, ParameterizedJit, StaticValue, jit, jit_with_options,
};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("recursive invocation of a JIT function while tracing")]
    RecursiveJit,
    #[error(transparent)]
    Tensor(#[from] rivet_core::Error),
    #[error(transparent)]
    Pjrt(rivet_pjrt::Error),
    #[error("expected {expected} host bytes, got {actual}")]
    ByteLength { expected: usize, actual: usize },
    #[error("compiled tensor specs must be on CPU or on the selected CUDA device")]
    DeviceMismatch,
    #[error("CUDA 13 support requires rivet-xla/cuda-13 (Python feature cuda-13)")]
    CudaDisabled,
    #[error("CUDA device index {0} is not addressable by PJRT")]
    InvalidDevice(usize),
    #[error("expected {expected} inputs, got {actual}")]
    Arity { expected: usize, actual: usize },
    #[error("input {0} must be a concrete tensor matching the compiled shape, dtype and device")]
    Input(usize),
    #[error("buffer input {0} must match the PJRT target, shape and dtype")]
    BufferInput(usize),
    #[error("buffer has already been donated")]
    Donated,
    #[error("invalid buffer donation for input {0}: {1}")]
    Donation(usize, &'static str),
    #[error("invalid StableHLO signature: {0}")]
    Signature(&'static str),
    #[error("unexpected PJRT result: {0}")]
    Output(&'static str),
}

pub type Result<T> = std::result::Result<T, Error>;

// A compiled stage can be called directly from a Rivet tracing callback.
impl From<Error> for rivet_core::Error {
    fn from(err: Error) -> Self {
        match err {
            Error::Tensor(e) => e,
            e => Self::Ir(e.to_string()),
        }
    }
}

impl From<rivet_pjrt::Error> for Error {
    fn from(e: rivet_pjrt::Error) -> Self {
        use rivet_pjrt::Error as E;
        match e {
            E::CudaDisabled => Self::CudaDisabled,
            E::InvalidDevice(i) => Self::InvalidDevice(i),
            E::Arity { expected, actual } => Self::Arity { expected, actual },
            E::BufferInput(i) => Self::BufferInput(i),
            E::Signature(msg) => Self::Signature(msg),
            E::Output(msg) => Self::Output(msg),
            E::ByteLength { expected, actual } => Self::ByteLength { expected, actual },
            E::Donation(i) => Self::Donation(i, "buffer is shared, read-only or repeated"),
            E::Runtime(_) | E::Check(_) => Self::Pjrt(e),
        }
    }
}

/// A single-device target on a shared PJRT client.
#[derive(Clone)]
pub struct XlaClient {
    cache: Arc<cache::Cache<([u8; 32], InputViews), PjrtExecutable>>,
    target: Target,
}

#[derive(Clone)]
struct Target {
    client: PjrtClient,
    device: Device,
}

impl XlaClient {
    /// Configure the process-wide CPU dispatch mode before first XLA CPU use.
    /// Defaults to asynchronous dispatch. Conflicting selections return an error.
    pub fn set_cpu_async_dispatch(enabled: bool) -> Result<()> {
        Ok(PjrtClient::set_cpu_async_dispatch(enabled)?)
    }

    /// Successful PJRT Execute submissions on this thread across all clients and devices.
    pub fn thread_execute_count() -> u64 {
        PjrtClient::thread_execute_count()
    }

    /// Shared CPU destination pool statistics.
    pub fn cpu_pool_info() -> CpuPoolInfo {
        PjrtClient::cpu_pool_info()
    }

    /// Limit idle CPU destination storage. Zero releases all cached buffers.
    pub fn set_cpu_pool_capacity(bytes: usize) {
        PjrtClient::set_cpu_pool_capacity(bytes)
    }

    pub fn cpu() -> Result<Self> {
        Ok(Self::new(rivet_core::backend::xla::cpu_client()?))
    }
    fn new(client: PjrtClient) -> Self {
        let device = client.device().into();
        Self {
            cache: Arc::new(cache::Cache::new()),
            target: Target { client, device },
        }
    }
    /// Query CUDA availability independently of the eager tensor backend.
    pub fn cuda_device_count() -> Result<usize> {
        #[cfg(feature = "cuda-13")]
        {
            Ok(PjrtClient::cuda_device_count()?)
        }
        #[cfg(not(feature = "cuda-13"))]
        {
            Ok(0)
        }
    }

    pub fn cuda(index: usize) -> Result<Self> {
        #[cfg(feature = "cuda-13")]
        {
            Ok(Self::new(rivet_core::backend::xla::cuda_client(index)?))
        }
        #[cfg(not(feature = "cuda-13"))]
        {
            let _ = index;
            Err(Error::CudaDisabled)
        }
    }
    pub fn device(&self) -> &Device {
        &self.target.device
    }

    pub fn synchronize(&self) -> Result<()> {
        Ok(self.target.client.device().synchronize()?)
    }

    /// Borrow a dense read-only CPU allocation. See
    /// [`PjrtClient::import_external_buffer`] for alignment and lifetime requirements.
    pub fn import_external_buffer<T: Send + Sync + 'static + ?Sized>(
        &self,
        owner: Arc<T>,
        bytes: impl FnOnce(&T) -> &[u8],
        dims: &[usize],
        dtype: DType,
    ) -> Result<XlaBuffer> {
        let spec = rivet_pjrt::BufferSpec {
            dims: dims.to_vec(),
            dtype: rivet_core::backend::xla::pjrt_dtype(dtype),
        };
        Ok(self
            .target
            .client
            .import_external_buffer(owner, bytes, spec)?
            .into())
    }

    /// Upload dense row-major bytes in native byte order.
    pub fn put_bytes(&self, data: &[u8], dims: &[usize], dtype: DType) -> Result<XlaBuffer> {
        self.target.put_bytes(data, dims, dtype)
    }

    fn accepts(&self, spec: &TensorSpec) -> bool {
        spec.device.is_cpu() || spec.device.same_device(&self.target.device)
    }

    /// Upload a concrete Rivet tensor once to this PJRT device.
    pub fn put(&self, x: &Tensor) -> Result<XlaBuffer> {
        if x.is_tracer() {
            return Err(Error::Input(0));
        }
        if !self.accepts(x.spec()) {
            return Err(Error::DeviceMismatch);
        }
        self.target.put(x)
    }

    /// Statistics for single-primitive calls shared across all PJRT devices.
    pub fn primitive_cache_info() -> CacheInfo {
        rivet_core::backend::xla::primitive_cache_info()
    }

    /// Clear the process-wide primitive cache without affecting JIT or view caches.
    pub fn clear_primitive_cache() {
        rivet_core::backend::xla::clear_primitive_cache()
    }

    /// Native compilations shared by clones of this client.
    pub fn cache_info(&self) -> CacheInfo {
        self.cache.info()
    }
    pub fn clear_cache(&self) {
        self.cache.clear()
    }

    /// Register a trusted native CPU handler before compilation.
    ///
    /// # Safety
    /// The callback must satisfy the process lifetime and XLA ABI requirements
    /// of [PjrtClient::register_cpu_callback].
    pub unsafe fn register_cpu_callback(
        &self,
        name: &str,
        callback: ffi::CpuCallback,
    ) -> Result<()> {
        // SAFETY: the caller guarantees the underlying PJRT contract.
        unsafe { self.target.client.register_cpu_callback(name, callback)? };
        Ok(())
    }

    /// Register a trusted native CUDA handler before compilation.
    ///
    /// # Safety
    /// The callback must satisfy the process lifetime and XLA ABI requirements
    /// of [PjrtClient::register_cuda_callback].
    pub unsafe fn register_cuda_callback(
        &self,
        name: &str,
        callback: ffi::CudaCallback,
    ) -> Result<()> {
        // SAFETY: the caller guarantees the underlying PJRT contract.
        unsafe { self.target.client.register_cuda_callback(name, callback)? };
        Ok(())
    }

    pub fn platform_name(&self) -> Result<String> {
        Ok(self.target.client.platform_name()?)
    }

    pub fn compile(&self, program: &Program) -> Result<XlaExecutable> {
        self.compile_shared(Arc::new(program.freeze()?))
    }

    /// Lower and compile once. Captures are embedded in the StableHLO module.
    pub fn compile_frozen(&self, program: &FrozenProgram) -> Result<XlaExecutable> {
        self.compile_shared(Arc::new(program.clone()))
    }

    pub(crate) fn compile_shared(&self, program: Arc<FrozenProgram>) -> Result<XlaExecutable> {
        if program
            .inputs()
            .iter()
            .chain(program.outputs())
            .any(|s| !self.accepts(s))
        {
            return Err(Error::DeviceMismatch);
        }
        let text = program.stablehlo_ir_with(rivet_core::LoweringContext::for_location(
            self.device().to_owned(),
        )?)?;
        let (module_key, executable) = self.compile_module(&text, Some(&program))?;
        Ok(XlaExecutable {
            client: self.clone(),
            executable,
            module_key,
            module: text,
            inputs: program.inputs().to_vec(),
            outputs: program.outputs().cloned().collect(),
            plan: Some(program),
        })
    }

    /// Compile a standalone StableHLO MLIR module with static tensor arguments.
    /// Unlike a Rivet program, MLIR text has no Rivet device or container
    /// metadata. Its input and output tensors use CPU storage on either target.
    pub fn compile_stablehlo(&self, text: &str) -> Result<XlaExecutable> {
        let (module_key, executable) = self.compile_module(text, None)?;
        let inputs = executable.inputs().iter().map(buffer::host_spec).collect();
        let outputs = executable.outputs().iter().map(buffer::host_spec).collect();
        Ok(XlaExecutable {
            client: self.clone(),
            module_key,
            plan: None,
            module: text.into(),
            executable,
            inputs,
            outputs,
        })
    }

    fn compile_module(
        &self,
        text: &str,
        plan: Option<&FrozenProgram>,
    ) -> Result<([u8; 32], Arc<PjrtExecutable>)> {
        // Destinations are private to PJRT. Identical exported text and
        // generated plans still share one executable and public signature.
        let key = Sha256::digest(text.as_bytes()).into();
        let executable =
            self.cache
                .get_with_reason(&(key, InputViews::default()), "module", || match plan {
                    Some(plan) => self.target.client.compile_generated(
                        text,
                        plan.outputs()
                            .map(|s| s.shape.elem_count().saturating_mul(s.dtype.size_in_bytes())),
                    ),
                    None => self.target.client.compile_stablehlo(text),
                })?;
        Ok((key, executable))
    }
}

/// A reusable compiled executable with a fixed, flat tensor signature.
pub struct XlaExecutable {
    client: XlaClient,
    module_key: [u8; 32],
    plan: Option<Arc<FrozenProgram>>,
    module: String,
    executable: Arc<PjrtExecutable>,
    inputs: Vec<TensorSpec>,
    outputs: Vec<TensorSpec>,
}

impl XlaExecutable {
    pub fn inputs(&self) -> &[TensorSpec] {
        &self.inputs
    }
    /// Whether execution checks a private scalar status before returning.
    pub fn has_runtime_checks(&self) -> bool {
        self.executable.has_runtime_checks()
    }
    pub fn outputs(&self) -> &[TensorSpec] {
        &self.outputs
    }

    /// Enqueue concrete execution. Device results may still be pending on return.
    /// With tracer inputs, replay Rivet primitives into the enclosing transform
    /// so an outer JIT can compile the entire expression as one executable.
    /// Standalone StableHLO has no Rivet plan and requires concrete inputs.
    /// Generated CPU programs lower input views alongside their consumers.
    pub fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        if inputs.len() != self.inputs.len() {
            return Err(Error::Arity {
                expected: self.inputs.len(),
                actual: inputs.len(),
            });
        }
        let mut tracing = false;
        for (i, (x, s)) in inputs.iter().zip(&self.inputs).enumerate() {
            tracing |= x.is_tracer();
            if x.spec() != s || (x.is_tracer() && self.plan.is_none()) {
                return Err(Error::Input(i));
            }
        }
        if tracing && let Some(plan) = &self.plan {
            return Ok(plan.eval(inputs)?);
        }
        self.run_concrete(inputs)
    }

    // The caller validated the signature directly or through the JIT cache.
    fn run_concrete(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        let results = match inputs {
            [a] if a.device().same_device(self.client.device())
                && let Ok(x) = a.pjrt_buffer() =>
            {
                self.executable.run_refs([x].into_iter())?
            }
            [a, b]
                if a.device().same_device(self.client.device())
                    && b.device().same_device(self.client.device())
                    && let (Ok(x), Ok(y)) = (a.pjrt_buffer(), b.pjrt_buffer()) =>
            {
                self.executable.run_refs([x, y].into_iter())?
            }
            _ if self.client.device().is_cpu()
                && let Some(plan) = &self.plan
                && let Some((views, buffers)) = InputViews::collect(inputs.iter())? =>
            {
                let key = (self.module_key, views);
                let program =
                    self.client
                        .cache
                        .get_with_reason(&key, "layout", || -> Result<_> {
                            let text = plan.stablehlo_with_views(
                                rivet_core::LoweringContext::for_location(Device::Cpu)?,
                                &key.1,
                            )?;
                            Ok(self.client.target.client.compile_generated(
                                &text,
                                plan.outputs().map(|s| {
                                    s.shape.elem_count().saturating_mul(s.dtype.size_in_bytes())
                                }),
                            )?)
                        })?;
                program.run_refs(buffers.iter().map(|b| b.as_ref()))?
            }
            _ => {
                let buffers = inputs
                    .iter()
                    .map(|x| self.client.target.input(x))
                    .collect::<Result<Vec<_>>>()?;
                self.run_temporaries(buffers)?
            }
        };
        results
            .into_iter()
            .zip(&self.outputs)
            .map(|(b, s)| {
                let tensor = Tensor::from_pjrt_buffer(b)?;
                if tensor.device() == &s.device {
                    Ok(tensor)
                } else {
                    Ok(tensor.to_device(&s.device)?)
                }
            })
            .collect()
    }

    /// Reuse PJRT allocations directly. Only shape and dtype come from the
    /// tensor signature. Buffer placement must match the compilation target.
    pub fn run_buffers(&self, inputs: &[XlaBuffer]) -> Result<Vec<XlaBuffer>> {
        let buffers = inputs
            .iter()
            .map(XlaBuffer::buffer)
            .collect::<Result<Vec<_>>>()?;
        Ok(self
            .executable
            .run_refs(buffers.into_iter())?
            .into_iter()
            .map(XlaBuffer::from)
            .collect())
    }
}
