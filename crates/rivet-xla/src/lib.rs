//! Synchronous, single-device execution of static Rivet programs on OpenXLA CPU or CUDA 13.
use rivet_core::{Device, FrozenProgram, Program, Tensor, TensorSpec};
use ryft_pjrt::{
    Client, ClientOptions, ExecutionDeviceInputs, ExecutionInput, LoadedExecutable,
    Program as PjrtProgram, load_cpu_plugin,
    protos::{
        CompilationOptions, ComputationDeviceAssignment, DeviceAssignment,
        ExecutableCompilationOptions,
    },
};
use sha2::{Digest, Sha256};
use std::sync::{Arc, LazyLock};

mod buffer;
mod cache;
mod jit;
mod signature;

pub use buffer::XlaBuffer;
pub use cache::CacheInfo;
pub use jit::{Jit, JitCache, jit};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("recursive invocation of a JIT function while tracing")]
    RecursiveJit,
    #[error(transparent)]
    Tensor(#[from] rivet_core::Error),
    #[error("PJRT: {0}")]
    Pjrt(#[from] ryft_pjrt::Error),
    #[error("compiled tensor specs must be on CPU or on the selected CUDA device")]
    DeviceMismatch,
    #[error("CUDA 13 support requires rivet-xla/cuda-13 (Python feature xla-cuda-13)")]
    CudaDisabled,
    #[error("CUDA device index {0} is not addressable by PJRT")]
    InvalidDevice(usize),
    #[error("expected {expected} inputs, got {actual}")]
    Arity { expected: usize, actual: usize },
    #[error("input {0} must be a concrete tensor matching the compiled shape, dtype and device")]
    Input(usize),
    #[error("buffer input {0} must match the PJRT target, shape and dtype")]
    BufferInput(usize),
    #[error("invalid StableHLO signature: {0}")]
    Signature(&'static str),
    #[error("unexpected PJRT result: {0}")]
    Output(&'static str),
}

pub type Result<T> = std::result::Result<T, Error>;

// LoadedExecutable borrows its PJRT client. Keep one worker pool per platform
// and let compiled functions outlive the handles that created them.
static CPU: LazyLock<std::result::Result<Client<'static>, ryft_pjrt::Error>> =
    LazyLock::new(|| {
        let plugin = load_cpu_plugin()?;
        plugin.initialize()?;
        plugin.client(ClientOptions::default())
    });

#[cfg(feature = "cuda-13")]
static CUDA: LazyLock<std::result::Result<Client<'static>, ryft_pjrt::Error>> =
    LazyLock::new(|| {
        use ryft_pjrt::{GpuClientOptions, GpuMemoryAllocator};
        let plugin = match std::env::var_os("PJRT_PLUGIN_CUDA_13_LIB") {
            Some(path) => ryft_pjrt::load_plugin(std::path::Path::new(&path))?,
            None => ryft_pjrt::load_cuda_13_plugin()?,
        };
        plugin.initialize()?;
        // Leave memory available to Rivet's independent CUDA allocator.
        plugin.client(ClientOptions::GPU(GpuClientOptions {
            allocator: GpuMemoryAllocator::BFC {
                memory_fraction: 0.75,
                preallocate: false,
            },
            ..Default::default()
        }))
    });

/// A single-device target on a shared PJRT client.
#[derive(Clone)]
pub struct XlaClient {
    cache: Arc<cache::Cache<[u8; 32], LoadedExecutable<'static>>>,
    target: Target,
}

#[derive(Clone)]
struct Target {
    client: &'static Client<'static>,
    id: usize,
    device: Device,
}

impl XlaClient {
    pub fn cpu() -> Result<Self> {
        let client = CPU.as_ref().map_err(Clone::clone)?;
        let id = client
            .addressable_devices()?
            .first()
            .ok_or(Error::InvalidDevice(0))?
            .id()?;
        Ok(Self {
            cache: Arc::new(cache::Cache::new()),
            target: Target {
                client,
                id,
                device: Device::Cpu,
            },
        })
    }

    /// Select a local CUDA ordinal. Compilation uses its global PJRT device ID.
    pub fn cuda(index: usize) -> Result<Self> {
        #[cfg(not(feature = "cuda-13"))]
        {
            let _ = index;
            Err(Error::CudaDisabled)
        }
        #[cfg(feature = "cuda-13")]
        {
            let client = CUDA.as_ref().map_err(Clone::clone)?;
            for device in client.addressable_devices()? {
                if device.local_hardware_id()? == Some(index) {
                    return Ok(Self {
                        cache: Arc::new(cache::Cache::new()),
                        target: Target {
                            client,
                            id: device.id()?,
                            device: Device::Cuda(index),
                        },
                    });
                }
            }
            Err(Error::InvalidDevice(index))
        }
    }

    fn accepts(&self, spec: &TensorSpec) -> bool {
        spec.device.is_cpu() || spec.device == self.target.device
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

    /// Native compilations shared by clones of this client.
    pub fn cache_info(&self) -> CacheInfo {
        self.cache.info()
    }
    pub fn clear_cache(&self) {
        self.cache.clear()
    }

    pub fn platform_name(&self) -> Result<String> {
        Ok(self.target.client.platform_name()?.into_owned())
    }

    pub fn compile(&self, program: &Program) -> Result<XlaExecutable> {
        self.compile_frozen(&program.freeze()?)
    }

    /// Lower and compile once. Captures are embedded in the StableHLO module.
    pub fn compile_frozen(&self, program: &FrozenProgram) -> Result<XlaExecutable> {
        if program
            .inputs()
            .iter()
            .chain(program.outputs())
            .any(|s| !self.accepts(s))
        {
            return Err(Error::DeviceMismatch);
        }
        Ok(XlaExecutable {
            target: self.target.clone(),
            executable: self.compile_module(program.stablehlo_ir()?.into_bytes())?,
            inputs: program.inputs().to_vec(),
            outputs: program.outputs().cloned().collect(),
        })
    }

    /// Compile a standalone StableHLO MLIR module with static tensor arguments.
    /// Unlike a Rivet program, MLIR text has no Rivet device or container
    /// metadata. Its input and output tensors use CPU storage on either target.
    pub fn compile_stablehlo(&self, text: &str) -> Result<XlaExecutable> {
        let executable = self.compile_module(text.as_bytes().to_vec())?;
        let (inputs, outputs) = signature::read(&executable)?;
        Ok(XlaExecutable {
            target: self.target.clone(),
            executable,
            inputs,
            outputs,
        })
    }

    fn compile_module(&self, bytecode: Vec<u8>) -> Result<Arc<LoadedExecutable<'static>>> {
        // The client fixes platform, device assignment and compilation options.
        // Hash the entire module, including the payload of captured constants.
        let key = Sha256::digest(&bytecode).into();
        self.cache.get(&key, || {
            let module = PjrtProgram::Mlir { bytecode };
            let options = CompilationOptions {
                executable_build_options: Some(ExecutableCompilationOptions {
                    device_ordinal: -1,
                    replica_count: 1,
                    partition_count: 1,
                    device_assignment: Some(DeviceAssignment {
                        replica_count: 1,
                        computation_count: 1,
                        computation_devices: vec![ComputationDeviceAssignment {
                            replica_device_ids: vec![self.target.id as i64],
                        }],
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            };
            Ok(self.target.client.compile(&module, &options)?)
        })
    }
}

/// A reusable compiled executable with a fixed, flat tensor signature.
pub struct XlaExecutable {
    target: Target,
    executable: Arc<LoadedExecutable<'static>>,
    inputs: Vec<TensorSpec>,
    outputs: Vec<TensorSpec>,
}

impl XlaExecutable {
    pub fn inputs(&self) -> &[TensorSpec] {
        &self.inputs
    }
    pub fn outputs(&self) -> &[TensorSpec] {
        &self.outputs
    }

    /// Execute synchronously and return results on the declared devices.
    /// CUDA storage crosses the Rivet/PJRT boundary through host memory.
    pub fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        if inputs.len() != self.inputs.len() {
            return Err(Error::Arity {
                expected: self.inputs.len(),
                actual: inputs.len(),
            });
        }
        for (i, (x, s)) in inputs.iter().zip(&self.inputs).enumerate() {
            if x.is_tracer() || x.spec() != s {
                return Err(Error::Input(i));
            }
        }
        let buffers = inputs
            .iter()
            .map(|x| self.target.put(x))
            .collect::<Result<Vec<_>>>()?;
        self.execute(&buffers)?
            .iter()
            .zip(&self.outputs)
            .map(|(b, s)| buffer::download(&b.inner, s))
            .collect()
    }

    /// Reuse PJRT allocations directly. Only shape and dtype come from the
    /// tensor signature. Buffer placement must match the compilation target.
    pub fn run_buffers(&self, inputs: &[XlaBuffer]) -> Result<Vec<XlaBuffer>> {
        if inputs.len() != self.inputs.len() {
            return Err(Error::Arity {
                expected: self.inputs.len(),
                actual: inputs.len(),
            });
        }
        for (i, (x, s)) in inputs.iter().zip(&self.inputs).enumerate() {
            if !x.matches(&self.target) || x.spec().shape != s.shape || x.spec().dtype != s.dtype {
                return Err(Error::BufferInput(i));
            }
        }
        self.execute(inputs)
    }

    fn execute(&self, inputs: &[XlaBuffer]) -> Result<Vec<XlaBuffer>> {
        let args: Vec<_> = inputs
            .iter()
            .map(|x| ExecutionInput::from(x.inner.clone()))
            .collect();
        let execution = self.executable.execute(
            vec![ExecutionDeviceInputs::from(args.as_slice())],
            vec![],
            0,
            None,
            None,
            None,
            None,
            &[],
        )?;
        let results = execution.block_until_ready()?;
        let Ok([result]) = <[_; 1]>::try_from(results) else {
            return Err(Error::Output("expected one device result"));
        };
        if result.outputs.len() != self.outputs.len() {
            return Err(Error::Output("wrong output count"));
        }
        result
            .outputs
            .into_iter()
            .zip(&self.outputs)
            .map(|(b, s)| self.target.wrap(b, s))
            .collect()
    }
}
