//! Synchronous CPU and CUDA execution of static StableHLO modules.
//! No dependency on Rivet tensors, tracing, or kernel backends.
use ryft_pjrt::{
    Client, ClientOptions, ExecutionDeviceInputs, ExecutionInput, LoadedExecutable,
    Program as PjrtProgram, load_cpu_plugin,
    protos::{
        CompilationOptions, ComputationDeviceAssignment, DeviceAssignment,
        ExecutableCompilationOptions,
    },
};
use std::sync::LazyLock;
mod buffer;
mod signature;
pub use buffer::{BufferSpec, PjrtBuffer, PjrtDType};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PjrtDevice {
    Cpu,
    Cuda(usize),
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("PJRT: {0}")]
    Runtime(#[from] ryft_pjrt::Error),
    #[error("expected {expected} host bytes, got {actual}")]
    ByteLength { expected: usize, actual: usize },
    #[error("CUDA 13 support requires rivet-pjrt/cuda-13")]
    CudaDisabled,
    #[error("CUDA device index {0} is not addressable by PJRT")]
    InvalidDevice(usize),
    #[error("expected {expected} inputs, got {actual}")]
    Arity { expected: usize, actual: usize },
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
pub struct PjrtClient {
    client: &'static Client<'static>,
    id: usize,
    device: PjrtDevice,
}

impl PjrtClient {
    pub fn cpu() -> Result<Self> {
        let client = CPU.as_ref().map_err(Clone::clone)?;
        let id = client
            .addressable_devices()?
            .first()
            .ok_or(Error::InvalidDevice(0))?
            .id()?;
        Ok(Self {
            client,
            id,
            device: PjrtDevice::Cpu,
        })
    }

    /// Count local GPUs via the PJRT plugin. Propagate plugin initialization errors.
    pub fn cuda_device_count() -> Result<usize> {
        #[cfg(feature = "cuda-13")]
        {
            Ok(CUDA
                .as_ref()
                .map_err(Clone::clone)?
                .addressable_devices()?
                .len())
        }
        #[cfg(not(feature = "cuda-13"))]
        {
            Ok(0)
        }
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
                        client,
                        id: device.id()?,
                        device: PjrtDevice::Cuda(index),
                    });
                }
            }
            Err(Error::InvalidDevice(index))
        }
    }

    pub fn device(&self) -> PjrtDevice {
        self.device
    }
    pub fn platform_name(&self) -> Result<String> {
        Ok(self.client.platform_name()?.into_owned())
    }

    /// Compile a module and verify the actual executable signature.
    pub fn compile_stablehlo(&self, text: &str) -> Result<PjrtExecutable> {
        let module = PjrtProgram::Mlir {
            bytecode: text.as_bytes().to_vec(),
        };
        let options = CompilationOptions {
            executable_build_options: Some(ExecutableCompilationOptions {
                device_ordinal: -1,
                replica_count: 1,
                partition_count: 1,
                device_assignment: Some(DeviceAssignment {
                    replica_count: 1,
                    computation_count: 1,
                    computation_devices: vec![ComputationDeviceAssignment {
                        replica_device_ids: vec![self.id as i64],
                    }],
                }),
                ..Default::default()
            }),
            ..Default::default()
        };

        let executable = self.client.compile(&module, &options)?;
        let (inputs, outputs) = signature::read(&executable)?;
        Ok(PjrtExecutable {
            target: self.clone(),
            executable,
            inputs,
            outputs,
        })
    }
}

/// Single-device program. Inputs remain valid after execution.
pub struct PjrtExecutable {
    target: PjrtClient,
    executable: LoadedExecutable<'static>,
    inputs: Vec<BufferSpec>,
    outputs: Vec<BufferSpec>,
}
impl PjrtExecutable {
    pub fn device(&self) -> PjrtDevice {
        self.target.device()
    }
    pub fn inputs(&self) -> &[BufferSpec] {
        &self.inputs
    }
    pub fn outputs(&self) -> &[BufferSpec] {
        &self.outputs
    }

    pub fn run_buffers(&self, inputs: &[PjrtBuffer]) -> Result<Vec<PjrtBuffer>> {
        self.run_refs(inputs.iter())
    }

    /// Execute with borrowed buffers from a higher-level array container.
    pub fn run_refs<'a>(
        &self,
        inputs: impl ExactSizeIterator<Item = &'a PjrtBuffer>,
    ) -> Result<Vec<PjrtBuffer>> {
        if inputs.len() != self.inputs.len() {
            return Err(Error::Arity {
                expected: self.inputs.len(),
                actual: inputs.len(),
            });
        }
        let mut args = Vec::with_capacity(inputs.len());
        for (i, (x, s)) in inputs.zip(&self.inputs).enumerate() {
            if !x.belongs_to(&self.target) || x.spec() != s {
                return Err(Error::BufferInput(i));
            }
            args.push(ExecutionInput::from(x.inner.clone()));
        }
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
            .map(|(b, s)| self.target.wrap(b, s.clone()))
            .collect()
    }
}
