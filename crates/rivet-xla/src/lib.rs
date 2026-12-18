//! Synchronous, single-device execution of static Rivet programs on OpenXLA CPU or CUDA 13.
use rivet_core::{FrozenProgram, Program, Tensor, TensorSpec};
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

#[derive(Debug, thiserror::Error)]
pub enum Error {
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
#[derive(Clone, Copy)]
pub struct XlaClient {
    client: &'static Client<'static>,
    #[cfg(feature = "cuda-13")]
    cuda_index: Option<usize>,
    assignment: Option<usize>,
}

impl XlaClient {
    pub fn cpu() -> Result<Self> {
        Ok(Self {
            client: CPU.as_ref().map_err(Clone::clone)?,
            #[cfg(feature = "cuda-13")]
            cuda_index: None,
            assignment: None,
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
                        client,
                        cuda_index: Some(index),
                        assignment: Some(device.id()?),
                    });
                }
            }
            Err(Error::InvalidDevice(index))
        }
    }

    fn accepts(&self, spec: &TensorSpec) -> bool {
        #[cfg(feature = "cuda-13")]
        if let Some(index) = self.cuda_index {
            return spec.device.is_cpu() || spec.device == rivet_core::Device::Cuda(index);
        }
        spec.device.is_cpu()
    }

    pub fn platform_name(&self) -> Result<String> {
        Ok(self.client.platform_name()?.into_owned())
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
            client: self.client,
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
            client: self.client,
            executable,
            inputs,
            outputs,
        })
    }

    fn compile_module(&self, bytecode: Vec<u8>) -> Result<LoadedExecutable<'static>> {
        let module = PjrtProgram::Mlir { bytecode };
        let options = CompilationOptions {
            executable_build_options: Some(ExecutableCompilationOptions {
                device_ordinal: -1,
                replica_count: 1,
                partition_count: 1,
                device_assignment: self.assignment.map(|id| DeviceAssignment {
                    replica_count: 1,
                    computation_count: 1,
                    computation_devices: vec![ComputationDeviceAssignment {
                        replica_device_ids: vec![id as i64],
                    }],
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        Ok(self.client.compile(&module, &options)?)
    }
}

/// A reusable compiled executable with a fixed, flat tensor signature.
pub struct XlaExecutable {
    client: &'static Client<'static>,
    executable: LoadedExecutable<'static>,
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
        let devices = self.executable.addressable_devices()?;
        let [device] = devices.as_slice() else {
            return Err(Error::Output("expected one addressable device"));
        };
        let args = inputs
            .iter()
            .map(|x| buffer::upload(self.client, device.clone(), x).map(ExecutionInput::from))
            .collect::<Result<Vec<_>>>()?;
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
        let [result] = results.as_slice() else {
            return Err(Error::Output("expected one device result"));
        };
        if result.outputs.len() != self.outputs.len() {
            return Err(Error::Output("wrong output count"));
        }
        result
            .outputs
            .iter()
            .zip(&self.outputs)
            .map(|(b, s)| buffer::download(b, s))
            .collect()
    }
}
