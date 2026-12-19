//! Asynchronous CPU and CUDA execution of static StableHLO modules.
//! No dependency on Rivet tensors, tracing, or kernel backends.

use std::{
    collections::HashMap,
    sync::{Arc, LazyLock, OnceLock},
};

use ryft_pjrt::{
    Client, ClientOptions, ExecutionDeviceInputs, ExecutionInput, LoadedExecutable,
    Program as PjrtProgram, load_cpu_plugin,
    protos::{
        CompilationOptions, ComputationDeviceAssignment, DeviceAssignment,
        ExecutableCompilationOptions,
    },
};

mod buffer;
pub mod ffi;
mod pending;
mod pool;
mod signature;

pub use crate::buffer::{BufferSpec, PjrtBuffer, PjrtDType, PjrtView, WeakPjrtView};
pub use crate::pool::{CpuPoolInfo, MIN_REUSE_BYTES};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PjrtDevice {
    Cpu,
    Cuda(usize),
}

/// Versioned ABI for Rivet-generated modules with a final scalar i32 status.
/// Zero denotes success. Other modules retain their entire physical signature.
pub const CHECKED_MODULE: &str = "module @rivet_checked_v1 {";

// Keep the physical status code, PJRT decoding and eager diagnostics
// together. Existing codes are part of the exported module ABI.
macro_rules! runtime_checks {
    ($($name:ident = $code:literal => $message:literal,)+) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
        #[repr(i32)]
        pub enum RuntimeCheck {
            $(#[error($message)] $name = $code,)+
        }

        impl RuntimeCheck {
            pub const fn message(self) -> &'static str {
                match self { $(Self::$name => $message,)+ }
            }
            fn decode(code: i32) -> Result<()> {
                match code {
                    0 => Ok(()),
                    $($code => Err(Self::$name.into()),)+
                    _ => Err(Error::Output("unknown runtime status")),
                }
            }
        }
    };
}

runtime_checks! {
    DivisionByZero = 1 => "division by zero",
    RoundingOverflow = 2 => "rounded value does not fit in the integer dtype",
    NegativeExponent = 3 => "integer bases require nonnegative exponents",
    ExponentOutOfRange = 4 => "floating bases require a signed 32-bit exponent",
    ZeroDiagonal = 5 => "triangular matrix has a zero diagonal",
    NotPositiveDefinite = 6 => "matrix is not positive definite",
    InvalidIndex = 7 => "index out of bounds",
    SingularPivot = 8 => "matrix has a zero pivot",
    InvalidScale = 9 => "scales must be finite and positive",
    InvalidZeroPoint = 10 => "zero points must be in [0, 255]",
    NonfiniteQuantization = 11 => "input must be finite",
    InvalidWeight = 12 => "weights must be finite and nonnegative",
    InsufficientWeight = 13 => "not enough positive weights",
    InvalidClass = 14 => "one_hot label is outside the class range",
    NegativeLength = 15 => "length must be a nonnegative index",
    ExcessLength = 16 => "max_len is shorter than a sequence",
    InvalidBins = 17 => "dense result exceeds max_bins; use unique_with_counts for sparse labels",
    InvalidEdges = 18 => "bin edges must be distinct at float64 precision",
    LoopLimit = 20 => "loop exceeded max_steps",
    DynamicShape = 19 => "data-dependent output shape mismatch",
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Check(#[from] RuntimeCheck),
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
    #[error("input {0} must be writable and free of aliases and weak observers for donation")]
    Donation(usize),
    #[error("invalid StableHLO signature: {0}")]
    Signature(&'static str),
    #[error("unexpected PJRT result: {0}")]
    Output(&'static str),
}

pub type Result<T> = std::result::Result<T, Error>;

// LoadedExecutable borrows its PJRT client. Keep one worker pool per platform
// and let compiled functions outlive the handles that created them.
static CPU_ASYNC: OnceLock<bool> = OnceLock::new();
static CPU: LazyLock<std::result::Result<Client<'static>, ryft_pjrt::Error>> =
    LazyLock::new(|| {
        let plugin = load_cpu_plugin()?;
        plugin.initialize()?;
        // The CPU C plugin defaults to four logical devices, which also
        // raises the minimum worker pool size. We only use one CPU device.
        let mut options = HashMap::from([("cpu_device_count".to_owned(), 1_i64.into())]);
        if !*CPU_ASYNC.get_or_init(|| true) {
            options.insert("asynchronous".to_owned(), false.into());
        }
        plugin.client(ClientOptions::Other(options))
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

thread_local! {
    static EXECUTES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

impl PjrtClient {
    /// Successful PJRT Execute submissions by the calling thread across all devices.
    pub fn thread_execute_count() -> u64 {
        EXECUTES.get()
    }

    /// Select CPU dispatch before first CPU use. The process-wide choice is
    /// immutable. Repeating the same choice is allowed. Defaults to async.
    pub fn set_cpu_async_dispatch(enabled: bool) -> Result<()> {
        if *CPU_ASYNC.get_or_init(|| enabled) != enabled {
            return Err(ryft_pjrt::Error::failed_precondition(
                "CPU dispatch mode is already fixed. Set it before first XLA CPU use",
            )
            .into());
        }
        Ok(())
    }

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
        let checked = text.trim_start().starts_with(CHECKED_MODULE);
        if checked
            && !outputs
                .last()
                .is_some_and(|s| s.dtype == PjrtDType::I32 && s.dims.is_empty())
        {
            return Err(Error::Signature("expected final scalar i32 runtime status"));
        }
        Ok(PjrtExecutable {
            checked,
            target: self.clone(),
            executable,
            destinations: vec![],
            inputs,
            outputs: outputs.into(),
        })
    }
}

/// Single-device program. Dispatch is asynchronous unless the program
/// declares a private status output or has no physical results.
pub struct PjrtExecutable {
    target: PjrtClient,
    executable: LoadedExecutable<'static>,
    inputs: Vec<BufferSpec>,
    outputs: Arc<[BufferSpec]>,
    destinations: Vec<usize>,
    checked: bool,
}
impl PjrtExecutable {
    pub fn device(&self) -> PjrtDevice {
        self.target.device()
    }
    pub fn inputs(&self) -> &[BufferSpec] {
        &self.inputs
    }
    /// Public results, excluding the optional trailing runtime status.
    pub fn outputs(&self) -> &[BufferSpec] {
        &self.outputs[..self.outputs.len() - usize::from(self.checked)]
    }
    /// Whether a single status readback is required per dispatch.
    pub fn has_runtime_checks(&self) -> bool {
        self.checked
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
        let mut args = Vec::with_capacity(inputs.len() + self.destinations.len());
        for (i, (x, s)) in inputs.zip(&self.inputs).enumerate() {
            if !x.belongs_to(&self.target) || x.spec() != s {
                return Err(Error::BufferInput(i));
            }
            x.mark_submitted();
            args.push(ExecutionInput::from(x.inner().clone()));
        }
        self.dispatch(args)
    }

    /// Transfer ownership of selected, unique buffers to PJRT. The compiled
    /// module must declare matching input/output aliases to enable reuse.
    pub fn run_buffers_donating(
        &self,
        mut inputs: Vec<PjrtBuffer>,
        donate_argnums: &[usize],
    ) -> Result<Vec<PjrtBuffer>> {
        if inputs.len() != self.inputs.len() {
            return Err(Error::Arity {
                expected: self.inputs.len(),
                actual: inputs.len(),
            });
        }
        let mut flags = vec![false; inputs.len()];
        for &i in donate_argnums {
            if i >= inputs.len() || flags[i] || !inputs[i].validate_donation() {
                return Err(Error::Donation(i));
            }
            flags[i] = true;
        }
        let mut args = Vec::with_capacity(inputs.len() + self.destinations.len());
        for (i, (x, donatable)) in inputs.into_iter().zip(flags).enumerate() {
            if !x.belongs_to(&self.target) || x.spec() != &self.inputs[i] {
                return Err(Error::BufferInput(i));
            }
            x.mark_submitted();
            args.push(ExecutionInput {
                buffer: x.into_inner(),
                donatable,
            });
        }
        let outputs = self.dispatch(args)?;
        if self.device() == PjrtDevice::Cpu {
            pool::record_donations(donate_argnums.len());
        }
        Ok(outputs)
    }

    fn dispatch(&self, mut args: Vec<ExecutionInput<'static>>) -> Result<Vec<PjrtBuffer>> {
        for &i in &self.destinations {
            args.push(self.target.destination(&self.outputs[i])?);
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
        EXECUTES.set(EXECUTES.get().wrapping_add(1));
        let (results, fence) = execution.into_parts();
        self.device().track(&fence);
        if self.outputs.is_empty() {
            fence.block_until_ready()?;
        }
        let Ok([result]) = <[_; 1]>::try_from(results) else {
            return Err(Error::Output("expected one device result"));
        };
        if result.outputs.len() != self.outputs.len() {
            return Err(Error::Output("wrong output count"));
        }
        let mut buffers = result
            .outputs
            .into_iter()
            .enumerate()
            .map(|(i, b)| {
                let metadata = buffer::Metadata::Output(Arc::clone(&self.outputs), i);
                let mut output = self.target.wrap(b, metadata, fence.clone())?;
                output.recyclable = self.destinations.binary_search(&i).is_ok();
                Ok(output)
            })
            .collect::<Result<Vec<_>>>()?;
        if self.checked {
            let status = buffers
                .pop()
                .ok_or(Error::Output("missing runtime status"))?;
            let bytes = status.to_bytes()?;
            RuntimeCheck::decode(i32::from_ne_bytes(
                bytes
                    .try_into()
                    .map_err(|_| Error::Output("invalid runtime status"))?,
            ))?;
        }
        Ok(buffers)
    }
}

#[cfg(test)]
mod tests {
    use ryft_pjrt::ExecutionFence;

    use crate::*;

    #[test]
    fn cpu_client_uses_one_logical_device() -> Result<()> {
        let cpu = PjrtClient::cpu()?;
        assert_eq!(cpu.client.addressable_devices()?.len(), 1);
        Ok(())
    }

    #[test]
    fn dispatch_returns_before_a_control_dependency_is_released() -> Result<()> {
        use std::{
            sync::{Arc, mpsc},
            time::Duration,
        };
        let client = PjrtClient::cpu()?;
        let exe = client.compile_stablehlo(
            r#"module {
            func.func @main(%x: tensor<65536xi32>) -> tensor<65536xi32> {
                %y = stablehlo.add %x, %x : tensor<65536xi32>
                return %y : tensor<65536xi32>
            }
        }"#,
        )?;
        let spec = exe.inputs()[0].clone();
        let x = client.put_bytes(&1i32.to_ne_bytes().repeat(65536), spec.clone())?;
        let (buffer, release) = Arc::try_unwrap(x.into_inner())
            .ok()
            .unwrap()
            .donate_with_control_dependency()?;
        let fence = ExecutionFence::new(vec![buffer.ready()?]);
        let x = client.wrap(buffer, buffer::Metadata::Owned(spec.clone()), fence)?;
        assert!(!x.is_ready()?);
        let (tx, rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            // Drop an unfinished output and release the input handle. The
            // device queue should keep only fences while PJRT owns the work.
            let input = Arc::downgrade(x.inner());
            let discarded = exe.run_buffers(std::slice::from_ref(&x)).unwrap();
            let output = Arc::downgrade(discarded[0].inner());
            drop(discarded);
            let kept = exe.run_buffers(&[x]);
            tx.send((kept, input, output)).unwrap();
        });
        let result = rx.recv_timeout(Duration::from_secs(5));
        let pending = result.as_ref().is_ok_and(|(kept, input, output)| {
            input.upgrade().is_none()
                && output.upgrade().is_none()
                && kept.as_ref().is_ok_and(|ys| !ys[0].is_ready().unwrap())
        });
        release(None);
        worker.join().unwrap();
        let ys = result.expect("launch blocked on its input").0?;
        assert!(pending);
        client.device().synchronize()?;
        assert!(ys[0].is_ready()?);
        assert_eq!(ys[0].to_bytes()?, 2i32.to_ne_bytes().repeat(65536));

        // A failed pending buffer must report the same error to every
        // observer. A device barrier retires that failure exactly once.
        let raw = Arc::try_unwrap(ys.into_iter().next().unwrap().into_inner())
            .ok()
            .unwrap();
        let (failed, release) = raw.donate_with_control_dependency()?;
        let fence = ExecutionFence::new(vec![failed.ready()?]);
        client.device().track(&fence);
        let failed = client.wrap(failed, buffer::Metadata::Owned(spec), fence)?;
        release(Some(ryft_pjrt::Error::aborted("injected failure")));
        assert!(failed.block_until_ready().is_err());
        assert!(failed.to_bytes().is_err());
        assert!(client.device().synchronize().is_err());
        client.device().synchronize()?;
        Ok(())
    }

    #[test]
    fn donation_reuses_an_aliased_allocation() -> Result<()> {
        let mut clients = vec![PjrtClient::cpu()?];
        if PjrtClient::cuda_device_count()? > 0 {
            clients.push(PjrtClient::cuda(0)?);
        }
        for client in clients {
            let exe = client.compile_stablehlo(r#"module {
                func.func @main(%x: tensor<1024xi32> {tf.aliasing_output = 0 : i32}) -> tensor<1024xi32> {
                    %y = stablehlo.add %x, %x : tensor<1024xi32>
                    return %y : tensor<1024xi32>
                }
            }"#)?;
            let x = client.put_bytes(&3i32.to_ne_bytes().repeat(1024), exe.inputs()[0].clone())?;
            assert!(matches!(
                exe.run_buffers_donating(vec![x.clone()], &[0]),
                Err(Error::Donation(0))
            ));
            x.block_until_ready()?;
            // SAFETY: compare synchronized device addresses only, never dereference.
            let address = unsafe { x.inner().unsafe_pointer()? };
            let ys = exe.run_buffers_donating(vec![x], &[0])?;
            ys[0].block_until_ready()?;
            // SAFETY: the output is ready and remains alive during the query.
            assert_eq!(unsafe { ys[0].inner().unsafe_pointer()? }, address);
            assert_eq!(ys[0].to_bytes()?, 6i32.to_ne_bytes().repeat(1024));
        }
        Ok(())
    }
}
