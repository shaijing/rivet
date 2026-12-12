//! Validated SSA lowered to device-resident, shape-specialized CUDA kernels.
//! Only program constants cross the bus during compilation. Inputs, outputs
//! and temporary values of run() stay on the selected stream.
mod derivative;
mod donation;
mod emit;
mod mesh;
use super::{Primitive, Program, TensorSpec};
use crate::{
    CudaDevice, CudaTensor, DType, Error, Result,
    cuda_backend::{Buffer, cuda_error, gemm},
};
use cudarc::{
    driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg},
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
pub(super) use derivative::CudaRule;
pub use mesh::{CudaMesh, CudaMeshProgram};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, OnceLock},
};

enum Step {
    Literal(CudaTensor),
    Gemm(gemm::Plan, Arc<cudarc::cublas::CudaBlas>),
    Empty,
    Identity,
    Launch(CudaFunction, Option<CudaSlice<u64>>),
}
type Derivatives = Mutex<HashMap<(usize, Option<Vec<bool>>), CudaProgram>>;
struct Execution {
    program: Program,
    device: CudaDevice,
    steps: Vec<Step>,
    derivatives: Derivatives,
    paths: Vec<Vec<bool>>,
}

/// A specialized executable. SSA shapes refer to logical arrays; the device
/// and stream belong to the executable, independently of the CPU trace.
#[derive(Clone)]
pub struct CudaProgram(Arc<Execution>);

impl Program {
    pub fn compile_cuda(&self, device: &CudaDevice) -> Result<CudaProgram> {
        self.validate()?;
        let program = self.inline_remat()?.pruned();
        program.validate()?;
        let mut code = String::from(emit::HEADER);
        let mut tables = Vec::with_capacity(program.steps.len());
        for (i, s) in program.steps.iter().enumerate() {
            let gemm = if matches!(s.op, Primitive::Matmul) {
                gemm::Plan::for_operands(
                    &program.spec(s.args[0]).shape,
                    &program.spec(s.args[1]).shape,
                )
            } else {
                None
            };
            let table = if gemm.is_some()
                || matches!(s.op, Primitive::Constant(_) | Primitive::Custom(_))
            {
                Vec::new()
            } else {
                emit::kernel(&program, s, i, &mut code)?
            };
            tables.push((table, gemm));
        }
        let module = if code.len() == emit::HEADER.len() {
            None
        } else {
            static NVRTC: OnceLock<bool> = OnceLock::new();
            // SAFETY: this only probes the presence of the vendor library.
            if !*NVRTC.get_or_init(|| unsafe { cudarc::nvrtc::sys::is_culib_present() }) {
                return Err(Error::Cuda("NVRTC is unavailable".into()));
            }
            let ptx = compile_ptx_with_opts(
                code,
                CompileOptions {
                    fmad: Some(false),
                    ..Default::default()
                },
            )
            .map_err(cuda_error)?;
            Some(device.context().load_module(ptx).map_err(cuda_error)?)
        };
        let mut steps = Vec::with_capacity(tables.len());
        let mut blas: Option<Arc<cudarc::cublas::CudaBlas>> = None;
        for (i, (s, (table, gemm))) in program.steps.iter().zip(tables).enumerate() {
            if let Some(plan) = gemm {
                if blas.is_none() {
                    blas = Some(gemm::Plan::handle(device)?);
                }
                steps.push(Step::Gemm(
                    plan,
                    blas.as_ref().expect("cuBLAS handle").clone(),
                ));
                continue;
            }
            steps.push(match &s.op {
                Primitive::Constant(t) => Step::Literal(device.upload(t)?),
                Primitive::Custom(_) => Step::Identity,
                _ if s.spec.shape.elem_count() == 0 => Step::Empty,
                _ => {
                    let f = module
                        .as_ref()
                        .expect("generated kernel")
                        .load_function(&format!("rv_{i}"))
                        .map_err(cuda_error)?;
                    let ids = if table.is_empty() {
                        None
                    } else {
                        Some(device.upload_indices(&table)?)
                    };
                    Step::Launch(f, ids)
                }
            });
        }
        let paths = program
            .outputs
            .iter()
            .map(|&root| super::compiled::dependencies(&program, root))
            .collect();
        Ok(CudaProgram(Arc::new(Execution {
            program,
            device: device.clone(),
            steps,
            paths,
            derivatives: Mutex::default(),
        })))
    }
}
impl CudaProgram {
    pub fn program(&self) -> &Program {
        &self.0.program
    }
    pub fn device(&self) -> &CudaDevice {
        &self.0.device
    }
    pub fn kernel_count(&self) -> usize {
        self.0
            .steps
            .iter()
            .filter(|s| matches!(s, Step::Launch(..) | Step::Gemm(..)))
            .count()
    }
    fn check_inputs(&self, xs: &[CudaTensor]) -> Result<()> {
        let p = self.program();
        if xs.len() != p.inputs.len() {
            return Err(Error::InvalidArgument {
                op: "cuda_run",
                reason: "incorrect input count",
            });
        }
        for (i, (x, s)) in xs.iter().zip(&p.inputs).enumerate() {
            if !Arc::ptr_eq(x.device().stream(), self.device().stream()) {
                return Err(Error::Cuda(format!(
                    "input {i} is on another CUDA stream or device, use copy_to before execution"
                )));
            }
            if x.shape() != &s.shape || x.dtype() != s.dtype {
                return Err(Error::Cuda(format!(
                    "input {i} expected {:?} {}, got {:?} {}",
                    s.shape.dims(),
                    s.dtype.name(),
                    x.dims(),
                    x.dtype().name()
                )));
            }
        }
        Ok(())
    }
    pub fn run(&self, xs: &[CudaTensor]) -> Result<Vec<CudaTensor>> {
        self.check_inputs(xs)?;
        let p = self.program();
        let mut uses = p.uses.clone();
        let mut slots = Vec::with_capacity(uses.len());
        slots.extend(xs.iter().map(|x| Some(x.detach())));
        for (step, op) in p.steps.iter().zip(&self.0.steps) {
            let args = step
                .args
                .iter()
                .map(|&id| slots[id].as_ref().expect("live operand"))
                .collect::<Vec<_>>();
            let value = match op {
                Step::Literal(t) => t.clone(),
                Step::Gemm(plan, handle) => {
                    plan.run(handle, self.device(), args[0], args[1], &step.spec.shape)?
                }
                Step::Identity => args[0].clone(),
                Step::Empty => self.device().zeros(&step.spec.shape, step.spec.dtype)?,
                Step::Launch(f, map) => self.launch(f, &args, map.as_ref(), &step.spec)?,
            };
            for &arg in &step.args {
                uses[arg] -= 1;
                if uses[arg] == 0 {
                    slots[arg] = None
                }
            }
            slots.push(Some(value));
        }
        let values = p
            .outputs
            .iter()
            .map(|&i| slots[i].as_ref().expect("live output").clone())
            .collect();
        self.record(xs, values)
    }

    fn launch(
        &self,
        f: &CudaFunction,
        args: &[&CudaTensor],
        table: Option<&CudaSlice<u64>>,
        spec: &TensorSpec,
    ) -> Result<CudaTensor> {
        let device = self.device();
        let stream = device.stream();
        let n = spec.shape.elem_count();
        let mut out = match spec.dtype {
            DType::F32 => Buffer::F32(stream.alloc_zeros(n).map_err(cuda_error)?),
            DType::F64 => Buffer::F64(stream.alloc_zeros(n).map_err(cuda_error)?),
            dtype => {
                return Err(Error::UnsupportedDTypeForOp {
                    op: "cuda_run",
                    dtype,
                });
            }
        };
        let mut launch = stream.launch_builder(f);
        match &mut out {
            Buffer::U8(_) | Buffer::I64(_) => {
                return Err(Error::UnsupportedBackendOperation {
                    op: "CUDA program dtype",
                });
            }
            Buffer::F32(x) => launch.arg(x),
            Buffer::F64(x) => launch.arg(x),
        };
        for tensor in args {
            match tensor.buffer() {
                Buffer::U8(_) | Buffer::I64(_) => {
                    return Err(Error::UnsupportedBackendOperation {
                        op: "CUDA program dtype",
                    });
                }
                Buffer::F32(x) => launch.arg(x),
                Buffer::F64(x) => launch.arg(x),
            };
        }
        if let Some(t) = table {
            launch.arg(t);
        }
        let config = LaunchConfig {
            grid_dim: (n.div_ceil(256).min(65535) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: the private kernel and its parameter order are generated
        // together from validated shapes and dtypes. All operands belong to
        // this stream. No user source or raw pointer is accepted. Independent
        // threads write distinct elements of a fresh buffer. Captured index
        // tables are range-checked before upload and owned by the executable.
        unsafe { launch.launch(config) }.map_err(cuda_error)?;
        device.count_kernel();
        device.wrap(spec.shape.clone(), out)
    }
}

/// P, L and its checked transpose are compiled once, independently of any
/// evaluation point. Rematerialization stores inputs instead of coefficients.
#[derive(Clone)]
pub struct CudaLinearizedProgram {
    primal: CudaProgram,
    push: CudaProgram,
    pull: CudaProgram,
    outputs: usize,
}
impl Program {
    pub fn linearize_cuda(&self, device: &CudaDevice) -> Result<CudaLinearizedProgram> {
        let pair = self.linearize()?;
        let transpose = super::linear::transpose(pair.linear())?;
        Ok(CudaLinearizedProgram {
            primal: pair.primal().compile_cuda(device)?,
            push: pair.linear().lowered().compile_cuda(device)?,
            pull: transpose.lowered().compile_cuda(device)?,
            outputs: self.outputs.len(),
        })
    }
}
#[derive(Clone)]
enum Capture {
    Saved(Arc<[CudaTensor]>),
    Replay(Arc<[CudaTensor]>),
}
#[derive(Clone)]
pub struct CudaLinearMap {
    pair: CudaLinearizedProgram,
    capture: Capture,
    reverse: bool,
}
impl CudaLinearizedProgram {
    pub fn run(&self, xs: &[CudaTensor], remat: bool) -> Result<(Vec<CudaTensor>, CudaLinearMap)> {
        let mut outputs = self.primal.run(xs)?;
        let coefficients = outputs.split_off(self.outputs);
        let capture = if remat {
            Capture::Replay(xs.into())
        } else {
            Capture::Saved(coefficients.into())
        };
        Ok((
            outputs,
            CudaLinearMap {
                pair: self.clone(),
                capture,
                reverse: false,
            },
        ))
    }
}
impl CudaLinearMap {
    pub fn transpose(&self) -> Self {
        Self {
            reverse: !self.reverse,
            ..self.clone()
        }
    }
    pub fn rematerializes(&self) -> bool {
        matches!(self.capture, Capture::Replay(_))
    }
    pub fn captured_bytes(&self) -> usize {
        let (Capture::Replay(xs) | Capture::Saved(xs)) = &self.capture;
        xs.iter()
            .map(CudaTensor::storage_bytes)
            .fold(0, usize::saturating_add)
    }
    pub fn apply(&self, values: &[CudaTensor]) -> Result<Vec<CudaTensor>> {
        let mut args = match &self.capture {
            Capture::Replay(xs) => self.pair.primal.run(xs)?.split_off(self.pair.outputs),
            Capture::Saved(xs) => xs.to_vec(),
        };
        args.extend_from_slice(values);
        let f = if self.reverse {
            &self.pair.pull
        } else {
            &self.pair.push
        };
        f.run(&args)
    }
}
