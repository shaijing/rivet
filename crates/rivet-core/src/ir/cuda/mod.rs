//! Validated SSA lowered to device-resident, shape-specialized CUDA kernels.
//! Only program constants cross the bus during compilation. Inputs, outputs
//! and temporary values of run() stay on the selected stream.
mod derivative;
mod donation;
mod emit;
mod mesh;
use super::{Primitive, Program, TensorSpec};
use crate::cuda_backend::launch;
use crate::{
    CudaDevice, CudaTensor, DType, Error, Result,
    cuda_backend::{Buffer, cuda_error, gemm},
};
use cuda_core::{DeviceBuffer, Function};
pub(super) use derivative::CudaRule;
pub use mesh::{CudaMesh, CudaMeshProgram};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

struct Schedule {
    args: Vec<usize>,
    spec: TensorSpec,
    release: Vec<usize>,
    destination: Option<usize>,
}
enum Step {
    Literal(CudaTensor),
    Gemm(gemm::Plan, Arc<gemm::Blas>),
    Empty,
    Identity,
    Launch(Function, Option<DeviceBuffer<u64>>),
}
type Derivatives = Mutex<HashMap<(usize, Option<Vec<bool>>), CudaProgram>>;
struct Execution {
    signature: super::FrozenProgram,
    schedule: Vec<Schedule>,
    returns: Vec<usize>,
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
        self.freeze(false)?.compile_cuda(device)
    }
}
impl super::FrozenProgram {
    pub fn compile_cuda(&self, device: &CudaDevice) -> Result<CudaProgram> {
        let program = self.restore()?.inline_remat()?.pruned();

        check(&program)?;
        let mut code = String::from(emit::HEADER);
        let mut tables = Vec::with_capacity(program.body.steps.len());
        for (i, s) in program.body.steps.iter().enumerate() {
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
            let ptx = launch::compile(&code, vec![])?;
            Some(
                device
                    .context()
                    .load_module_from_ptx_src(&ptx)
                    .map_err(cuda_error)?,
            )
        };
        let mut steps = Vec::with_capacity(tables.len());
        let mut blas: Option<Arc<gemm::Blas>> = None;
        for (i, (s, (table, gemm))) in program.body.steps.iter().zip(tables).enumerate() {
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
                        Some(device.upload_indices(table)?)
                    };
                    Step::Launch(f, ids)
                }
            });
        }
        let paths = program
            .body
            .outputs
            .iter()
            .map(|&root| super::compiled::dependencies(&program, root))
            .collect();
        let (schedule, returns) = schedule(&program)?;
        Ok(CudaProgram(Arc::new(Execution {
            signature: self.clone(),
            schedule,
            returns,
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
        let inputs = self.0.signature.inputs();
        if xs.len() != inputs.len() {
            return Err(Error::InvalidArgument {
                op: "cuda_run",
                reason: "incorrect input count",
            });
        }
        for (i, (x, s)) in xs.iter().zip(inputs).enumerate() {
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
        let mut slots = Vec::with_capacity(xs.len() + self.0.schedule.len());
        slots.extend(xs.iter().map(|x| Some(x.detach())));
        for (step, op) in self.0.schedule.iter().zip(&self.0.steps) {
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
            for &slot in &step.release {
                slots[slot] = None;
            }
            if let Some(slot) = step.destination {
                if slot == slots.len() {
                    slots.push(Some(value));
                } else {
                    slots[slot] = Some(value);
                }
            }
        }
        let values = self
            .0
            .returns
            .iter()
            .map(|&i| slots[i].as_ref().expect("live output").clone())
            .collect();
        self.record(xs, values)
    }

    fn launch(
        &self,
        f: &Function,
        args: &[&CudaTensor],
        table: Option<&DeviceBuffer<u64>>,
        spec: &TensorSpec,
    ) -> Result<CudaTensor> {
        let device = self.device();
        let n = spec.shape.elem_count();
        if !matches!(spec.dtype, DType::F32 | DType::F64) {
            return Err(Error::UnsupportedDTypeForOp {
                op: "cuda_run",
                dtype: spec.dtype,
            });
        }
        let out = Buffer::zeros(device, n, spec.dtype)?;
        let mut pointers = Vec::with_capacity(args.len() + 2);
        pointers.push(out.ptr());
        for tensor in args {
            pointers.push(tensor.buffer().program_ptr()?);
        }
        if let Some(t) = table {
            pointers.push(t.cu_deviceptr());
        }
        // SAFETY: the private kernel and its parameter order are generated
        // together from validated shapes and dtypes. All operands belong to
        // this stream. No user source or raw pointer is accepted. Independent
        // threads write distinct elements of a fresh buffer. Captured index
        // tables are range-checked before upload and owned by the executable.
        unsafe { launch::launch_pointers(device, f, n, &pointers) }?;
        device.wrap(spec.shape.clone(), out)
    }
}

/// P, L and its checked transpose are compiled once, independently of any
/// evaluation point. Rematerialization stores inputs instead of coefficients.
#[derive(Clone)]
pub struct CudaLinearizedProgram {
    schema: Arc<super::ResidualSchema>,
    primal: CudaProgram,
    push: CudaProgram,
    pull: CudaProgram,
    outputs: usize,
}
impl Program {
    pub fn linearize_cuda(&self, device: &CudaDevice) -> Result<CudaLinearizedProgram> {
        self.linearize_cuda_with_policy(device, super::RematPolicy::SaveAll)
    }
    pub fn linearize_cuda_with_policy(
        &self,
        device: &CudaDevice,
        policy: super::RematPolicy,
    ) -> Result<CudaLinearizedProgram> {
        let pair = self.linearize_with_policy(policy)?;
        let transpose = super::linear::transpose(pair.linear())?;
        Ok(CudaLinearizedProgram {
            schema: Arc::new(pair.residual_schema().clone()),
            primal: pair.primal().compile_cuda(device)?,
            push: pair.linear().lowered().compile_cuda(device)?,
            pull: transpose.lowered().compile_cuda(device)?,
            outputs: self.body.outputs.len(),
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
    pub fn residual_schema(&self) -> &super::ResidualSchema {
        &self.schema
    }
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
        matches!(self.capture, Capture::Replay(_)) || !self.pair.schema.recomputed().is_empty()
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

// Compile use chains to a slot schedule once. Values are read before a
// last-use slot is released and potentially rebound to the result.
fn schedule(program: &Program) -> Result<(Vec<Schedule>, Vec<usize>)> {
    let plan = program
        .function()?
        .freeze()
        .map_err(|e| Error::Compilation(e.to_string()))?;
    let slot = |id| plan.slot(id).map_err(super::staging::compilation);
    let mut steps = Vec::with_capacity(plan.steps.len());
    for op in &plan.steps {
        let [id] = op.results.as_slice() else {
            return Err(Error::Compilation(
                "CUDA expects single-result operations".into(),
            ));
        };
        steps.push(Schedule {
            args: op
                .operands
                .iter()
                .copied()
                .map(slot)
                .collect::<Result<_>>()?,
            spec: program.spec(*id).clone(),
            release: op.release.clone(),
            destination: plan.slots[*id],
        });
    }
    Ok((
        steps,
        plan.returns
            .iter()
            .copied()
            .map(slot)
            .collect::<Result<_>>()?,
    ))
}

pub(super) fn check(program: &Program) -> Result<()> {
    super::backend::lowering::check_cuda(program)
}
