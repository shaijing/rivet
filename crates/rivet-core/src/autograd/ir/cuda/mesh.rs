//! A one-dimensional mesh. Local programs see a single shard. Peer copies
//! and arithmetic stay explicit, so the ordinary AD graph can transpose
//! each collective. Distinct streams can stand in for ranks on one device.
use super::{CudaDevice, CudaProgram, CudaTensor, Program, TensorSpec};
use crate::{Device, Error, Result, Shape, Tensor, autograd::make_ir};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum Collective {
    Split(usize),
    Join(usize),
    Sum,
}
type Plans = Arc<Mutex<HashMap<(Collective, TensorSpec), CudaProgram>>>;
#[derive(Clone)]
pub struct CudaMesh {
    devices: Arc<[CudaDevice]>,
    plans: Plans,
}
#[derive(Clone)]
pub struct CudaMeshProgram {
    programs: Vec<CudaProgram>,
}
fn invalid(reason: &'static str) -> Error {
    Error::InvalidArgument {
        op: "cuda_mesh",
        reason,
    }
}
fn same(a: &CudaDevice, b: &CudaDevice) -> bool {
    Arc::ptr_eq(a.stream(), b.stream())
}
fn place(x: &CudaTensor, d: &CudaDevice) -> Result<CudaTensor> {
    if same(x.device(), d) {
        // The zero-copy rank must respect the same recording scope as copy_to.
        Ok(if crate::autograd::is_grad_enabled() {
            x.clone()
        } else {
            x.detach()
        })
    } else {
        x.copy_to(d)
    }
}
fn axis_id(dim: isize, shape: &Shape) -> Result<usize> {
    let rank = shape.rank();
    if dim < 0 {
        rank.checked_sub(dim.unsigned_abs())
    } else {
        ((dim as usize) < rank).then_some(dim as usize)
    }
    .ok_or(Error::InvalidAxis { axis: dim, rank })
}
impl CudaMesh {
    pub fn new(devices: &[CudaDevice]) -> Result<Self> {
        if devices.is_empty() {
            return Err(invalid("expected at least one rank"));
        }
        for (i, d) in devices.iter().enumerate() {
            if devices[..i].iter().any(|other| same(d, other)) {
                return Err(invalid("each rank requires a distinct device stream"));
            }
        }
        Ok(Self {
            devices: devices.into(),
            plans: Default::default(),
        })
    }
    pub fn devices(&self) -> &[CudaDevice] {
        &self.devices
    }
    pub fn compile(&self, p: &Program) -> Result<CudaMeshProgram> {
        Ok(CudaMeshProgram {
            programs: self
                .devices
                .iter()
                .map(|d| p.compile_cuda(d))
                .collect::<Result<_>>()?,
        })
    }
    pub fn replicate(&self, x: &CudaTensor) -> Result<Vec<CudaTensor>> {
        self.devices.iter().map(|d| place(x, d)).collect()
    }
    fn root(&self) -> &CudaDevice {
        &self.devices[0]
    }
    fn spec(x: &CudaTensor) -> Result<TensorSpec> {
        TensorSpec::new(x.shape(), x.dtype(), Device::Cpu)
    }
    fn plan(&self, op: Collective, spec: TensorSpec) -> Result<CudaProgram> {
        let mut cache = self
            .plans
            .lock()
            .map_err(|_| invalid("collective cache poisoned"))?;
        let key = (op, spec);
        if let Some(p) = cache.get(&key) {
            return Ok(p.clone());
        }
        let ranks = self.devices.len();
        let input_count = if matches!(op, Collective::Split(_)) {
            1
        } else {
            ranks
        };
        let p = make_ir(
            |x| {
                let ids = |rank: usize, width: usize| {
                    let begin = i64::try_from(rank * width)
                        .map_err(|_| Error::ShapeElementCountOverflow)?;
                    let end = i64::try_from((rank + 1) * width)
                        .map_err(|_| Error::ShapeElementCountOverflow)?;
                    Tensor::arange(begin, end, &Device::Cpu)
                };
                match op {
                    Collective::Split(axis) => {
                        let size = key.1.shape.dims()[axis];
                        if !size.is_multiple_of(ranks) {
                            return Err(invalid("axis length must be divisible by the mesh size"));
                        }
                        (0..ranks)
                            .map(|rank| x[0].index_select(&ids(rank, size / ranks)?, axis))
                            .collect()
                    }
                    Collective::Join(axis) => {
                        let mut shape = key.1.shape.dims().to_vec();
                        let width = shape[axis];
                        shape[axis] = width
                            .checked_mul(ranks)
                            .ok_or(Error::ShapeElementCountOverflow)?;
                        let mut result = x[0].scalar(-0.)?.broadcast_as(shape)?;
                        for (i, v) in x.iter().enumerate() {
                            result = result.index_add(&ids(i, width)?, v, axis)?;
                        }
                        Ok(vec![result])
                    }
                    Collective::Sum => {
                        let sum = x[1..].iter().try_fold(x[0].clone(), |acc, v| acc.add(v))?;
                        Ok(vec![sum])
                    }
                }
            },
            &vec![key.1.clone(); input_count],
        )?
        .compile_cuda(self.root())?;
        cache.insert(key, p.clone());
        Ok(p)
    }
    pub fn shard(&self, x: &CudaTensor, dim: isize) -> Result<Vec<CudaTensor>> {
        let axis = axis_id(dim, x.shape())?;
        let p = self.plan(Collective::Split(axis), Self::spec(x)?)?;
        p.run(&[place(x, self.root())?])?
            .iter()
            .zip(self.devices.iter())
            .map(|(v, d)| place(v, d))
            .collect()
    }
    fn combine(&self, xs: &[CudaTensor], op: Collective) -> Result<CudaTensor> {
        if xs.len() != self.devices.len() {
            return Err(invalid("expected one tensor per rank"));
        }
        for (x, d) in xs.iter().zip(self.devices.iter()) {
            if !same(x.device(), d) {
                return Err(invalid("input is on the wrong rank"));
            }
            if x.dtype() != xs[0].dtype() || x.shape() != xs[0].shape() {
                return Err(invalid("incompatible shard signatures"));
            }
        }
        let p = self.plan(op, Self::spec(&xs[0])?)?;
        let inputs = xs
            .iter()
            .map(|x| place(x, self.root()))
            .collect::<Result<Vec<_>>>()?;
        Ok(p.run(&inputs)?.remove(0))
    }
    pub fn gather(&self, xs: &[CudaTensor], dim: isize) -> Result<CudaTensor> {
        let first = xs.first().ok_or_else(|| invalid("expected shards"))?;
        self.combine(xs, Collective::Join(axis_id(dim, first.shape())?))
    }
    pub fn sum(&self, xs: &[CudaTensor]) -> Result<CudaTensor> {
        self.combine(xs, Collective::Sum)
    }
    pub fn all_reduce_sum(&self, xs: &[CudaTensor]) -> Result<Vec<CudaTensor>> {
        self.replicate(&self.sum(xs)?)
    }
    pub fn all_gather(&self, xs: &[CudaTensor], dim: isize) -> Result<Vec<CudaTensor>> {
        self.replicate(&self.gather(xs, dim)?)
    }
    pub fn reduce_scatter_sum(&self, xs: &[CudaTensor], dim: isize) -> Result<Vec<CudaTensor>> {
        self.shard(&self.sum(xs)?, dim)
    }
}
impl CudaMeshProgram {
    /// Outer dimension is mesh rank. Inner dimension uses SSA leaf order.
    pub fn run(&self, args: &[Vec<CudaTensor>]) -> Result<Vec<Vec<CudaTensor>>> {
        if args.len() != self.programs.len() {
            return Err(invalid("expected one argument list per rank"));
        }
        self.programs
            .iter()
            .zip(args)
            .map(|(p, inputs)| p.run(inputs))
            .collect()
    }
}
