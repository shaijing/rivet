//! Provenance of the values crossing the primal/linear boundary.
use super::{FrozenProgram, Primitive, Program, TensorSpec, ValueType, invalid};
use crate::{Result, Tensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResidualSource {
    Input(usize),
    Output(usize),
    Intermediate(usize),
    Constant(usize),
    /// Producer operation in the coefficient graph before rematerialization.
    Recomputed(usize),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidualInfo {
    pub source: ResidualSource,
    pub value_id: usize,
    pub ty: ValueType,
    pub bytes: usize,
    /// Linear instruction indices, or consumer operation indices for partial evaluation.
    pub consumers: Vec<usize>,
}

pub(super) fn bytes(spec: &TensorSpec) -> usize {
    spec.shape
        .elem_count()
        .saturating_mul(spec.dtype.size_in_bytes())
}

impl ResidualInfo {
    pub(super) fn new(p: &Program, id: usize, outputs: &[usize], consumers: Vec<usize>) -> Self {
        let n = p.inputs().len();
        let source = if id < n {
            ResidualSource::Input(id)
        } else if matches!(
            p.body.steps[id - n].op,
            Primitive::Constant(_) | Primitive::Scalar(..)
        ) {
            ResidualSource::Constant(id)
        } else if let Some(i) = outputs.iter().position(|&x| x == id) {
            ResidualSource::Output(i)
        } else {
            ResidualSource::Intermediate(id)
        };
        Self {
            source,
            value_id: id,
            ty: p.body.plan.values[id].ty.clone(),
            bytes: bytes(p.spec(id)),
            consumers,
        }
    }
}

/// A static estimate for one complete replay. Scalar arithmetic and
/// transcendental operations count as one unit per element. Current
/// recovery regions have no device-transfer primitive.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RematCost {
    pub compute_flops: u64,
    pub saved_bytes: usize,
    pub transfer_bytes: usize,
}
pub(super) fn work(p: &Program, id: usize) -> u64 {
    let s = &p.body.steps[id - p.inputs().len()];
    let count = s.spec.shape.elem_count() as u64;
    match &s.op {
        Primitive::Constant(_)
        | Primitive::Scalar(..)
        | Primitive::StopGradient
        | Primitive::Index(_)
        | Primitive::Broadcast(_)
        | Primitive::Permute(_)
        | Primitive::Cast(_)
        | Primitive::Reshape(_) => 0,
        Primitive::Matmul => {
            let k = *p
                .spec(s.args[0])
                .shape
                .dims()
                .last()
                .expect("verified contraction") as u64;
            count.saturating_mul(k).saturating_mul(2)
        }
        Primitive::Sum(..) | Primitive::Mean(..) | Primitive::Min(..) | Primitive::Max(..) => {
            p.spec(s.args[0]).shape.elem_count() as u64
        }
        _ if s.spec.dtype.is_int() => 0,
        _ => count,
    }
}

/// The saved entries follow ABI order. Recomputed entries do not occupy slots.
#[derive(Debug, Clone)]
pub struct ResidualSchema {
    specs: Vec<TensorSpec>,
    pub(super) outputs: usize,
    saved: Vec<ResidualInfo>,
    compute_flops: u64,
    recomputed: Vec<ResidualInfo>,
}
impl ResidualSchema {
    pub(super) fn new(
        p: &Program,
        outputs: usize,
        saved: Vec<ResidualInfo>,
        recomputed: Vec<ResidualInfo>,
    ) -> Self {
        let specs = saved.iter().map(|r| p.spec(r.value_id).clone()).collect();
        Self {
            specs,
            outputs,
            saved,
            compute_flops: 0,
            recomputed,
        }
    }
    pub(super) fn with_replay(mut self, p: &Program, live: &[bool]) -> Self {
        self.compute_flops = (p.inputs().len()..live.len())
            .filter(|&id| live[id])
            .map(|id| work(p, id))
            .fold(0, u64::saturating_add);
        self
    }
    pub fn cost(&self) -> RematCost {
        RematCost {
            compute_flops: self.compute_flops,
            saved_bytes: self.saved_bytes(),
            transfer_bytes: 0,
        }
    }
    pub(super) fn reorient(
        &self,
        map: &super::VerifiedLinearProgram,
        recovery: Option<&Program>,
    ) -> Self {
        let mut schema = self.clone();
        for (r, uses) in schema.saved.iter_mut().zip(map.residual_uses()) {
            r.consumers = uses
        }
        if let Some(p) = recovery {
            let uses = p
                .outputs()
                .iter()
                .zip(map.coefficient_uses())
                .filter(|(id, _)| **id >= p.inputs().len());
            for (r, (_, uses)) in schema.recomputed.iter_mut().zip(uses) {
                r.consumers = uses
            }
        }
        schema
    }
    pub fn specs(&self) -> &[TensorSpec] {
        &self.specs
    }
    pub fn saved(&self) -> &[ResidualInfo] {
        &self.saved
    }
    pub fn recomputed(&self) -> &[ResidualInfo] {
        &self.recomputed
    }
    /// Logical bytes, including forwarded arguments. Bound maps separately
    /// measure distinct backing allocations, which may be aliased or views.
    pub fn saved_bytes(&self) -> usize {
        self.saved
            .iter()
            .map(|r| r.bytes)
            .fold(0, usize::saturating_add)
    }
    /// The budget covers retained activations, excluding caller inputs and literals.
    pub fn activation_bytes(&self) -> usize {
        self.saved
            .iter()
            .filter(|r| {
                !matches!(
                    r.source,
                    ResidualSource::Input(_) | ResidualSource::Constant(_)
                )
            })
            .map(|r| r.bytes)
            .fold(0, usize::saturating_add)
    }
    pub(super) fn verify(&self, consumer: &FrozenProgram, arguments: usize) -> Result<()> {
        if consumer.inputs().len() != self.specs.len() + arguments
            || !consumer.inputs().starts_with(&self.specs)
        {
            return Err(invalid("residual signature mismatch"));
        }
        Ok(())
    }
    pub(super) fn split(&self, mut values: Vec<Tensor>) -> (Vec<Tensor>, Vec<Tensor>) {
        let residuals = values.split_off(self.outputs);
        (values, residuals)
    }
}
