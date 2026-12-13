//! Single-result regions. Only the selected program runs for a scalar
//! selector. A mapped selector selects among whole arrays of lane results.
use super::{Expr, Primitive, Program, TensorSpec};
use crate::{DType, Error, Result, Tensor, autograd::VmapRandomness};
use std::sync::Arc;

fn invalid(reason: &'static str) -> Error {
    Error::InvalidArgument {
        op: "switch",
        reason,
    }
}

/// Resolve a concrete scalar. Cond orders its arms true, false. Switch
/// clamps integral coordinates into range, including negative coordinates.
pub fn branch_index(selector: &Tensor, count: usize, conditional: bool) -> Result<usize> {
    if selector.rank() != 0 {
        return Err(invalid("expected a scalar selector"));
    }
    if count == 0 || conditional && count != 2 {
        return Err(invalid("wrong number of branches"));
    }
    choose(
        selector.detach().to_dtype(DType::F64)?.to_scalar::<f64>()?,
        count,
        conditional,
    )
}
fn choose(x: f64, count: usize, conditional: bool) -> Result<usize> {
    if conditional {
        return Ok(usize::from(x == 0.));
    }
    if !x.is_finite() || x.fract() != 0. {
        return Err(invalid("switch requires a finite integer index"));
    }
    Ok((x as usize).min(count - 1))
}

#[derive(Clone, Debug)]
pub struct Branch {
    pub(super) arms: Arc<[Program]>,
    pub(super) conditional: bool,
    pub(super) rank: usize,
}
impl Branch {
    pub fn branches(&self) -> &[Program] {
        &self.arms
    }
    pub fn name(&self) -> &'static str {
        if self.conditional { "cond" } else { "switch" }
    }
    pub(super) fn key(&self) -> (usize, usize) {
        (self.arms.as_ptr().addr(), self.rank)
    }
    pub(super) fn arity(&self) -> usize {
        1 + self.arms[0].body.inputs.len()
    }
    pub(super) fn new(conditional: bool, arms: &[Program]) -> Result<Self> {
        let first = arms
            .first()
            .ok_or_else(|| invalid("expected at least one branch"))?;
        if first.body.inputs.is_empty()
            || first.body.outputs.len() != 1
            || conditional && arms.len() != 2
        {
            return Err(invalid(
                "expected a nonempty operand list and one result per branch",
            ));
        }
        for p in arms {
            p.validate()?;
            if p.body.inputs != first.body.inputs || p.output_specs() != first.output_specs() {
                return Err(invalid("branch signatures differ"));
            }
        }
        Ok(Self {
            arms: arms.into(),
            conditional,
            rank: 0,
        })
    }
    pub(super) fn derive(&self, arms: Vec<Program>) -> Result<Self> {
        let mut region = Self::new(self.conditional, &arms)?;
        region.rank = self.rank;
        Ok(region)
    }
    pub(super) fn infer(&self, values: &[&TensorSpec]) -> Result<TensorSpec> {
        let p = &self.arms[0];
        if values.len() != self.arity() || !values[1..].iter().copied().eq(&p.body.inputs) {
            return Err(invalid("branch operands differ from region inputs"));
        }
        let output = p.spec(p.body.outputs[0]);
        if values[0].shape.rank() != self.rank
            || output.shape.dims().get(..self.rank) != Some(values[0].shape.dims())
        {
            return Err(invalid(
                "selector shape does not match the logical batch axes",
            ));
        }
        Ok(output.clone())
    }
    pub(super) fn execute(&self, args: &[&Tensor]) -> Result<Tensor> {
        let specs = args.iter().map(|t| TensorSpec::of(t)).collect::<Vec<_>>();
        let output = self.infer(&specs.iter().collect::<Vec<_>>())?;
        let inputs = args[1..].iter().map(|&x| x.clone()).collect::<Vec<_>>();
        let run = |i: usize| Ok::<_, Error>(self.arms[i].run(&inputs)?.remove(0));
        select(args[0], self.arms.len(), self.conditional, &output, run)
    }
    pub(super) fn batched(&self, size: usize, policy: VmapRandomness) -> Result<Self> {
        let mut region = self.derive(
            self.arms
                .iter()
                .map(|p| p.vmap_with_randomness(size, &[Some(0)], &[Some(0)], policy))
                .collect::<Result<_>>()?,
        )?;
        region.rank += 1;
        Ok(region)
    }
    pub(super) fn partial(&self, pos: usize, reverse: bool) -> Result<Self> {
        let arms = self
            .arms
            .iter()
            .map(|p| {
                let q = if reverse {
                    p.vjp()?
                } else {
                    let mut active = vec![false; p.body.inputs.len()];
                    active[pos] = true;
                    p.jvp_active(&active)?
                };
                Ok(q.pruned_outputs(&[q.outputs()[if reverse { pos } else { 1 }]]))
            })
            .collect::<Result<_>>()?;
        self.derive(arms)
    }
}

impl Expr {
    pub fn switch(&self, branches: &[Program], operands: &[Expr]) -> Result<Expr> {
        self.region(Branch::new(false, branches)?, operands)
    }
    pub fn cond(&self, on_true: &Program, on_false: &Program, operands: &[Expr]) -> Result<Expr> {
        self.region(
            Branch::new(true, &[on_true.clone(), on_false.clone()])?,
            operands,
        )
    }
    fn region(&self, region: Branch, operands: &[Expr]) -> Result<Expr> {
        self.bind(
            Primitive::Branch(region),
            &std::iter::once(self).chain(operands).collect::<Vec<_>>(),
        )
    }
}

/// Execute only the chosen eager callback. The predicate has no tangent.
pub fn cond<T>(
    pred: &Tensor,
    on_true: impl FnOnce() -> Result<T>,
    on_false: impl FnOnce() -> Result<T>,
) -> Result<T> {
    if branch_index(pred, 2, true)? == 0 {
        on_true()
    } else {
        on_false()
    }
}

/// Execute one eager branch, clamping the integral selector to the valid range.
pub fn switch<T, F: FnOnce() -> Result<T>>(index: &Tensor, branches: Vec<F>) -> Result<T> {
    let i = branch_index(index, branches.len(), false)?;
    branches.into_iter().nth(i).expect("clipped branch")()
}

pub(super) fn select(
    selector: &Tensor,
    count: usize,
    conditional: bool,
    output: &TensorSpec,
    run: impl Fn(usize) -> Result<Tensor>,
) -> Result<Tensor> {
    if selector.rank() == 0 {
        return run(branch_index(selector, count, conditional)?);
    }
    let ids = selector
        .detach()
        .to_dtype(DType::F64)?
        .to_vec::<f64>()?
        .into_iter()
        .map(|x| choose(x, count, conditional))
        .collect::<Result<Vec<_>>>()?;
    let mut shape = selector.dims().to_vec();
    shape.resize(output.shape.rank(), 1);
    let mut result = run(0)?;
    for i in 1..count {
        let mask = Tensor::from_vec(
            ids.iter().map(|&j| u8::from(i == j)).collect::<Vec<_>>(),
            shape.as_slice(),
            &output.device,
        )?;
        result = mask
            .broadcast_as(&output.shape)?
            .where_cond(&run(i)?, &result)?;
    }
    Ok(result)
}
