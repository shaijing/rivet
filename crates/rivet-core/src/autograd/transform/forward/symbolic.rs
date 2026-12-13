//! Sparse tangent and cotangent sweeps. A zero is typed by its slot,
//! so neither a zero buffer nor a fabricated floating dtype is necessary.
use super::{Linearization, SKIP, TransformError, autograd, build, core_error, mode, plan};
use crate::{DType, Error, Result, Tensor};

#[derive(Clone, Debug)]
pub enum Tangent {
    /// A concrete direction, including numerically zero arrays.
    Value(Tensor),
    /// The additive identity in a floating-point vector space.
    Zero,
    /// Integer data, indices and masks have no floating tangent space.
    NoTangent,
    /// No path from this argument to any traced output. Reusable as zero.
    Unused,
}

impl Tangent {
    pub(crate) fn validate(
        &self,
        op: &'static str,
        dtype: DType,
        position: usize,
    ) -> Result<Option<&Tensor>> {
        match (dtype.is_int(), self) {
            (false, Self::Value(x)) => Ok(Some(x)),
            (false, Self::Zero | Self::Unused) | (true, Self::NoTangent) => Ok(None),
            _ => Err(Error::Autograd(autograd::AutogradError {
                kind: autograd::AutogradErrorKind::SeedMismatch,
                op,
                dtype,
                reason: format!(
                    "slot {position} with dtype {} requires {}",
                    dtype.name(),
                    if dtype.is_int() {
                        "NoTangent"
                    } else {
                        "a tensor or a floating zero tangent"
                    }
                )
                .into(),
            })),
        }
    }
}

/// A fixed linearization retaining the positions of nondifferentiable inputs.
pub struct SymbolicLinearization {
    linear: Linearization,
    inputs: Vec<DType>,
    connected: Vec<bool>,
}

pub fn try_linearize_symbolic_many<F, E>(
    f: F,
    inputs: &[Tensor],
) -> std::result::Result<(Vec<Tensor>, SymbolicLinearization), TransformError<E>>
where
    F: FnOnce(&[Tensor]) -> std::result::Result<Vec<Tensor>, E>,
{
    let (values, linear) = build::<true, _, _>(f, inputs)?;
    let mut connected = vec![false; linear.inputs.len()];
    for step in &linear.plan.steps {
        if step.requested {
            let i = linear
                .inputs
                .binary_search_by_key(&step.node.id, |t| t.id)
                .expect("planned target");
            connected[i] = true;
        }
    }
    let inputs = inputs.iter().map(Tensor::dtype).collect();
    Ok((
        values,
        SymbolicLinearization {
            linear,
            inputs,
            connected,
        },
    ))
}

/// Trace floating and integer data together, without creating integer leaves.
pub fn linearize_symbolic_many<F>(
    f: F,
    inputs: &[Tensor],
) -> Result<(Vec<Tensor>, SymbolicLinearization)>
where
    F: FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
{
    try_linearize_symbolic_many(f, inputs).map_err(core_error)
}

pub fn jvp_symbolic_many<F>(
    f: F,
    inputs: &[Tensor],
    directions: &[Tangent],
) -> Result<(Vec<Tensor>, Vec<Tangent>)>
where
    F: FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
{
    let (values, plan) = linearize_symbolic_many(f, inputs)?;
    Ok((values, plan.apply(directions)?))
}

impl SymbolicLinearization {
    pub fn apply(&self, directions: &[Tangent]) -> Result<Vec<Tangent>> {
        if directions.len() != self.inputs.len() {
            return Err(Error::InvalidArgument {
                op: "jvp_symbolic",
                reason: "expected one direction per input",
            });
        }
        let mut active = Vec::with_capacity(self.linear.inputs.len());
        for (i, (&dtype, d)) in self.inputs.iter().zip(directions).enumerate() {
            let value = d.validate("jvp_symbolic", dtype, i)?;
            if !dtype.is_int() {
                active.push(value);
            }
        }
        self.linear.sweep_with(
            active.len(),
            |i| active[i],
            None,
            |output, value| {
                Ok(if output.dtype.is_int() {
                    Tangent::NoTangent
                } else {
                    value.map_or(Tangent::Zero, Tangent::Value)
                })
            },
        )
    }

    /// Skip entire inactive output branches, including their callbacks.
    pub fn transpose(&self, seeds: &[Tangent]) -> Result<Vec<Tangent>> {
        const OP: &str = "transpose_symbolic";
        let l = &self.linear;
        let active = mode::active();
        if !active.contains_id(l.parent) {
            return Err(autograd::higher_order(OP, l.diagnostic_dtype()));
        }
        if seeds.len() != l.outputs.len() {
            return Err(Error::InvalidArgument {
                op: OP,
                reason: "expected one cotangent per output",
            });
        }
        let _precision = autograd::AutocastGuard::new(None);
        let _reverse = mode::reverse(OP, l.diagnostic_dtype(), active.id)?;
        let _record = mode::GradModeGuard::new(!active.id.is_eager());
        let mut live = Vec::new();
        for (i, (seed, output)) in seeds.iter().zip(&l.outputs).enumerate() {
            if let Some(value) = seed.validate(OP, output.dtype, i)? {
                live.push((i, value));
            }
        }
        let mut table = if live.is_empty() {
            Default::default()
        } else if live.len() == seeds.len() {
            autograd::engine::traverse(&l.plan, &l.outputs, |i| Some(live[i].1), OP, false)?
        } else {
            // Reuse graph nodes and residuals. Recompute just the slot
            // schedule for the selected roots so parallel readiness counts
            // exclude every edge that cannot receive a contribution.
            let outputs = live
                .iter()
                .map(|&(i, _)| {
                    let o = &l.outputs[i];
                    let slot = l.plan.roots[i];
                    autograd::Output {
                        root: (slot != SKIP).then(|| l.plan.steps[slot].node.clone()),
                        parent: o.parent,
                        shape: o.shape.clone(),
                        dtype: o.dtype,
                        device: o.device.clone(),
                    }
                })
                .collect::<Vec<_>>();
            let ids = l.inputs.iter().map(|t| t.id).collect::<Vec<_>>();
            let plan = plan::build(&outputs, autograd::Destination::Transform(&ids), |node| {
                node.as_ref()
            });
            autograd::engine::traverse(&plan, &outputs, |i| Some(live[i].1), OP, false)?
        };
        let mut vars = l.inputs.iter().zip(&self.connected);
        Ok(self
            .inputs
            .iter()
            .map(|dtype| {
                if dtype.is_int() {
                    return Tangent::NoTangent;
                }
                let (target, connected) = vars.next().expect("floating input");
                if !connected {
                    return Tangent::Unused;
                }
                table
                    .remove(&target.id)
                    .map_or(Tangent::Zero, Tangent::Value)
            })
            .collect())
    }
}
