//! Existing-graph queries do not create temporary identities.
use super::{Destination, Gradients, Output, execute, reject_temporary};
use crate::{DType, Error, Result, Tensor, TensorId};
use std::collections::HashMap;

/// How an explicit query treats a target disconnected from every root.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnusedGrad {
    #[default]
    Error,
    None,
    Zero,
}

/// Controls for direct gradient queries. Persistent slots are never updated.
#[derive(Default, Clone, Copy, Debug)]
pub struct GradOptions {
    pub unused: UnusedGrad,
}

fn direct(
    outputs: &[Tensor],
    seeds: &[Option<Tensor>],
    destination: Destination<'_>,
    op: &'static str,
) -> Result<HashMap<TensorId, Tensor>> {
    let roots = outputs
        .iter()
        .map(|t| {
            reject_temporary(t, op)?;
            Ok(Output::new(t))
        })
        .collect::<Result<Vec<_>>>()?;
    let seeds = seeds.iter().map(Option::as_ref).collect::<Vec<_>>();
    execute(&roots, &seeds, destination, op)
}

/// Compute derivatives of the sum of the seeded outputs, in input order.
/// Pass an empty seed slice for implicit scalar seeds. A non-scalar output
/// always needs an explicit matching seed. Repeated inputs repeat the result.
pub fn gradients(
    outputs: &[Tensor],
    inputs: &[Tensor],
    seeds: &[Option<Tensor>],
    options: GradOptions,
) -> Result<Vec<Option<Tensor>>> {
    if inputs.is_empty() {
        return Err(Error::InvalidArgument {
            op: "gradients",
            reason: "expected at least one input",
        });
    }
    let mut targets = Vec::with_capacity(inputs.len());
    for x in inputs {
        reject_temporary(x, "gradients")?;
        if !matches!(x.dtype(), DType::F32 | DType::F64) {
            return Err(Error::UnsupportedDTypeForOp {
                op: "gradients",
                dtype: x.dtype(),
            });
        }
        targets.push(x.id());
    }
    targets.sort_unstable();
    targets.dedup();
    let table = direct(outputs, seeds, Destination::Targets(&targets), "gradients")?;
    inputs
        .iter()
        .map(|input| match table.get(&input.id()) {
            Some(value) => Ok(Some(value.clone())),
            None => match options.unused {
                UnusedGrad::Error => Err(Error::InvalidArgument {
                    op: "gradients",
                    reason: "input is unused by all outputs",
                }),
                UnusedGrad::None => Ok(None),
                UnusedGrad::Zero => input.zeros_like().map(Some),
            },
        })
        .collect()
}

/// Atomically add the seeded gradients of all roots to persistent leaves.
/// Repeated outputs add their seeds. Every omitted seed requires a scalar.
pub fn backward_many(outputs: &[Tensor], seeds: &[Option<Tensor>]) -> Result<()> {
    direct(
        outputs,
        seeds,
        Destination::Slots { retain: false },
        "backward_many",
    )?;
    Ok(())
}

/// Like [backward_many], but keep all roots available for a later call.
pub fn backward_many_retain(outputs: &[Tensor], seeds: &[Option<Tensor>]) -> Result<()> {
    direct(
        outputs,
        seeds,
        Destination::Slots { retain: true },
        "backward_many",
    )?;
    Ok(())
}

impl Tensor {
    /// Return the gradients of this scalar with respect to all reachable leaves.
    pub fn gradients(&self) -> Result<Gradients> {
        self.leaf_gradients(None)
    }

    /// Apply a matching cotangent and return independent leaf gradients.
    pub fn gradients_with(&self, seed: &Tensor) -> Result<Gradients> {
        self.leaf_gradients(Some(seed))
    }

    fn leaf_gradients(&self, seed: Option<&Tensor>) -> Result<Gradients> {
        reject_temporary(self, "gradients")?;
        execute(
            &[Output::new(self)],
            &[seed],
            Destination::Leaves,
            "gradients",
        )
        .map(Gradients::from_map)
    }
}
