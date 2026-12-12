//! Existing-graph queries do not create temporary identities.
use super::{Destination, Gradients, Output, execute, graph::Node, mode, reject_temporary};
use crate::{DType, Error, Result, Tensor, TensorId};
use std::{cell::RefCell, collections::HashMap, sync::Arc};

// Only the current rule may restore its own saved inputs and output.
// A nested transform, even on the same thread, still projects its own
// nodes normally. No original node holds a pointer to the derivative.
thread_local! {
    static CURRENT: RefCell<Option<Arc<Node>>> = const { RefCell::new(None) };
}

pub(super) fn project(node: &Arc<Node>) -> impl Drop {
    std::mem::DropGuard::new(CURRENT.replace(Some(node.clone())), |old| CURRENT.set(old))
}

impl Node {
    pub(super) fn in_query(&self) -> bool {
        CURRENT.with_borrow(|n| n.as_deref().is_some_and(|n| std::ptr::eq(n, self)))
    }

    pub(super) fn project_operand(&self, input: &Option<Arc<Node>>) -> Option<Arc<Node>> {
        if self.in_query() {
            input.clone()
        } else {
            Self::project(input, &self.layer.outer)
        }
    }

    pub(super) fn project_result(&self) -> Option<Arc<Node>> {
        if self.in_query() {
            CURRENT.with_borrow(Clone::clone)
        } else {
            self.outer.clone()
        }
    }
}

pub(super) fn unsupported(op: &'static str, dtype: DType) -> Error {
    Error::Autograd(super::AutogradError {
        kind: super::AutogradErrorKind::HigherOrderUnsupported,
        op: "gradients",
        dtype,
        reason: format!("cannot reconstruct {op} dependencies from an existing record").into(),
    })
}

fn validate(t: &Tensor, create_graph: bool, op: &'static str) -> Result<()> {
    if !create_graph {
        return reject_temporary(t, op);
    }
    if t.history()
        .is_some_and(|n| !mode::active().contains(&n.layer))
    {
        return Err(super::higher_order(op, t.dtype()));
    }
    Ok(())
}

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
            validate(t, matches!(destination, Destination::Recorded(_)), op)?;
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
    query(outputs, inputs, seeds, options, false)
}

/// Like [gradients], but retain differentiable dependencies of the returned
/// cotangents on recorded primals and explicit seeds. Constant derivatives
/// may have no history. Queries never consume roots or write gradient slots.
pub fn gradients_with_graph(
    outputs: &[Tensor],
    inputs: &[Tensor],
    seeds: &[Option<Tensor>],
    options: GradOptions,
) -> Result<Vec<Option<Tensor>>> {
    query(outputs, inputs, seeds, options, true)
}

fn query(
    outputs: &[Tensor],
    inputs: &[Tensor],
    seeds: &[Option<Tensor>],
    options: GradOptions,
    create_graph: bool,
) -> Result<Vec<Option<Tensor>>> {
    if inputs.is_empty() {
        return Err(Error::InvalidArgument {
            op: "gradients",
            reason: "expected at least one input",
        });
    }
    let mut targets = Vec::with_capacity(inputs.len());
    for x in inputs {
        validate(x, create_graph, "gradients")?;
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
    let destination = if create_graph {
        Destination::Recorded(&targets)
    } else {
        Destination::Targets(&targets)
    };
    let table = direct(outputs, seeds, destination, "gradients")?;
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
