//! Split a verified straight-line block without executing its operations.
#[cfg(test)]
use super::TensorSpec;
use super::{FrozenProgram, Program, ResidualInfo, ResidualSchema, ResidualSource, invalid};
use crate::{Result, Tensor};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PartialEvalPolicy {
    /// Save each distinct known dependency of the runtime program once.
    #[default]
    Save,
    /// Pass only known inputs across the boundary and replay pure operations.
    Recompute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputMapping {
    Known(usize),
    Unknown(usize),
    ForwardedInput(usize),
}

/// Known and unknown input leaves retain their original relative order.
/// Known results precede residuals. Unknown inputs follow residuals.
/// Output indices refer to the corresponding stage or the original inputs.
#[derive(Debug, Clone)]
pub struct PartialEvalResult {
    pub known: FrozenProgram,
    pub unknown: FrozenProgram,
    pub residuals: ResidualSchema,
    pub output_mapping: Vec<OutputMapping>,
    mask: Vec<bool>,
}

impl PartialEvalResult {
    pub fn known_inputs(&self) -> &[bool] {
        &self.mask
    }

    pub fn known_output_count(&self) -> usize {
        self.residuals.outputs
    }

    /// Execute both stages, restoring aliases and original output order.
    pub fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        if inputs.len() != self.mask.len() {
            return Err(invalid("expected one tensor per partial evaluation input"));
        }
        let mut fixed = vec![];
        let mut dynamic = vec![];
        for (x, &known) in inputs.iter().zip(&self.mask) {
            if known {
                fixed.push(x.clone());
            } else {
                dynamic.push(x.clone());
            }
        }
        let (ys, mut args) = self.residuals.split(self.known.run(&fixed)?);
        args.extend(dynamic);
        let zs = self.unknown.run(&args)?;
        Ok(self
            .output_mapping
            .iter()
            .map(|m| match *m {
                OutputMapping::Known(i) => ys[i].clone(),
                OutputMapping::Unknown(i) => zs[i].clone(),
                OutputMapping::ForwardedInput(i) => inputs[i].clone(),
            })
            .collect())
    }
}

impl Program {
    /// Abstract interpretation shared with concrete specialization. Keep
    /// closed regions opaque so subsequent AD and vmap still see their rules.
    pub(super) fn known_values(&self, inputs: &[bool]) -> Vec<bool> {
        let mut known = inputs.to_vec();
        for step in &self.body.steps {
            let pure = step.op.rule().partial_eval == super::PartialEvalRule::Fold;
            known.push(pure && step.args.iter().all(|&id| known[id]));
        }
        known
    }

    pub fn partial_eval(
        &self,
        known_inputs: &[bool],
        policy: &PartialEvalPolicy,
    ) -> Result<PartialEvalResult> {
        partial_eval(self, known_inputs, policy)
    }
}

/// Split a verified program by a mask over its flattened input signature.
pub fn partial_eval(
    p: &Program,
    known_inputs: &[bool],
    policy: &PartialEvalPolicy,
) -> Result<PartialEvalResult> {
    let n = p.inputs().len();
    if known_inputs.len() != n {
        return Err(invalid("expected one known flag per input"));
    }
    let known = p.known_values(known_inputs);
    let mut fixed = vec![];
    let mut dynamic = vec![];
    let mut mapping = vec![None; known.len()];
    let mut output_mapping = vec![];
    for &id in p.outputs() {
        let entry = mapping[id].get_or_insert_with(|| {
            if id < n {
                OutputMapping::ForwardedInput(id)
            } else if known[id] {
                fixed.push(id);
                OutputMapping::Known(fixed.len() - 1)
            } else {
                dynamic.push(id);
                OutputMapping::Unknown(dynamic.len() - 1)
            }
        });
        output_mapping.push(*entry);
    }
    // Walk backwards from live dynamic results and effects. At a cut, stop
    // following dependencies and make the value a producer root instead.
    let mut saved = vec![false; known.len()];
    let runtime = p.live_values(&dynamic, true, |id| {
        saved[id] = known[id] && (id < n || *policy == PartialEvalPolicy::Save);
        saved[id]
    });
    let residuals = (0..known.len()).filter(|&i| saved[i]).collect::<Vec<_>>();
    let count = fixed.len();
    fixed.extend_from_slice(&residuals);
    let compile = p.live_values(&fixed, false, |_| false);
    let producer = (0..n).filter(|&i| known[i]);
    let consumer = residuals
        .iter()
        .copied()
        .chain((0..n).filter(|&i| !known[i]));
    let producer = p.subprogram(producer, &compile, &fixed)?.freeze(false)?;
    let unknown = p.subprogram(consumer, &runtime, &dynamic)?.freeze(false)?;
    // Keep source IDs in the original block and consumer indices in the
    // unknown block. A multi-result operation contributes one consumer.
    let mut uses = vec![vec![]; known.len()];
    let mut replay = vec![false; known.len()];
    let runtime_ops = p
        .operations()
        .enumerate()
        .filter(|(_, op)| op.results.iter().any(|&id| runtime[id]));
    let mut replayed = vec![];
    for (i, (source, op)) in runtime_ops.enumerate() {
        for &arg in &op.operands {
            if known[arg] && uses[arg].last() != Some(&i) {
                uses[arg].push(i)
            }
        }
        for &id in &op.results {
            if runtime[id] && known[id] {
                replay[id] = true;
                replayed.push((source, id));
            }
        }
    }
    let entries = residuals
        .into_iter()
        .map(|id| ResidualInfo::new(p, id, p.outputs(), std::mem::take(&mut uses[id])))
        .collect();
    let recomputed = replayed
        .into_iter()
        .map(|(source, id)| {
            let mut info = ResidualInfo::new(p, id, p.outputs(), std::mem::take(&mut uses[id]));
            info.source = ResidualSource::Recomputed(source);
            info
        })
        .collect();
    let residuals = ResidualSchema::new(p, count, entries, recomputed).with_replay(p, &replay);
    residuals.verify(&unknown, n - producer.inputs().len())?;
    Ok(PartialEvalResult {
        residuals,
        known: producer,
        unknown,
        output_mapping,
        mask: known_inputs.to_vec(),
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DType, Device, ir::make_ir};

    #[test]
    fn split_preserves_original_order_for_every_mask() -> Result<()> {
        let spec = TensorSpec::new((), DType::F64, Device::Cpu)?;
        let p = make_ir(
            |xs| {
                let a = xs[0].sin()?;
                let b = xs[1].exp()?;
                let y = a.mul(&b)?.add(&xs[2])?;
                Ok(vec![y.clone(), b, xs[1].clone(), y, a])
            },
            &[spec.clone(), spec.clone(), spec],
        )?;
        let xs = [0.5f64, -2., 3.]
            .into_iter()
            .map(|x| Tensor::full(x, (), &Device::Cpu))
            .collect::<Result<Vec<_>>>()?;
        let expected = p.run(&xs)?;
        for bits in 0..8 {
            let mask = [1, 2, 4].map(|bit| bits & bit != 0);
            for policy in [PartialEvalPolicy::Save, PartialEvalPolicy::Recompute] {
                let pair = partial_eval(&p, &mask, &policy)?;
                let actual = pair.run(&xs)?;
                assert_eq!(actual.len(), expected.len());
                for (a, b) in actual.iter().zip(&expected) {
                    assert_eq!(a.to_scalar::<f64>()?, b.to_scalar::<f64>()?);
                }
            }
        }
        Ok(())
    }
}
