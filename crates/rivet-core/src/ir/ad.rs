//! Differentiate the SSA program itself. The generated expressions contain
//! only ordinary primitives, so every resulting program can be transformed
//! again. A missing tangent or adjoint denotes the typed additive identity.
use super::{Expr, Primitive, Program, Trace};
use crate::{Error, Result};

impl Program {
    pub(super) fn replay_values(&self, inputs: &[Expr]) -> Result<Vec<Expr>> {
        let mut values = Vec::with_capacity(inputs.len() + self.body.steps.len());
        values.extend_from_slice(inputs);
        for group in self.groups() {
            let step = &group[0];
            if group.len() > 1 {
                let ops = group.iter().map(|s| s.op.clone()).collect::<Vec<_>>();
                let args = step.args.iter().map(|&id| &values[id]).collect::<Vec<_>>();
                values.extend(inputs[0].bind_many(&ops, &args)?);
                continue;
            }
            let op = step.op.clone();
            let expr = match step.args.as_slice() {
                [] => inputs[0].bind(op, &[])?,
                [a] => inputs[0].bind(op, &[&values[*a]])?,
                [a, b] => inputs[0].bind(op, &[&values[*a], &values[*b]])?,
                ids => inputs[0].bind(op, &ids.iter().map(|&i| &values[i]).collect::<Vec<_>>())?,
            };
            values.push(expr);
        }
        Ok(values)
    }

    /// Return a program mapping (primals..., directions...) to
    /// (outputs..., output tangents...). Each primal operation runs once.
    pub fn jvp(&self) -> Result<Self> {
        self.jvp_active(&vec![true; self.body.inputs.len()])
    }

    pub(super) fn jvp_active(&self, active: &[bool]) -> Result<Self> {
        let targets = active
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| v.then_some(i))
            .collect::<Vec<_>>();
        self.differentiated(&targets, false, false)
    }

    /// Return a program taking all primals followed by one cotangent per
    /// output, and returning one gradient per input in declaration order.
    pub fn vjp(&self) -> Result<Self> {
        self.transpose_program(false)
    }

    /// Differentiate a program with one rank-zero output in every input.
    pub fn grad(&self) -> Result<Self> {
        if self.body.outputs.len() != 1 || self.spec(self.body.outputs[0]).shape.rank() != 0 {
            return Err(Error::InvalidArgument {
                op: "grad",
                reason: "expected exactly one scalar program output",
            });
        }
        self.transpose_program(true)
    }

    fn transpose_program(&self, scalar: bool) -> Result<Self> {
        self.differentiated(&(0..self.inputs().len()).collect::<Vec<_>>(), true, scalar)
    }

    // Compose the verified primal with either orientation of the same
    // linear function. No numerical seeds enter the transformation.
    fn differentiated(&self, targets: &[usize], reverse: bool, scalar: bool) -> Result<Self> {
        let pair = self.linearize_selected(targets, true, reverse)?;
        let transposed;
        let map = if reverse {
            transposed = super::transpose(pair.linear())?;
            &transposed
        } else {
            pair.linear()
        };
        let n = self.inputs().len();
        let mut inputs = self.inputs().to_vec();
        if !scalar {
            inputs.extend_from_slice(map.inputs());
        }
        let mut trace = Trace::new(&inputs)?;
        let mut results = pair
            .primal()
            .append_to(&mut trace, (0..n).collect(), false)?;
        let mut args = results.split_off(self.outputs().len());
        if scalar {
            let spec = &map.inputs()[0];
            args.push(trace.push(Primitive::Scalar(1., spec.dtype), &[], spec)?);
        } else {
            args.extend(n..inputs.len());
        }
        if reverse {
            results.clear();
        }
        results.extend(map.lowered().append_to(&mut trace, args, false)?);
        Ok(trace.finish(inputs, &results)?.pruned())
    }
}

impl Expr {
    /// Differentiate this scalar expression inside its current trace.
    pub fn grad_wrt(&self, targets: &[Expr]) -> Result<Vec<Expr>> {
        if self.spec.shape.rank() != 0 {
            return Err(super::invalid("grad requires a scalar expression"));
        }
        if targets.iter().any(|t| !self.trace.ptr_eq(&t.trace)) {
            return Err(super::invalid(
                "gradient target belongs to a different trace",
            ));
        }
        let mut ids = std::collections::HashSet::new();
        let apply = |xs: &[Expr]| {
            let map = super::linear::reverse_expr(std::slice::from_ref(self), xs)?;
            map.apply(&[self.scalar(1.)?])
        };
        // Cut intermediate targets separately so a requested ancestor also
        // receives contributions through its requested descendants.
        if targets
            .iter()
            .all(|t| t.id() < self.inputs.len() && ids.insert(t.id()))
        {
            return apply(targets);
        }
        let mut seen = std::collections::HashMap::new();
        targets
            .iter()
            .map(|t| {
                if let Some(value) = seen.get(&t.id()) {
                    return Ok(Expr::clone(value));
                }
                let value = apply(std::slice::from_ref(t))?.remove(0);
                seen.insert(t.id(), value.clone());
                Ok(value)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        Device, Result, Tensor,
        ir::{TensorSpec, make_ir},
    };
    #[test]
    fn nested_targets_share_results_and_keep_ancestors_active() -> Result<()> {
        let x = Tensor::full(2f64, (), &Device::Cpu)?;
        let p = make_ir(
            |xs| {
                let a = xs[0].square()?;
                let y = a.mul(&xs[0])?;
                y.grad_wrt(&[a.clone(), xs[0].clone(), a])
            },
            &[TensorSpec::of(&x)],
        )?;
        let ys = p.run(&[x])?;
        assert_eq!(ys[0].id(), ys[2].id());
        assert_eq!(ys[0].to_scalar::<f64>()?, 2.);
        assert_eq!(ys[1].to_scalar::<f64>()?, 12.);
        assert!(p.inspection.get().is_none());
        p.vjp()?.freeze(true)?;
        assert!(p.inspection.get().is_none());
        assert!(!p.instructions().is_empty());
        assert!(p.inspection.get().is_some());
        Ok(())
    }
}
