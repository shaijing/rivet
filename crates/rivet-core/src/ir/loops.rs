//! Bounded dynamic control lowers to checked conditional regions. The
//! callbacks that produce the regions run once, independent of the bound.
use super::{Expr, Primitive, Program, TensorSpec, make_ir};
use crate::{DType, Error, Result, Tensor};

fn invalid(reason: &'static str) -> Error {
    Error::InvalidArgument { op: "loop", reason }
}

pub(super) fn check_index(x: &Tensor) -> Result<Tensor> {
    let value = x.detach();
    let limit = match x.dtype() {
        DType::F32 => 1u64 << 24,
        _ => 1u64 << 53,
    } as f64;
    if value
        .to_dtype(DType::F64)?
        .to_vec::<f64>()?
        .iter()
        .any(|x| !x.is_finite() || x.fract() != 0. || x.abs() >= limit)
    {
        return Err(invalid(
            "expected a finite exactly representable integer loop bound",
        ));
    }
    Ok(value)
}

pub(super) fn guard(pred: &Tensor, value: &Tensor) -> Result<Tensor> {
    if pred
        .detach()
        .to_dtype(DType::F64)?
        .to_vec::<f64>()?
        .iter()
        .any(|&x| x != 0.)
    {
        return Err(invalid("loop exceeded max_steps"));
    }
    Ok(value.clone())
}

fn signature(program: &Program, inputs: &[TensorSpec], output: &TensorSpec) -> Result<()> {
    program.validate()?;
    if program.inputs() != inputs || program.output_specs() != std::slice::from_ref(output) {
        return Err(invalid("loop region signature mismatch"));
    }
    Ok(())
}

impl Expr {
    /// Produces numeric zero/one masks. The comparison is discrete.
    pub fn lt(&self, rhs: &Self) -> Result<Self> {
        self.bind(Primitive::Less, &[self, rhs])
    }
    pub fn lt_scalar(&self, x: f64) -> Result<Self> {
        self.lt(&self.scalar(x)?)
    }

    pub fn while_loop(
        &self,
        condition: &Program,
        body: &Program,
        max_steps: usize,
    ) -> Result<Self> {
        let args = std::slice::from_ref(self.spec());
        let predicate = TensorSpec::new((), self.spec.dtype, self.spec.device.clone())?;
        signature(condition, args, &predicate)?;
        signature(body, args, self.spec())?;
        let identity = make_ir(|xs| Ok(xs.to_vec()), args)?;
        let mut carry = self.clone();
        for _ in 0..max_steps {
            let args = std::slice::from_ref(&carry);
            let pred = condition.replay(args)?.remove(0);
            carry = pred.cond(body, &identity, args)?;
        }
        let last = condition.replay(std::slice::from_ref(&carry))?.remove(0);
        self.bind(Primitive::LoopGuard, &[&last, &carry])
    }

    pub fn dynamic_fori_loop(
        &self,
        lower: &Self,
        upper: &Self,
        body: &Program,
        max_steps: usize,
    ) -> Result<Self> {
        let index = TensorSpec::new((), self.spec.dtype, self.spec.device.clone())?;
        if lower.spec() != &index || upper.spec() != &index {
            return Err(invalid("expected scalar bounds with the carry dtype"));
        }
        let signature_inputs = [index, self.spec().clone()];
        signature(body, &signature_inputs, self.spec())?;
        let identity = make_ir(|xs| Ok(vec![xs[1].clone()]), &signature_inputs)?;
        let mut i = self.bind(Primitive::LoopIndex, &[lower])?;
        let upper = self.bind(Primitive::LoopIndex, &[upper])?;
        let mut carry = self.clone();
        let one = i.scalar(1.)?;
        for _ in 0..max_steps {
            let pred = i.lt(&upper)?;
            carry = pred.cond(body, &identity, &[i.clone(), carry])?;
            i = i.add(&one)?;
        }
        self.bind(Primitive::LoopGuard, &[&i.lt(&upper)?, &carry])
    }
}
