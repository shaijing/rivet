//! Portable facade over the same checked linearization used by Program and Expr.
use super::{FrozenProgram, Program};
use crate::autograd::Tangent;
use crate::ir::{ResidualSchema, VerifiedLinearProgram};
use crate::{Error, Result, Tensor};
/// One reusable, point-independent Pliron transformation. Each evaluation
/// binds its own residual values, shared only within that call.
#[derive(Clone, Debug)]
pub struct IrLinearization {
    primal: FrozenProgram,
    forward: FrozenProgram,
    reverse: FrozenProgram,
    proof: VerifiedLinearProgram,
    residuals: ResidualSchema,
    linear_text: String,
    transpose_text: String,
}

impl IrLinearization {
    pub fn primal(&self) -> &FrozenProgram {
        &self.primal
    }
    pub fn linear(&self) -> &FrozenProgram {
        &self.forward
    }
    pub fn transposed(&self) -> &FrozenProgram {
        &self.reverse
    }
    pub fn linear_ir(&self) -> &str {
        &self.linear_text
    }
    pub fn transpose_ir(&self) -> &str {
        &self.transpose_text
    }
    pub fn residual_schema(&self) -> &ResidualSchema {
        &self.residuals
    }
    pub fn residual_count(&self) -> usize {
        self.residuals.specs().len()
    }

    /// Return primal results and a separate residual prefix for the lowered maps.
    pub fn run(&self, inputs: &[Tensor]) -> Result<(Vec<Tensor>, Vec<Tensor>)> {
        Ok(self.residuals.split(self.primal.run(inputs)?))
    }

    pub fn jvp_symbolic(
        &self,
        inputs: &[Tensor],
        directions: &[Tangent],
    ) -> Result<(Vec<Tensor>, Vec<Tangent>)> {
        let (ys, rs) = self.run(inputs)?;
        Ok((ys, self.proof.bind(&rs)?.apply_symbolic(directions)?))
    }
    pub fn vjp_symbolic(&self, inputs: &[Tensor], seeds: &[Tangent]) -> Result<Vec<Tangent>> {
        let (_, rs) = self.run(inputs)?;
        self.proof.bind(&rs)?.transpose()?.apply_symbolic(seeds)
    }

    pub fn jvp(
        &self,
        inputs: &[Tensor],
        directions: &[Tensor],
    ) -> Result<(Vec<Tensor>, Vec<Tensor>)> {
        self.check_seeds(&self.forward, directions)?;
        let (ys, mut args) = self.run(inputs)?;
        args.extend_from_slice(directions);
        Ok((ys, self.forward.run(&args)?))
    }

    pub fn vjp(&self, inputs: &[Tensor], seeds: &[Tensor]) -> Result<Vec<Tensor>> {
        self.check_seeds(&self.reverse, seeds)?;
        let (_, mut args) = self.run(inputs)?;
        args.extend_from_slice(seeds);
        self.reverse.run(&args)
    }

    fn check_seeds(&self, map: &FrozenProgram, seeds: &[Tensor]) -> Result<()> {
        let expected = &map.inputs()[self.residual_count()..];
        if expected.len() != seeds.len() {
            return Err(Error::InvalidArgument {
                op: "linearize_ir",
                reason: "wrong number of seeds",
            });
        }
        for (ty, seed) in expected.iter().zip(seeds) {
            ty.check(seed)?;
        }
        Ok(())
    }

    pub fn grad(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        let [output] = &self.reverse.inputs()[self.residual_count()..] else {
            return Err(scalar_error());
        };
        if output.shape.rank() != 0 {
            return Err(scalar_error());
        }
        self.vjp(inputs, &[Tensor::ones((), output.dtype, &output.device)?])
    }
}

fn scalar_error() -> Error {
    Error::InvalidArgument {
        op: "grad",
        reason: "expected exactly one scalar program output",
    }
}

impl Program {
    /// Freeze a checked primal and its forward and transposed linear maps.
    pub fn linearize_ir(&self) -> Result<IrLinearization> {
        self.linearize_ir_with_policy(crate::ir::RematPolicy::SaveAll)
    }
    pub fn linearize_ir_with_policy(
        &self,
        policy: crate::ir::RematPolicy,
    ) -> Result<IrLinearization> {
        let mut function = self.function()?;
        function
            .eliminate_duplicates()
            .map_err(super::compilation)?;
        let verified =
            Program::bind_function(&function, Default::default(), self.inputs().to_vec())?;
        let pair = verified.linearize_with_policy(policy)?;
        let reverse = crate::ir::transpose(pair.linear())?;
        let primal = pair.primal().freeze(true)?;
        let forward = pair.linear().lowered().freeze(true)?;
        let transposed = reverse.lowered().freeze(true)?;
        let residuals = pair.residual_schema().clone();
        residuals.verify(&forward, self.inputs().len())?;
        residuals.verify(&transposed, self.outputs().len())?;
        Ok(IrLinearization {
            primal,
            forward,
            reverse: transposed,
            proof: pair.linear().clone(),
            residuals,
            linear_text: pair.linear().text()?,
            transpose_text: reverse.text()?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DType, Device, RandomKey,
        ir::{TensorSpec, make_ir},
    };

    fn close(a: &Tensor, b: &Tensor) -> Result<()> {
        assert_eq!(TensorSpec::of(a), TensorSpec::of(b));
        for (x, y) in a.to_vec::<f64>()?.into_iter().zip(b.to_vec::<f64>()?) {
            assert!((x - y).abs() < 1e-9 * (1. + y.abs()), "{x} != {y}");
        }
        Ok(())
    }

    fn check(p: &Program, xs: &[Tensor]) -> Result<()> {
        let key = RandomKey::new(4);
        let directions = xs
            .iter()
            .enumerate()
            .map(|(i, x)| {
                key.fold_in(i as u64)
                    .normal(x.shape(), x.dtype(), x.device())
            })
            .collect::<Result<Vec<_>>>()?;
        let pair = p.linearize_ir()?;
        let (ys, dy) = pair.jvp(xs, &directions)?;
        let seeds = ys
            .iter()
            .enumerate()
            .map(|(i, x)| {
                key.fold_in(i as u64 + 30)
                    .normal(x.shape(), x.dtype(), x.device())
            })
            .collect::<Result<Vec<_>>>()?;
        let dx = pair.vjp(xs, &seeds)?;
        let composed = p.jvp()?.run(&[xs, &directions].concat())?;
        assert_eq!(composed.len(), ys.len() + dy.len());
        for (a, b) in ys.iter().chain(&dy).zip(&composed) {
            close(a, b)?;
        }
        let expected = p.vjp()?.run(&[xs, &seeds].concat())?;
        assert_eq!(dx.len(), expected.len());
        for (a, b) in dx.iter().zip(&expected) {
            close(a, b)?;
        }
        let dot = |a: &[Tensor], b: &[Tensor]| -> Result<f64> {
            a.iter().zip(b).try_fold(0., |total, (x, y)| {
                Ok(total + x.mul(y)?.sum_all()?.to_scalar::<f64>()?)
            })
        };
        assert!((dot(&dy, &seeds)? - dot(&directions, &dx)?).abs() < 1e-8);
        let active = p.linearize()?;
        let double = crate::ir::transpose(&crate::ir::transpose(active.linear())?)?;
        let lowered = double.lowered();
        let mut args = active.primal().run(xs)?.split_off(p.outputs().len());
        args.extend(directions);
        let result = lowered.run(&args)?;
        assert_eq!(result.len(), dy.len());
        for (a, b) in result.iter().zip(&dy) {
            close(a, b)?;
        }
        Ok(())
    }

    #[test]
    fn direct_linearization_shared_values_and_inactive_paths() -> Result<()> {
        let x = Tensor::from_slice(&[0.2f64, 0.5, 0.8], [3], &Device::Cpu)?;
        let p = make_ir(
            |xs| {
                let a = xs[0].square()?;
                let inactive = xs[0].log()?.stop_gradient()?;
                Ok(vec![a.add(&a.sin()?)?.add(&inactive)?.sum_all()?])
            },
            &[TensorSpec::of(&x)],
        )?;
        let pair = p.linearize_ir()?;
        assert_eq!(pair.residual_count(), 2);
        let xs = [x];
        close(&pair.grad(&xs)?[0], &p.grad()?.run(&xs)?[0])?;
        assert!(pair.vjp(&xs, &xs).is_err());
        assert!(pair.jvp(&xs, &[]).is_err());
        check(&p, &xs)
    }

    #[test]
    fn direct_matrix_and_broadcast_transposes() -> Result<()> {
        for (a, b) in [
            (vec![2, 3], vec![3, 4]),
            (vec![3], vec![2, 3, 4]),
            (vec![2, 1, 4, 3], vec![5, 3, 2]),
            (vec![2, 4, 3], vec![3]),
            (vec![3], vec![3]),
            (vec![0, 2, 3], vec![3, 4]),
        ] {
            let x = RandomKey::new(1).uniform(a, DType::F64, &Device::Cpu)?;
            let w = RandomKey::new(2).uniform(b, DType::F64, &Device::Cpu)?;
            let p = make_ir(
                |xs| {
                    let y = xs[0].matmul(&xs[1])?;
                    Ok(vec![y.clone(), y])
                },
                &[TensorSpec::of(&x), TensorSpec::of(&w)],
            )?;
            let pair = p.linearize_ir()?;
            assert!(pair.grad(&[x.clone(), w.clone()]).is_err());
            check(&p, &[x, w])?;
        }
        Ok(())
    }

    #[test]
    fn direct_index_reduction_and_zero_transposes() -> Result<()> {
        let ids = Tensor::from_slice(&[1i64, 1, 0], 3, &Device::Cpu)?;
        let x = RandomKey::new(3).uniform([2, 1], DType::F64, &Device::Cpu)?;
        let y = RandomKey::new(4).uniform([1, 4], DType::F64, &Device::Cpu)?;
        let p = make_ir(
            |xs| {
                let z = xs[0].div(&xs[1])?.tanh()?.index_select(&ids, 0)?;
                Ok(vec![
                    z.permute(&[1, 0])?.mean(&[1], false)?,
                    xs[0].stop_gradient()?,
                    z.sum(&[0], true)?,
                ])
            },
            &[TensorSpec::of(&x), TensorSpec::of(&y)],
        )?;
        check(&p, &[x, y])
    }
}
