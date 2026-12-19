use std::{
    marker::PhantomData,
    sync::{Arc, Mutex},
};

use crate::tensor::ad::{
    Context, Tangent, invalid,
    linear::{Program, Step, Tape, Variable, zeros},
};
use crate::{Result, Tensor, TensorSpec, TransformKind};

/// A tensor or a flat collection of tensors accepted by differentiation APIs.
pub trait DiffValue: Sized {
    fn tensors(&self) -> Vec<Tensor>;
    fn from_tensors(values: Vec<Tensor>) -> Result<Self>;
}

impl DiffValue for Tensor {
    fn tensors(&self) -> Vec<Tensor> {
        vec![self.clone()]
    }
    fn from_tensors(values: Vec<Tensor>) -> Result<Self> {
        let [value] = <[Tensor; 1]>::from_tensors(values)?;
        Ok(value)
    }
}
impl<const N: usize> DiffValue for [Tensor; N] {
    fn tensors(&self) -> Vec<Tensor> {
        self.to_vec()
    }
    fn from_tensors(values: Vec<Tensor>) -> Result<Self> {
        values
            .try_into()
            .map_err(|_| invalid("wrong number of tensor leaves"))
    }
}
impl DiffValue for Vec<Tensor> {
    fn tensors(&self) -> Vec<Tensor> {
        self.clone()
    }
    fn from_tensors(values: Vec<Tensor>) -> Result<Self> {
        Ok(values)
    }
}
impl DiffValue for (Tensor, Tensor) {
    fn tensors(&self) -> Vec<Tensor> {
        vec![self.0.clone(), self.1.clone()]
    }
    fn from_tensors(values: Vec<Tensor>) -> Result<Self> {
        let [a, b] = <[Tensor; 2]>::from_tensors(values)?;
        Ok((a, b))
    }
}

impl DiffValue for (Tensor, Tensor, Tensor) {
    fn tensors(&self) -> Vec<Tensor> {
        vec![self.0.clone(), self.1.clone(), self.2.clone()]
    }
    fn from_tensors(values: Vec<Tensor>) -> Result<Self> {
        let [x, y, z] = <[Tensor; 3]>::from_tensors(values)?;
        Ok((x, y, z))
    }
}

pub(super) fn input_specs(xs: &[Tensor]) -> Result<Vec<TensorSpec>> {
    if xs.iter().any(|x| x.device().is_host()) {
        return Err(crate::Error::UnsupportedBackendOperation {
            op: "differentiate Host tensor",
        });
    }
    if xs.iter().any(|x| !x.dtype().is_float()) {
        return Err(invalid("expected floating-point inputs"));
    }
    specs(xs)
}

pub(super) fn specs(xs: &[Tensor]) -> Result<Vec<TensorSpec>> {
    xs.iter()
        .map(|x| {
            x.check_operand(Context::current())?;
            Ok(x.spec().clone())
        })
        .collect()
}
pub(super) fn validate(xs: &[Tensor], expected: &[TensorSpec]) -> Result<()> {
    if xs.len() != expected.len() {
        return Err(invalid("wrong number of tangent or cotangent tensors"));
    }
    if specs(xs)? != expected {
        return Err(invalid("shape, dtype and device must match the primal"));
    }
    Ok(())
}

fn evaluate<I: DiffValue, O: DiffValue>(
    f: impl FnOnce(&I) -> Result<O>,
    xs: Vec<Tensor>,
    seeds: Vec<Tangent>,
    kind: TransformKind,
) -> Result<(O, Vec<Tangent>)> {
    Context::scope(kind, || {
        let frame = Context::current().ok_or(crate::Error::NoTransformScope)?;
        let inputs = I::from_tensors(
            xs.into_iter()
                .zip(seeds)
                .map(|(x, t)| x.lift_ad(frame, t))
                .collect::<Result<_>>()?,
        )?;
        let outputs = f(&inputs)?.tensors();
        specs(&outputs)?;
        let (ys, dy) = outputs
            .iter()
            .map(|y| {
                let (value, tangent) = y.split_ad(frame);
                (value.clone(), tangent)
            })
            .unzip();
        Ok((O::from_tensors(ys)?, dy))
    })
}

/// Evaluate a function and its directional derivative in one pass.
pub fn jvp<I: DiffValue, O: DiffValue>(
    f: impl FnOnce(&I) -> Result<O>,
    primals: &I,
    tangents: &I,
) -> Result<(O, O)> {
    let xs = primals.tensors();
    let dx = tangents.tensors();
    validate(&dx, &input_specs(&xs)?)?;
    let (ys, dy) = evaluate(
        f,
        xs,
        dx.into_iter().map(Tangent::Value).collect(),
        TransformKind::Jvp,
    )?;
    let values = dy
        .into_iter()
        .zip(ys.tensors())
        .map(|(d, y)| match d {
            Tangent::Zero => zeros(y.spec()),
            Tangent::Value(t) => Ok(t),
            Tangent::Linear(_) => Err(invalid("expected a concrete direction")),
        })
        .collect::<Result<_>>()?;
    Ok((ys, O::from_tensors(values)?))
}

/// A reusable linearization. Applying it never calls the original function.
pub struct LinearMap<I, O> {
    pub(super) program: Arc<Program>,
    types: PhantomData<fn(I) -> O>,
}

impl<I: DiffValue, O: DiffValue> LinearMap<I, O> {
    pub fn call(&self, direction: &I) -> Result<O> {
        let xs = direction.tensors();
        validate(&xs, &self.program.inputs)?;
        O::from_tensors(self.program.push(xs)?)
    }

    /// The transpose shares the primal residuals and linear instructions.
    pub fn transpose(&self) -> Pullback<I, O> {
        Pullback {
            program: self.program.clone(),
            types: PhantomData,
        }
    }
}

/// A reusable vector-Jacobian product at fixed primals.
pub struct Pullback<I, O> {
    program: Arc<Program>,
    types: PhantomData<fn(O) -> I>,
}

impl<I: DiffValue, O: DiffValue> Pullback<I, O> {
    pub fn call(&self, cotangent: &O) -> Result<I> {
        let ys = cotangent.tensors();
        validate(&ys, &self.program.outputs)?;
        I::from_tensors(self.program.pull(ys)?)
    }
}

/// Evaluate once with symbolic tangent inputs and retain the linear program.
pub fn linearize<I: DiffValue, O: DiffValue>(
    f: impl FnOnce(&I) -> Result<O>,
    primals: &I,
) -> Result<(O, LinearMap<I, O>)> {
    let xs = primals.tensors();
    let inputs = input_specs(&xs)?;
    let tape: Tape = Arc::new(Mutex::new((0..xs.len()).map(|_| Step::Input).collect()));
    let seeds = (0..xs.len())
        .map(|index| {
            Tangent::Linear(Variable {
                index,
                tape: tape.clone(),
            })
        })
        .collect();
    let (ys, dy) = evaluate(f, xs, seeds, TransformKind::Jvp)?;
    let roots = dy
        .into_iter()
        .map(|d| match d {
            Tangent::Zero => Ok(None),
            Tangent::Linear(v) if Arc::ptr_eq(&v.tape, &tape) => Ok(Some(v.index)),
            _ => Err(invalid("unexpected linearization output")),
        })
        .collect::<Result<_>>()?;
    let steps = std::mem::take(
        &mut *tape
            .lock()
            .map_err(|_| invalid("linearization interrupted"))?,
    );
    let outputs = specs(&ys.tensors())?;
    let program = Arc::new(Program::new(inputs, outputs, steps, roots));
    Ok((
        ys,
        LinearMap {
            program,
            types: PhantomData,
        },
    ))
}

/// Compute the primal output and a reusable pullback by transposing its linearization.
pub fn vjp<I: DiffValue, O: DiffValue>(
    f: impl FnOnce(&I) -> Result<O>,
    primals: &I,
) -> Result<(O, Pullback<I, O>)> {
    let (y, map) = linearize(f, primals)?;
    Ok((y, map.transpose()))
}

/// Differentiate a scalar-valued function, seeding the pullback with one.
pub fn value_and_grad<I: DiffValue>(
    f: impl FnOnce(&I) -> Result<Tensor>,
    primals: &I,
) -> Result<(Tensor, I)> {
    let (value, pull) = vjp(f, primals)?;
    if !value.dtype().is_float() {
        return Err(invalid("grad requires floating-point output"));
    }
    if value.rank() != 0 {
        return Err(invalid("grad requires a scalar output"));
    }
    let gradient = pull.call(&Tensor::ones((), value.dtype(), value.device())?)?;
    Ok((value, gradient))
}

pub fn grad<I: DiffValue>(f: impl FnOnce(&I) -> Result<Tensor>, primals: &I) -> Result<I> {
    value_and_grad(f, primals).map(|(_, g)| g)
}
