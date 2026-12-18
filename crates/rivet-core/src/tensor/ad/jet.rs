//! Univariate Taylor propagation. Internally term k is the k-th derivative,
//! so the product rule uses binomial coefficients.
use super::{
    Bilinear, Composite, Context, DiffValue, Eager, Independent, Linear, NonDifferentiable,
    Tangent, TensorRepr, TraceValue, Zero,
    api::{input_specs, specs, validate},
    invalid,
    linear::zeros,
};
use crate::{AdvancedIndex, JetKind, Result, Tensor, TransformFrame, primitives as p};

pub(super) mod recurrences;
pub(super) use recurrences::bilinear;
use recurrences::*;

#[derive(Debug)]
pub(in crate::tensor) struct JetTracer {
    pub(in crate::tensor) primal: Tensor,
    series: TaylorSeries,
}

/// A missing direction is a symbolic zero, including for captured constants.
#[derive(Debug)]
pub(super) enum TaylorSeries {
    Zero,
    Dense(Vec<Tensor>),
}

pub(super) fn split(x: &Tensor, frame: TransformFrame) -> (&Tensor, &TaylorSeries) {
    if let TensorRepr::Tracer(t) = &x.0.repr
        && t.frame == frame
        && let TraceValue::Jet(jet) = &t.value
    {
        return (&jet.primal, &jet.series);
    }
    (x, &TaylorSeries::Zero)
}

pub(super) fn lift(primal: Tensor, terms: Vec<Tensor>, frame: TransformFrame) -> Result<Tensor> {
    if terms.is_empty() {
        return Ok(primal);
    }
    if terms.iter().any(|t| t.spec() != primal.spec()) {
        return Err(invalid(
            "Taylor terms must match primal shape, dtype and device",
        ));
    }
    let jet = JetTracer {
        primal,
        series: TaylorSeries::Dense(terms),
    };
    Ok(Tensor::from_trace(frame, TraceValue::Jet(jet)))
}

pub(super) fn attach(row: Vec<Tensor>, frame: TransformFrame) -> Result<Tensor> {
    let mut values = row.into_iter();
    let primal = values
        .next()
        .ok_or_else(|| invalid("missing Taylor primal"))?;
    lift(primal, values.collect(), frame)
}

pub(super) fn values(x: &Tensor, frame: TransformFrame, order: usize) -> Result<Vec<Tensor>> {
    let (base, terms) = split(x, frame);
    let mut row = Vec::with_capacity(order + 1);
    row.push(base.clone());
    match terms {
        TaylorSeries::Dense(ts) => row.extend_from_slice(ts),
        TaylorSeries::Zero => row.resize(order + 1, zeros(base.spec())?),
    }
    Ok(row)
}

pub(crate) trait JetStrategy {
    const KIND: JetKind;
}

pub(crate) struct Recurrence;
macro_rules! strategies {
    ($($name:ident),*) => { $(
        impl JetStrategy for $name {
            const KIND: JetKind = JetKind::$name;
        }
    )* };
}
strategies!(
    Independent,
    Zero,
    NonDifferentiable,
    Composite,
    Linear,
    Bilinear,
    Recurrence
);

/// Statically selected by the primitive declaration. Implementations consume
/// one Jet frame and run coefficient operations under the enclosing transform.
pub(crate) trait JetRule<Op: Eager<I, P>, I, P> {
    fn apply_jet(
        op: Op,
        inputs: I,
        params: P,
        frame: TransformFrame,
        order: usize,
    ) -> Result<Op::Output>;
}

/// Push derivatives of a curve through f, returning (f(x), derivatives).
/// series[k-1] is x^(k)(0), with the same structure as x.
pub fn jet<I: DiffValue, O: DiffValue>(
    f: impl FnOnce(&I) -> Result<O>,
    x: &I,
    series: &[I],
) -> Result<(O, Vec<O>)> {
    jet_with_options(f, x, series, true)
}

/// Set factorial_scaled to false to pass and receive ordinary polynomial
/// coefficients instead of derivatives. The function runs exactly once.
pub fn jet_with_options<I: DiffValue, O: DiffValue>(
    f: impl FnOnce(&I) -> Result<O>,
    x: &I,
    series: &[I],
    factorial_scaled: bool,
) -> Result<(O, Vec<O>)> {
    let xs = x.tensors();
    let expected = input_specs(&xs)?;
    if series.is_empty() {
        let y = f(x)?;
        specs(&y.tensors())?;
        return Ok((y, Vec::new()));
    }
    let mut inputs: Vec<_> = xs.into_iter().map(|t| vec![t]).collect();
    let mut factors = vec![1.];
    let mut factor = 1f64;
    for (i, row) in series.iter().enumerate() {
        let terms = row.tensors();
        validate(&terms, &expected)?;
        if !factorial_scaled {
            factor *= (i + 1) as f64;
        }
        if !factor.is_finite() {
            return Err(invalid("Taylor scaling exceeds f64 range"));
        }
        factors.push(factor);
        for (column, t) in inputs.iter_mut().zip(terms) {
            column.push(scale(t, factor)?);
        }
    }
    Context::jet(series.len(), |frame| {
        let lifted = inputs
            .into_iter()
            .map(|row| attach(row, frame))
            .collect::<Result<_>>()?;
        let ys = f(&I::from_tensors(lifted)?)?.tensors();
        specs(&ys)?;
        Context::with_parent(|| {
            let mut rows = vec![Vec::with_capacity(ys.len()); series.len() + 1];
            for y in ys {
                for ((row, t), &k) in rows
                    .iter_mut()
                    .zip(values(&y, frame, series.len())?)
                    .zip(&factors)
                {
                    row.push(if t.dtype().is_float() {
                        scale(t, 1. / k)?
                    } else {
                        t
                    });
                }
            }
            let mut it = rows.into_iter().map(O::from_tensors);
            let primal = it
                .next()
                .ok_or_else(|| invalid("missing Taylor primal"))??;
            Ok((primal, it.collect::<Result<_>>()?))
        })
    })
}

pub(super) fn linear<const N: usize>(
    xs: [&Tensor; N],
    frame: TransformFrame,
    order: usize,
    apply: impl FnOnce([&Tensor; N]) -> Result<Tensor>,
    tangent: impl Fn([&Tensor; N], [Tangent; N], Tensor) -> Result<Tangent>,
) -> Result<Tensor> {
    let columns = xs.map(|x| split(x, frame));
    let base = std::array::from_fn(|j| columns[j].0);
    let z = apply(base)?;
    if !z.dtype().is_float() {
        return Ok(z);
    }
    let mut row = Vec::with_capacity(order);
    for i in 0..order {
        let dx = std::array::from_fn(|j| match columns[j].1 {
            TaylorSeries::Zero => Tangent::Zero,
            TaylorSeries::Dense(ts) => Tangent::Value(ts[i].clone()),
        });
        row.push(match tangent(base, dx, z.clone())? {
            Tangent::Value(t) => t,
            Tangent::Zero => zeros(z.spec())?,
            Tangent::Linear(_) => return Err(invalid("unexpected symbolic Taylor output")),
        });
    }
    lift(z, row, frame)
}

fn scale(t: Tensor, factor: f64) -> Result<Tensor> {
    if factor == 1. {
        Ok(t)
    } else {
        t.affine(factor, 0.)
    }
}

macro_rules! unary {
    ($id:ident, |$x:ident, $param:ident : $ty:ty| $body:expr) => {
        impl JetRule<p::$id, [&Tensor; 1], $ty> for Recurrence {
            fn apply_jet(
                _: p::$id,
                [input]: [&Tensor; 1],
                $param: $ty,
                frame: TransformFrame,
                order: usize,
            ) -> Result<Tensor> {
                Context::with_parent(|| {
                    let $x = &values(input, frame, order)?;
                    attach($body?, frame)
                })
            }
        }
    };
}
unary!(Tan, |x, _a: ()| quadratic_slope(
    x,
    x[0].tan()?,
    [1., 0., 1.]
));
unary!(Tanh, |x, _a: ()| quadratic_slope(
    x,
    x[0].tanh()?,
    [1., 0., -1.]
));
unary!(Sigmoid, |x, _a: ()| sigmoid(x));
unary!(Softplus, |x, _a: ()| softplus(x));
unary!(Silu, |x, _a: ()| silu(x));
unary!(Sin, |x, _a: ()| sincos(x, false, false));
unary!(Cos, |x, _a: ()| sincos(x, true, false));
unary!(Sinh, |x, _a: ()| sincos(x, false, true));
unary!(Cosh, |x, _a: ()| sincos(x, true, true));
unary!(Exp, |x, _a: ()| exp(x, false));
unary!(Expm1, |x, _a: ()| exp(x, true));
unary!(Log, |x, _a: ()| log(x, false));
unary!(Log1p, |x, _a: ()| log(x, true));
unary!(Powf, |x, a: f64| power(x, a, x[0].powf(a)?));
unary!(PowiScalar, |x, a: u32| power(
    x,
    a as f64,
    x[0].powi_scalar(a)?
));
unary!(Recip, |x, _a: ()| power(x, -1., x[0].recip()?));
unary!(Sqrt, |x, _a: ()| power(x, 0.5, x[0].sqrt()?));
unary!(Rsqrt, |x, _a: ()| power(x, -0.5, x[0].rsqrt()?));

impl JetRule<p::Div, [&Tensor; 2], ()> for Recurrence {
    fn apply_jet(
        _: p::Div,
        [x, y]: [&Tensor; 2],
        (): (),
        frame: TransformFrame,
        order: usize,
    ) -> Result<Tensor> {
        Context::with_parent(|| {
            let x = values(x, frame, order)?;
            let y = values(y, frame, order)?;
            attach(divide(&x, &y)?, frame)
        })
    }
}

impl<T: std::borrow::Borrow<Tensor>> JetRule<p::CopyManyTo, &[T], &crate::Device> for Linear {
    fn apply_jet(
        _: p::CopyManyTo,
        xs: &[T],
        device: &crate::Device,
        _: TransformFrame,
        _: usize,
    ) -> Result<Vec<Tensor>> {
        xs.iter().map(|x| x.borrow().copy_to(device)).collect()
    }
}

impl JetRule<p::AdvancedIndex, (&Tensor, &[AdvancedIndex<'_>]), ()> for Linear {
    fn apply_jet(
        _: p::AdvancedIndex,
        (x, indices): (&Tensor, &[AdvancedIndex<'_>]),
        (): (),
        frame: TransformFrame,
        order: usize,
    ) -> Result<Tensor> {
        Context::with_parent(|| {
            let row = values(x, frame, order)?
                .iter()
                .map(|x| x.advanced_index(indices))
                .collect::<Result<_>>()?;
            attach(row, frame)
        })
    }
}

pub(super) fn rebase(primal: Tensor, result: &Tensor, frame: TransformFrame) -> Result<Tensor> {
    match split(result, frame).1 {
        TaylorSeries::Zero => Ok(primal),
        TaylorSeries::Dense(ds) => lift(primal, ds.clone(), frame),
    }
}
