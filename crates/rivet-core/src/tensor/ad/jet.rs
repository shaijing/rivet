//! Ordinary truncated power series. Coefficient k multiplies t^k.
//! Only the public API converts between coefficients and derivatives.
use super::{
    Bilinear, Composite, Context, DiffValue, Eager, Independent, Linear, NonDifferentiable,
    Tangent, TensorRepr, TraceValue, Zero,
    api::{input_specs, specs},
    invalid,
    linear::zeros,
};
use crate::{AdvancedIndex, DType, JetKind, Result, Tensor, TransformFrame, primitives as p};

pub(super) mod recurrences;
pub(super) use recurrences::Polynomial;
use recurrences::*;

#[derive(Debug)]
pub(in crate::tensor) struct JetTracer {
    pub(in crate::tensor) primal: Tensor,
    series: TaylorSeries,
}

/// A missing direction is a symbolic zero, including for captured constants.
#[derive(Debug)]
pub(super) enum TaylorSeries {
    ZeroSeries,
    // None marks a known zero without allocating device storage.
    Terms(Vec<Option<Tensor>>),
}

pub(super) fn split(x: &Tensor, frame: TransformFrame) -> (&Tensor, &TaylorSeries) {
    if let TensorRepr::Tracer(t) = &x.0.repr
        && t.frame == frame
        && let TraceValue::Jet(jet) = &t.value
    {
        return (&jet.primal, &jet.series);
    }
    (x, &TaylorSeries::ZeroSeries)
}

impl TaylorSeries {
    pub(super) fn term(&self, index: usize) -> Option<&Tensor> {
        match self {
            Self::ZeroSeries => None,
            Self::Terms(ts) => ts[index].as_ref(),
        }
    }

    pub(super) fn map(
        &self,
        primal: Tensor,
        frame: TransformFrame,
        op: impl Fn(&Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        match self {
            Self::ZeroSeries => Ok(primal),
            Self::Terms(ts) => lift(
                primal,
                ts.iter()
                    .map(|v| v.as_ref().map(&op).transpose())
                    .collect::<Result<_>>()?,
                frame,
            ),
        }
    }
}

pub(super) fn lift(
    primal: Tensor,
    terms: Vec<Option<Tensor>>,
    frame: TransformFrame,
) -> Result<Tensor> {
    if terms.iter().all(Option::is_none) {
        return Ok(primal);
    }
    if terms.iter().flatten().any(|t| t.spec() != primal.spec()) {
        return Err(invalid(
            "Taylor terms must match primal shape, dtype and device",
        ));
    }
    let jet = JetTracer {
        primal,
        series: TaylorSeries::Terms(terms),
    };
    Ok(Tensor::from_trace(frame, TraceValue::Jet(jet)))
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
    propagate(
        f,
        x,
        series
            .iter()
            .map(|row| row.tensors().into_iter().map(Some).collect()),
        factorial_scaled,
    )
}

/// Taylor propagation with explicit symbolic zeros. Each row contains
/// one optional coefficient per flattened input leaf, in DiffValue order.
/// None is an exact zero on every device. Results have the same layout
/// and scaling as jet_with_options.
pub fn jet_sparse<I: DiffValue, O: DiffValue>(
    f: impl FnOnce(&I) -> Result<O>,
    x: &I,
    series: &[Vec<Option<Tensor>>],
    factorial_scaled: bool,
) -> Result<(O, Vec<O>)> {
    propagate(f, x, series.iter().cloned(), factorial_scaled)
}

// Only inspect concrete CPU seeds, once at entry. An outer tracer with
// zero primal may have a nonzero derivative. Never synchronize a GPU.
fn known_zero(t: &Tensor) -> Result<bool> {
    if t.is_tracer() || !t.device().is_cpu() {
        return Ok(false);
    }
    let Some((start, end)) = t.layout().contiguous_offsets() else {
        return Ok(false);
    };
    macro_rules! all_zero {
        ($ty:ty) => {
            t.storage().as_slice::<$ty>()?[start..end]
                .iter()
                .all(|&x| x == <$ty>::default())
        };
    }
    Ok(match t.dtype() {
        DType::F64 => all_zero!(f64),
        DType::F32 => all_zero!(f32),
        DType::F16 => all_zero!(half::f16),
        DType::BF16 => all_zero!(half::bf16),
        _ => false,
    })
}

fn propagate<I: DiffValue, O: DiffValue>(
    f: impl FnOnce(&I) -> Result<O>,
    x: &I,
    series: impl ExactSizeIterator<Item = Vec<Option<Tensor>>>,
    factorial_scaled: bool,
) -> Result<(O, Vec<O>)> {
    let xs = x.tensors();
    let expected = input_specs(&xs)?;
    let order = series.len();
    if order == 0 {
        let y = f(x)?;
        specs(&y.tensors())?;
        return Ok((y, Vec::new()));
    }
    let mut columns = vec![Vec::with_capacity(order); xs.len()];
    let mut factors = Vec::with_capacity(order);
    let mut factor = 1.;
    for (i, row) in series.enumerate() {
        if row.len() != xs.len() {
            return Err(invalid("wrong number of Taylor terms"));
        }
        if factorial_scaled {
            factor *= (i + 1) as f64;
        }
        factors.push(factor);
        for ((column, term), spec) in columns.iter_mut().zip(row).zip(&expected) {
            let term = if let Some(t) = term {
                t.check_operand(Context::current())?;
                if t.spec() != spec {
                    return Err(invalid("shape, dtype and device must match the primal"));
                }
                if known_zero(&t)? {
                    None
                } else {
                    if !factor.is_finite() {
                        return Err(invalid("Taylor scaling exceeds f64 range"));
                    }
                    Some(scale(t, 1. / factor)?)
                }
            } else {
                None
            };
            column.push(term);
        }
    }
    Context::jet(order, |frame| {
        let lifted = xs
            .into_iter()
            .zip(columns)
            .map(|(x, ts)| lift(x, ts, frame))
            .collect::<Result<_>>()?;
        let ys = f(&I::from_tensors(lifted)?)?.tensors();
        specs(&ys)?;
        Context::with_parent(|| {
            let mut bases = Vec::with_capacity(ys.len());
            let mut rows = vec![Vec::with_capacity(ys.len()); order];
            for y in ys {
                let (base, ts) = split(&y, frame);
                bases.push(base.clone());
                let mut zero: Option<Tensor> = None;
                for (i, (row, &factor)) in rows.iter_mut().zip(&factors).enumerate() {
                    let value = match ts.term(i) {
                        Some(_) if !factor.is_finite() => {
                            return Err(invalid("Taylor scaling exceeds f64 range"));
                        }
                        Some(t) => scale(t.clone(), factor)?,
                        None => match &zero {
                            Some(z) => z.clone(),
                            None => {
                                let z = zeros(base.spec())?;
                                zero = Some(z.clone());
                                z
                            }
                        },
                    };
                    row.push(value);
                }
            }
            Ok((
                O::from_tensors(bases)?,
                rows.into_iter()
                    .map(O::from_tensors)
                    .collect::<Result<_>>()?,
            ))
        })
    })
}

// A constant factor turns a bilinear operator into a linear map. Avoid
// building a polynomial for that operand or visiting missing pairs.
pub(super) fn product(
    x: &Tensor,
    y: &Tensor,
    f: TransformFrame,
    order: usize,
    op: impl Fn(&Tensor, &Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    let (a, dx) = split(x, f);
    let (b, dy) = split(y, f);
    match (dx, dy) {
        (TaylorSeries::ZeroSeries, _) => dy.map(op(a, b)?, f, |t| op(a, t)),
        (_, TaylorSeries::ZeroSeries) => dx.map(op(a, b)?, f, |t| op(t, b)),
        _ => bilinear(
            &Polynomial::read(x, f, order),
            &Polynomial::read(y, f, order),
            op,
        )?
        .finish(f),
    }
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
        if columns.iter().all(|(_, terms)| terms.term(i).is_none()) {
            row.push(None);
            continue;
        }
        let dx = std::array::from_fn(|j| {
            columns[j]
                .1
                .term(i)
                .cloned()
                .map_or(Tangent::Zero, Tangent::Value)
        });
        row.push(match tangent(base, dx, z.clone())? {
            Tangent::Value(t) => Some(t),
            Tangent::Zero => None,
            Tangent::Linear(_) => return Err(invalid("unexpected symbolic Taylor output")),
        });
    }
    lift(z, row, frame)
}

pub(super) fn scale(t: Tensor, factor: f64) -> Result<Tensor> {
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
                    let $x = &Polynomial::read(input, frame, order);
                    $body?.finish(frame)
                })
            }
        }
    };
}
unary!(Tan, |x, _a: ()| quadratic_slope(
    x,
    x.base.tan()?,
    [1., 0., 1.]
));
unary!(Tanh, |x, _a: ()| quadratic_slope(
    x,
    x.base.tanh()?,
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
unary!(Powf, |x, a: f64| power(x, a, x.base.powf(a)?));
unary!(PowiScalar, |x, a: u32| power(
    x,
    a as f64,
    x.base.powi_scalar(a)?
));
unary!(Recip, |x, _a: ()| power(x, -1., x.base.recip()?));
unary!(Sqrt, |x, _a: ()| power(x, 0.5, x.base.sqrt()?));
unary!(Rsqrt, |x, _a: ()| power(x, -0.5, x.base.rsqrt()?));

impl JetRule<p::Div, [&Tensor; 2], ()> for Recurrence {
    fn apply_jet(
        _: p::Div,
        [x, y]: [&Tensor; 2],
        (): (),
        frame: TransformFrame,
        order: usize,
    ) -> Result<Tensor> {
        Context::with_parent(|| {
            let x = Polynomial::read(x, frame, order);
            let y = Polynomial::read(y, frame, order);
            divide(&x, &y)?.finish(frame)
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
        _: usize,
    ) -> Result<Tensor> {
        Context::with_parent(|| {
            let (base, ts) = split(x, frame);
            ts.map(base.advanced_index(indices)?, frame, |v| {
                v.advanced_index(indices)
            })
        })
    }
}

pub(super) fn rebase(primal: Tensor, result: &Tensor, frame: TransformFrame) -> Result<Tensor> {
    match split(result, frame).1 {
        TaylorSeries::ZeroSeries => Ok(primal),
        TaylorSeries::Terms(ds) => lift(primal, ds.clone(), frame),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, TransformKind};
    use std::cell::Cell;

    fn scalar(x: f64) -> Result<Tensor> {
        Tensor::full(x, (), &Device::Cpu)
    }

    #[test]
    fn derivative_seeds_are_normalized_in_a_single_frame() -> Result<()> {
        let x = scalar(2.)?;
        let (_, out) = jet(
            |v| {
                let f = Context::current().unwrap();
                assert_eq!(f.kind, TransformKind::Jet);
                assert_eq!(Context::depth(), 1);
                let (base, ts) = split(v, f);
                assert!(!base.is_tracer());
                assert!(ts.term(0).is_none());
                assert_eq!(ts.term(1).unwrap().to_scalar::<f64>()?, 3.);
                assert_eq!(ts.term(2).unwrap().to_scalar::<f64>()?, 4.);
                let y = v.square()?;
                let (p, ys) = split(&y, f);
                assert!(!p.is_tracer());
                assert!(ys.term(0).is_none());
                assert_eq!(ys.term(1).unwrap().to_scalar::<f64>()?, 12.);
                assert_eq!(ys.term(2).unwrap().to_scalar::<f64>()?, 16.);
                Ok(y)
            },
            &x,
            &[scalar(0.)?, scalar(6.)?, scalar(24.)?],
        )?;
        assert_eq!(out[1].to_scalar::<f64>()?, 24.);
        assert_eq!(out[2].to_scalar::<f64>()?, 96.);
        Ok(())
    }

    #[test]
    fn sparse_cauchy_product_only_evaluates_present_pairs() -> Result<()> {
        let calls = Cell::new(0);
        let mut a = Polynomial::new(scalar(1.)?);
        a.terms = vec![None; 128];
        a.terms[31] = Some(scalar(2.)?);
        a.terms[127] = Some(scalar(3.)?);
        let out = bilinear(&a, &a, |x, y| {
            calls.set(calls.get() + 1);
            x.mul(y)
        })?;
        // (0,0), (0,32), (32,0), (32,32), (128,0), (0,128).
        assert_eq!(calls.get(), 6);
        assert_eq!(out.terms.iter().flatten().count(), 3);
        assert_eq!(out.get(64).unwrap().to_scalar::<f64>()?, 4.);
        assert_eq!(out.get(128).unwrap().to_scalar::<f64>()?, 6.);
        Ok(())
    }
}
