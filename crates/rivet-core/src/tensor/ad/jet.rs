//! Ordinary truncated power series. Coefficient k multiplies t^k.
//! Only the public API converts between coefficients and derivatives.

use std::collections::{BTreeMap, BTreeSet};

use crate::backend::xla::PjrtBufferExt;
use crate::tensor::ad::jet::recurrences::*;
use crate::tensor::ad::{
    Bilinear, Composite, Context, DiffValue, Eager, Independent, Linear, NonDifferentiable,
    Tangent, TensorRepr, TraceValue, Zero,
    api::{input_specs, specs},
    invalid,
    linear::zeros,
};
use crate::{AdvancedIndex, DType, JetKind, Result, Tensor, TransformFrame, primitives as p};

/// Nonzero or potentially active Taylor coefficients indexed by positive degree.
pub type JetTerms = BTreeMap<usize, Tensor>;

/// Static Taylor structure, independent of the originating trace and tensor shapes.
/// Dynamic leaves are the primal followed by ordinary coefficients in degree order.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct JetSpec {
    order: usize,
    degrees: Vec<usize>,
}
impl JetSpec {
    pub fn order(&self) -> usize {
        self.order
    }
    pub fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    /// Rebuild in a live Jet of the same order. All leaves may be batched together.
    pub fn bind(&self, leaves: &[Tensor]) -> Result<Tensor> {
        let (frame, k) = Context::active_jet().ok_or_else(|| invalid("expected an active Jet"))?;
        if k != self.order || leaves.len() != 1 + self.degrees.len() {
            return Err(invalid("Taylor order or leaf count mismatch"));
        }
        for t in leaves {
            if t.check_operand(Some(frame))? {
                return Err(invalid("Jet leaves cannot belong to the current trace"));
            }
        }
        lift(
            leaves[0].clone(),
            self.degrees
                .iter()
                .copied()
                .zip(leaves[1..].iter().cloned())
                .collect(),
            frame,
        )
    }
}

impl Tensor {
    /// Separate static Taylor structure from tensor leaves for staging or batching.
    pub fn jet_parts(&self) -> Result<(JetSpec, Vec<Tensor>)> {
        let (frame, order) =
            Context::active_jet().ok_or_else(|| invalid("expected an active Jet"))?;
        self.check_operand(Some(frame))?;
        let (x, s) = split(self, frame);
        let degrees = s.entries().keys().copied().collect();
        let leaves = std::iter::once(x)
            .chain(s.entries().values())
            .cloned()
            .collect();
        Ok((JetSpec { order, degrees }, leaves))
    }
}

pub(super) mod recurrences;
pub(super) use crate::tensor::ad::jet::recurrences::Polynomial;
#[derive(Debug)]
pub(in crate::tensor) struct JetTracer {
    pub(in crate::tensor) primal: Tensor,
    series: TaylorSeries,
}

/// A missing direction is a symbolic zero, including for captured constants.
#[derive(Debug)]
pub(super) enum TaylorSeries {
    ZeroSeries,
    Terms(JetTerms),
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
    pub(super) fn entries(&self) -> &JetTerms {
        static EMPTY: JetTerms = JetTerms::new();
        match self {
            Self::ZeroSeries => &EMPTY,
            Self::Terms(ts) => ts,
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
                    .map(|(&n, v)| Ok((n, op(v)?)))
                    .collect::<Result<_>>()?,
                frame,
            ),
        }
    }
}

pub(super) fn lift(primal: Tensor, terms: JetTerms, frame: TransformFrame) -> Result<Tensor> {
    if terms.is_empty() {
        return Ok(primal);
    }
    if terms.values().any(|t| t.spec() != primal.spec()) {
        return Err(invalid(
            "Taylor terms must match primal shape, dtype and device",
        ));
    }
    let jet = JetTracer {
        primal,
        series: TaylorSeries::Terms(terms),
    };
    Ok(Tensor::from_trace(
        frame,
        jet.primal.spec().clone(),
        TraceValue::Jet(jet),
    ))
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
    if Context::staging() || t.is_tracer() || !t.device().is_cpu() {
        return Ok(false);
    }
    let Some((start, end)) = t.layout()?.contiguous_offsets() else {
        return Ok(false);
    };
    macro_rules! all_zero {
        ($ty:ty) => {
            t.storage()?.as_slice::<$ty>()?[start..end]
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
    let order = series.len();
    let mut columns = vec![JetTerms::new(); x.tensors().len()];
    for (i, row) in series.enumerate() {
        if row.len() != columns.len() {
            return Err(invalid("wrong number of Taylor terms"));
        }
        for (ts, v) in columns.iter_mut().zip(row) {
            if let Some(v) = v {
                ts.insert(i + 1, v);
            }
        }
    }
    let (base, coefficients) = indexed(f, x, order, columns, factorial_scaled, true)?;
    let mut rows = vec![Vec::with_capacity(coefficients.len()); order];
    for (y, ts) in base.tensors().iter().zip(coefficients) {
        let zero = if ts.len() < order {
            Some(zeros(y.spec())?)
        } else {
            None
        };
        for (i, row) in rows.iter_mut().enumerate() {
            row.push(
                ts.get(&(i + 1))
                    .or(zero.as_ref())
                    .ok_or_else(|| invalid("missing Taylor term"))?
                    .clone(),
            );
        }
    }
    Ok((
        base,
        rows.into_iter()
            .map(O::from_tensors)
            .collect::<Result<_>>()?,
    ))
}

/// Sparse input and output without a slot for each absent degree.
/// Pass one map per flattened input leaf. Output maps follow output leaf order.
/// A missing key is a structural zero. A stored tensor can be numerically zero.
pub fn jet_indexed<I: DiffValue, O: DiffValue>(
    f: impl FnOnce(&I) -> Result<O>,
    x: &I,
    order: usize,
    series: &[JetTerms],
    factorial_scaled: bool,
) -> Result<(O, Vec<JetTerms>)> {
    indexed(f, x, order, series.to_vec(), factorial_scaled, false)
}

fn coefficient_scale(n: usize, scaled: bool) -> Result<f64> {
    if !scaled {
        return Ok(1.);
    }
    if n > 170 {
        return Err(invalid("Taylor scaling exceeds f64 range"));
    }
    Ok((2..=n).fold(1., |acc, j| acc * j as f64))
}

fn indexed<I: DiffValue, O: DiffValue>(
    f: impl FnOnce(&I) -> Result<O>,
    x: &I,
    order: usize,
    mut columns: Vec<JetTerms>,
    factorial_scaled: bool,
    prune_cpu_zeros: bool,
) -> Result<(O, Vec<JetTerms>)> {
    let xs = x.tensors();
    let expected = input_specs(&xs)?;
    if columns.len() != xs.len() {
        return Err(invalid("expected one series per input"));
    }
    if order == usize::MAX {
        return Err(invalid("Taylor order is too large"));
    }
    for (column, spec) in columns.iter_mut().zip(&expected) {
        for (n, t) in std::mem::take(column) {
            if n == 0 || n > order {
                return Err(invalid("Taylor degrees must be in 1..=order"));
            }
            t.check_operand(Context::current())?;
            if t.spec() != spec {
                return Err(invalid("shape, dtype and device must match the primal"));
            }
            if !prune_cpu_zeros || !known_zero(&t)? {
                column.insert(n, scale(t, 1. / coefficient_scale(n, factorial_scaled)?)?);
            }
        }
    }
    if order == 0 {
        let y = f(x)?;
        let count = specs(&y.tensors())?.len();
        return Ok((y, vec![JetTerms::new(); count]));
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
            let mut outputs = Vec::with_capacity(ys.len());
            for y in ys {
                let (base, ts) = split(&y, frame);
                bases.push(base.clone());
                outputs.push(
                    ts.entries()
                        .iter()
                        .map(|(&n, t)| {
                            Ok((
                                n,
                                scale(t.clone(), coefficient_scale(n, factorial_scaled)?)?,
                            ))
                        })
                        .collect::<Result<_>>()?,
                );
            }
            Ok((O::from_tensors(bases)?, outputs))
        })
    })
}

pub(super) fn degrees(columns: &[(&Tensor, &TaylorSeries)]) -> BTreeSet<usize> {
    columns
        .iter()
        .flat_map(|(_, s)| s.entries().keys().copied())
        .collect()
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
    _order: usize,
    apply: impl FnOnce([&Tensor; N]) -> Result<Tensor>,
    tangent: impl Fn([&Tensor; N], [Tangent; N], Tensor) -> Result<Tangent>,
) -> Result<Tensor> {
    let columns = xs.map(|x| split(x, frame));
    let base = std::array::from_fn(|j| columns[j].0);
    let z = apply(base)?;
    if !z.dtype().is_float() {
        return Ok(z);
    }
    let mut row = JetTerms::new();
    for n in degrees(&columns) {
        let dx = std::array::from_fn(|j| {
            columns[j]
                .1
                .entries()
                .get(&n)
                .cloned()
                .map_or(Tangent::Zero, Tangent::Value)
        });
        match tangent(base, dx, z.clone())? {
            Tangent::Value(t) => {
                row.insert(n, t);
            }
            Tangent::Zero => (),
            Tangent::Linear(_) => return Err(invalid("unexpected symbolic Taylor output")),
        }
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
unary!(Asin, |x, _a: ()| inverse_slope(
    x,
    x.base.asin()?,
    -1.,
    1.,
    -0.5,
    false
));
unary!(Acos, |x, _a: ()| inverse_slope(
    x,
    x.base.acos()?,
    -1.,
    1.,
    -0.5,
    true
));
unary!(Atan, |x, _a: ()| inverse_slope(
    x,
    x.base.atan()?,
    1.,
    1.,
    -1.0,
    false
));
unary!(Asinh, |x, _a: ()| inverse_slope(
    x,
    x.base.asinh()?,
    1.,
    1.,
    -0.5,
    false
));
unary!(Acosh, |x, _a: ()| inverse_slope(
    x,
    x.base.acosh()?,
    1.,
    -1.,
    -0.5,
    false
));
unary!(Atanh, |x, _a: ()| inverse_slope(
    x,
    x.base.atanh()?,
    -1.,
    1.,
    -1.0,
    false
));
unary!(Erf, |x, _a: ()| erf(x));
unary!(Gelu, |x, _a: ()| gelu(x, false));
unary!(GeluErf, |x, _a: ()| gelu(x, true));
unary!(Elu, |x, a: f64| elu(x, a));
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
    use std::cell::Cell;

    use crate::tensor::ad::jet::*;
    use crate::{Device, TransformKind};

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
                assert!(ts.entries().get(&1).is_none());
                assert_eq!(ts.entries().get(&2).unwrap().to_scalar::<f64>()?, 3.);
                assert_eq!(ts.entries().get(&3).unwrap().to_scalar::<f64>()?, 4.);
                let y = v.square()?;
                let (p, ys) = split(&y, f);
                assert!(!p.is_tracer());
                assert!(ys.entries().get(&1).is_none());
                assert_eq!(ys.entries().get(&2).unwrap().to_scalar::<f64>()?, 12.);
                assert_eq!(ys.entries().get(&3).unwrap().to_scalar::<f64>()?, 16.);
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
    fn indexed_series_roundtrip_through_staging() -> Result<()> {
        let seeds = JetTerms::from([(400_000, scalar(1.)?)]);
        let (base, terms) = jet_indexed(
            |x| {
                Context::scope(TransformKind::Jit, || {
                    let (spec, leaves) = x.jet_parts()?;
                    assert_eq!(spec.degrees(), &[400_000]);
                    assert_eq!(spec.order(), 1_000_000);
                    spec.bind(&leaves)?.exp()
                })
            },
            &scalar(0.)?,
            1_000_000,
            &[seeds],
            false,
        )?;
        assert_eq!(base.to_scalar::<f64>()?, 1.);
        assert_eq!(terms[0].len(), 2);
        assert_eq!(terms[0][&800_000].to_scalar::<f64>()?, 0.5);
        Ok(())
    }

    #[test]
    fn sparse_cauchy_product_only_evaluates_present_pairs() -> Result<()> {
        let calls = Cell::new(0);
        let mut a = Polynomial::new(scalar(1.)?, 128);
        a.terms.insert(32, scalar(2.)?);
        a.terms.insert(128, scalar(3.)?);
        let out = bilinear(&a, &a, |x, y| {
            calls.set(calls.get() + 1);
            x.mul(y)
        })?;
        // (0,0), (0,32), (32,0), (32,32), (128,0), (0,128).
        assert_eq!(calls.get(), 6);
        assert_eq!(out.terms.len(), 3);
        assert_eq!(out.get(64).unwrap().to_scalar::<f64>()?, 4.);
        assert_eq!(out.get(128).unwrap().to_scalar::<f64>()?, 6.);
        Ok(())
    }
}
