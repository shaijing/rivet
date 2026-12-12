//! Grouped statistics and prefix products. All derivatives follow the same
//! logical grouping as the forward reduction, even for strided inputs.
use super::{Context, arithmetic::product, cast};
use crate::autograd::{VjpRule, graph::SavedTensor};
use crate::cpu_backend::{math::FloatElement, reductions::Aggregate};
use crate::{DType, Error, Result, Shape, Storage, Tensor, WithDType};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    Product,
    Cumprod,
    Variance,
    Std,
}

#[derive(Debug)]
struct Groups {
    kind: Kind,
    input: Arc<SavedTensor>,
    order: Box<[usize]>,
    output: Shape,
    width: usize,
    divisor: f64,
}

#[derive(Debug, Clone)]
pub(crate) struct StatisticsRule {
    groups: Arc<Groups>,
    seed: Option<Arc<SavedTensor>>,
}

impl Tensor {
    pub(crate) fn record_statistic(
        self,
        input: &Self,
        axes: &[usize],
        op: Aggregate,
        width: usize,
        correction: usize,
    ) -> Result<Self> {
        let kind = match op {
            Aggregate::Product => Kind::Product,
            Aggregate::Variance => Kind::Variance,
            Aggregate::Std => Kind::Std,
            _ => unreachable!("only product and moments use this rule"),
        };
        self.record_groups(input, axes, kind, width, correction)
    }

    pub(crate) fn record_cumprod(self, input: &Self, axis: usize) -> Result<Self> {
        self.record_groups(input, &[axis], Kind::Cumprod, input.dims()[axis], 0)
    }

    fn record_groups(
        self,
        input: &Self,
        axes: &[usize],
        kind: Kind,
        width: usize,
        correction: usize,
    ) -> Result<Self> {
        self.record_with_output([input], |output| {
            let order = (0..input.rank())
                .filter(|axis| !axes.contains(axis))
                .chain(axes.iter().copied())
                .collect();
            let op = match kind {
                Kind::Product => "prod",
                Kind::Cumprod => "cumprod",
                Kind::Variance => "var",
                Kind::Std => "std",
            };
            Ok(VjpRule::Statistics(StatisticsRule {
                groups: Arc::new(Groups {
                    kind,
                    input: input.save_value(op)?,
                    order,
                    output: output.shape().clone(),
                    width,
                    divisor: (width - correction) as f64,
                }),
                seed: None,
            }))
        })
    }
}

impl StatisticsRule {
    /// The Jacobian of a reverse node in its seed is the transpose of
    /// the original Jacobian. In x it is a symmetric Hessian contraction.
    pub(in crate::autograd) fn push(
        &self,
        node: &crate::autograd::graph::Node,
        position: usize,
        d: &Tensor,
    ) -> Result<Tensor> {
        let ctx = Context(node, d.requires_grad());
        if ctx.recording() {
            if position == 1 {
                return Self {
                    groups: self.groups.clone(),
                    seed: None,
                }
                .apply(0, d, &ctx);
            }
            return self.groups.compose(&ctx, d, self.seed.as_deref());
        }
        let pass = if position == 1 {
            Pass::Reverse
        } else if self.seed.is_some() {
            Pass::Curvature
        } else {
            Pass::Tangent
        };
        match d.dtype() {
            DType::F32 => self.groups.run::<f32>(
                pass,
                d,
                self.seed.as_deref().filter(|_| pass == Pass::Curvature),
            ),
            DType::F64 => self.groups.run::<f64>(
                pass,
                d,
                self.seed.as_deref().filter(|_| pass == Pass::Curvature),
            ),
            dtype => Err(Error::UnsupportedDTypeForOp {
                op: "statistics_jvp",
                dtype,
            }),
        }
    }

    pub(super) fn apply(
        &self,
        position: usize,
        grad: &Tensor,
        ctx: &Context<'_>,
    ) -> Result<Tensor> {
        // Differentiating J(x)^T g in g gives J(x) h, independent of g.
        let pass = if position == 1 {
            Pass::Tangent
        } else if self.seed.is_some() {
            Pass::Curvature
        } else {
            Pass::Reverse
        };
        // A pullback of the reverse node can still depend on the primal,
        // its original seed and the new direction. A single saved seed
        // cannot represent those dependencies for the next transform.
        if pass != Pass::Reverse && ctx.recording() {
            let seed = self.seed.as_deref().filter(|_| pass == Pass::Curvature);
            return self.groups.compose(ctx, grad, seed);
        }
        let value = match grad.dtype() {
            DType::F32 => self.groups.run::<f32>(pass, grad, self.seed.as_deref())?,
            DType::F64 => self.groups.run::<f64>(pass, grad, self.seed.as_deref())?,
            dtype => {
                return Err(Error::UnsupportedDTypeForOp {
                    op: "statistics_backward",
                    dtype,
                });
            }
        };
        if !ctx.recording() {
            return Ok(value);
        }
        let x = ctx.input(&self.groups.input, 0)?;
        value.record([&x, grad], || {
            Ok(VjpRule::Statistics(Self {
                groups: self.groups.clone(),
                seed: x
                    .requires_grad()
                    .then(|| grad.save_value("statistics_backward"))
                    .transpose()?,
            }))
        })
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Pass {
    Reverse,
    Curvature,
    Tangent,
}

fn saved<T: WithDType>(value: &SavedTensor) -> Result<&[T]> {
    let Storage::Cpu(data) = value.storage.as_ref();
    T::cpu_storage_as_slice(data)
}

impl Groups {
    // Differentiate J(x)^T g in its two arguments. For x we need
    // H(g·f)(x) h, and for g we need J(x) h. Keep the grouped layout
    // internal so the same expressions serve every axis and keepdim.
    fn compose(
        &self,
        ctx: &Context<'_>,
        grad: &Tensor,
        seed: Option<&SavedTensor>,
    ) -> Result<Tensor> {
        let scan = self.kind == Kind::Cumprod;
        let reduced = seed.is_none() && !scan;
        if grad.elem_count() == 0 {
            let shape = if reduced {
                &self.output
            } else {
                self.input.layout.shape()
            };
            return Tensor::zeros(shape, grad.dtype(), grad.device());
        }
        let rows = grad.elem_count() / self.width;
        let group = |v: &Tensor| {
            cast(
                &v.permute(&self.order)?.reshape([rows, self.width])?,
                DType::F64,
            )
        };
        let x = group(&ctx.input(&self.input, 0)?)?;
        let h = group(grad)?;
        let g = seed
            .map(|saved| {
                let v = ctx.input(saved, 1)?;
                if scan {
                    group(&v)
                } else {
                    cast(&v.reshape([rows, 1])?, DType::F64)
                }
            })
            .transpose()?;
        let value = match self.kind {
            Kind::Product | Kind::Cumprod => product_action(&x, &h, g.as_ref(), scan)?,
            Kind::Variance | Kind::Std => {
                moment_action(&x, &h, g.as_ref(), self.divisor, self.kind == Kind::Std)?
            }
        };
        let value = cast(&value, grad.dtype())?;
        if reduced {
            return value.reshape(&self.output);
        }
        let layout = self.input.layout.permute(&self.order)?;
        self.restore_order(value.reshape(layout.shape())?)
    }

    fn run<T: WithDType + FloatElement>(
        &self,
        pass: Pass,
        grad: &Tensor,
        inner: Option<&SavedTensor>,
    ) -> Result<Tensor> {
        let scan = self.kind == Kind::Cumprod;
        let reduced = pass == Pass::Tangent && !scan;
        if self.input.layout.elem_count() == 0 {
            let shape = if reduced {
                &self.output
            } else {
                self.input.layout.shape()
            };
            return Tensor::zeros(shape, grad.dtype(), grad.device());
        }
        let values = saved::<T>(&self.input)?;
        let layout = self.input.layout.permute(&self.order)?;
        let mut x = layout.strided_index().map(|i| values[i].to_f64());
        let shape = if reduced {
            &self.output
        } else {
            layout.shape()
        };
        let output = grad.with_cpu_storage_inner(|storage, incoming| {
            let data = T::cpu_storage_ref_as_slice(storage)?;
            let incoming_ordered = if scan || pass != Pass::Reverse {
                Some(incoming.permute(&self.order)?)
            } else {
                None
            };
            let mut outer = incoming_ordered
                .as_ref()
                .unwrap_or(incoming)
                .strided_index()
                .map(|i| data[i].to_f64());
            let inner_ordered = inner
                .filter(|_| scan)
                .map(|g| g.layout.permute(&self.order))
                .transpose()?;
            let mut weights = inner
                .map(|g| -> Result<_> {
                    let data = saved::<T>(g)?;
                    Ok(inner_ordered
                        .as_ref()
                        .unwrap_or(&g.layout)
                        .strided_index()
                        .map(move |i| data[i].to_f64()))
                })
                .transpose()?;
            let mut row = Vec::new();
            row.try_reserve_exact(self.width)
                .map_err(|_| Error::AllocationFailed {
                    bytes: self.width.saturating_mul(size_of::<Entry>()),
                    alignment: align_of::<Entry>(),
                })?;
            row.resize(self.width, Entry::default());
            Tensor::from_exact_writer(shape, grad.device(), |out| {
                for _ in 0..layout.elem_count() / self.width {
                    for (i, e) in row.iter_mut().enumerate() {
                        e.x = x.next().ok_or(Error::StorageOutOfBounds)?;
                        e.direction = if pass == Pass::Reverse {
                            0.
                        } else {
                            outer.next().ok_or(Error::StorageOutOfBounds)?
                        };
                        // A reduction is a scan with only its last seed set.
                        e.seed = if !scan && i + 1 != self.width {
                            0.
                        } else {
                            match pass {
                                Pass::Reverse => outer.next().ok_or(Error::StorageOutOfBounds)?,
                                Pass::Curvature => weights
                                    .as_mut()
                                    .and_then(Iterator::next)
                                    .ok_or(Error::StorageOutOfBounds)?,
                                Pass::Tangent => 0.,
                            }
                        };
                    }
                    match self.kind {
                        Kind::Product | Kind::Cumprod => products(&mut row, pass),
                        Kind::Variance | Kind::Std => {
                            moments(&mut row, pass, self.divisor, self.kind == Kind::Std)
                        }
                    }
                    let selected = if reduced {
                        &row[self.width - 1..]
                    } else {
                        &row
                    };
                    out.extend_exact(selected.iter().map(|e| T::from_f64(e.result.at(0))))?;
                }
                Ok(())
            })
        })?;
        if reduced {
            return Ok(output);
        }
        self.restore_order(output)
    }

    fn restore_order(&self, output: Tensor) -> Result<Tensor> {
        if self.order.iter().copied().eq(0..self.order.len()) {
            return Ok(output);
        }
        let mut inverse = vec![0; self.order.len()];
        for (i, &axis) in self.order.iter().enumerate() {
            inverse[axis] = i;
        }
        output.permute(&inverse)
    }
}

// Run the same division-free polynomial recurrences as products(), with
// all groups in a single column operation. Zero factors retain every mixed
// partial. Only the Hessian action needs to keep earlier prefix states.
fn product_action(x: &Tensor, h: &Tensor, g: Option<&Tensor>, scan: bool) -> Result<Tensor> {
    let width = x.dims()[1];
    let mut prefix = Tensor::ones([x.dims()[0], 1], x.dtype(), x.device())?;
    let mut tangent = prefix.zeros_like()?;
    let mut states = Vec::new();
    let mut columns = Vec::with_capacity(width);
    for i in 0..width {
        if g.is_some() {
            states.push((prefix.clone(), tangent.clone()));
            if i + 1 == width {
                break;
            }
        }
        let factor = x.narrow(1, i, 1)?;
        tangent = tangent
            .mul(&factor)?
            .add(&prefix.mul(&h.narrow(1, i, 1)?)?)?;
        if g.is_none() && scan {
            columns.push(tangent.clone());
        }
        if i + 1 != width {
            prefix = prefix.mul(&factor)?;
        }
    }
    if let Some(g) = g {
        let mut q = if scan {
            g.narrow(1, width - 1, 1)?
        } else {
            g.clone()
        };
        let mut dq = q.zeros_like()?;
        for (i, (p, dp)) in states.into_iter().enumerate().rev() {
            columns.push(dp.mul(&q)?.add(&p.mul(&dq)?)?);
            if i != 0 {
                let factor = x.narrow(1, i, 1)?;
                dq = dq.mul(&factor)?.add(&q.mul(&h.narrow(1, i, 1)?)?)?;
                q = q.mul(&factor)?;
                if scan {
                    q = q.add(&g.narrow(1, i - 1, 1)?)?;
                }
            }
        }
        columns.reverse();
    } else if !scan {
        return Ok(tangent);
    }
    Tensor::cat(&columns.iter().collect::<Vec<_>>(), 1)
}

// A common scale cancels algebraically for every positive choice, so
// freeze it as numerical metadata and keep the data path differentiable.
fn centered(v: &Tensor) -> Result<(Tensor, Tensor)> {
    let scale = crate::autograd::no_grad(|| {
        let max = v.abs()?.max_keepdim(1)?;
        // Like moments(), scale by powers of two so a large common
        // offset does not introduce rounding before the subtraction.
        max.with_cpu_storage_inner(|storage, layout| {
            let data = f64::cpu_storage_ref_as_slice(storage)?;
            let scales = layout.strided_index().map(|i| {
                if data[i] == 0. {
                    1.
                } else {
                    power_of_two(data[i])
                }
            });
            Tensor::from_exact_iter(scales, max.shape(), max.device())
        })
    })?;
    let scaled = v.broadcast_div(&scale)?;
    let shifted = scaled.broadcast_sub(&scaled.narrow(1, 0, 1)?)?;
    Ok((shifted.broadcast_sub(&shifted.mean_keepdim(1)?)?, scale))
}

fn moment_action(
    x: &Tensor,
    h: &Tensor,
    g: Option<&Tensor>,
    divisor: f64,
    std: bool,
) -> Result<Tensor> {
    let (d, hscale) = centered(h)?;
    if !std && let Some(g) = g {
        return d.broadcast_mul(&g.mul(&hscale)?.affine(2. / divisor, 0.)?);
    }
    let (c, scale) = centered(x)?;
    let dot = c.mul(&d)?.sum_keepdim(1)?;
    if !std {
        return dot.mul(&scale)?.mul(&hscale)?.affine(2. / divisor, 0.);
    }
    let squares = c.square()?.sum_keepdim(1)?;
    // Use the constant zero map at zero variance. Mask the denominator
    // before division to avoid a singular derivative on inactive lanes.
    let zero = squares.eq_scalar(0f64)?;
    let safe = zero.where_cond(&squares.ones_like()?, &squares)?;
    let sigma = safe.div_scalar(divisor)?.sqrt()?;
    let factor = hscale.div(&sigma)?.div_scalar(divisor)?;
    let result = if let Some(g) = g {
        let orthogonal = d.sub(&c.broadcast_mul(&dot.div(&safe)?)?)?;
        orthogonal.broadcast_mul(&factor.mul(g)?.div(&scale)?)?
    } else {
        dot.mul(&factor)?
    };
    zero.where_cond(&result.zeros_like()?, &result)
}

// Prefix and suffix products can exceed f64 even when their combination
// is small. Keep a separate binary exponent only outside a safe range for
// pairwise multiplication. A true zero must stay zero across such a prefix.
#[derive(Clone, Copy, Default)]
struct Wide {
    coefficient: f64,
    exponent: i64,
}

impl Wide {
    fn new(value: f64, exponent: i64) -> Self {
        if value == 0. || !value.is_finite() {
            return Self {
                coefficient: value,
                exponent: 0,
            };
        }
        if (1e-120..=1e120).contains(&value.abs()) {
            return Self {
                coefficient: value,
                exponent,
            };
        }
        let (coefficient, delta) = libm::frexp(value);
        Self {
            coefficient,
            exponent: exponent + i64::from(delta),
        }
    }

    fn at(self, exponent: i64) -> f64 {
        if self.exponent == exponent {
            return self.coefficient;
        }
        libm::scalbn(
            self.coefficient,
            (self.exponent - exponent).clamp(-2048, 2048) as i32,
        )
    }
}

impl std::ops::Mul for Wide {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.coefficient * rhs.coefficient,
            self.exponent + rhs.exponent,
        )
    }
}

impl std::ops::Add for Wide {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        if self.coefficient == 0. {
            return rhs;
        }
        if rhs.coefficient == 0. {
            return self;
        }
        let exponent = self.exponent.max(rhs.exponent);
        Self::new(self.at(exponent) + rhs.at(exponent), exponent)
    }
}

// Reuse one row across groups. The prefix slots hold the accumulated
// polynomial and its directional derivative until the reverse sweep.
#[derive(Clone, Copy, Default)]
struct Entry {
    x: f64,
    direction: f64,
    seed: f64,
    result: Wide,
    tangent: Wide,
}

fn products(row: &mut [Entry], pass: Pass) {
    let (mut prefix, mut tangent) = (Wide::new(1., 0), Wide::default());
    for e in row.iter_mut() {
        e.result = prefix;
        e.tangent = tangent;
        let x = Wide::new(e.x, 0);
        if pass != Pass::Reverse {
            tangent = tangent * x + prefix * Wide::new(e.direction, 0);
        }
        prefix = prefix * x;
        if pass == Pass::Tangent {
            e.result = tangent;
        }
    }
    if pass == Pass::Tangent {
        return;
    }
    // q_i = g_i + x_(i+1) q_(i+1); dx_i = prefix_i q_i.
    // Differentiating both recurrences gives the Hessian action without
    // dividing by any input, including groups with two or more zeros.
    let (mut q, mut dq) = (Wide::default(), Wide::default());
    for e in row.iter_mut().rev() {
        q = q + Wide::new(e.seed, 0);
        let x = Wide::new(e.x, 0);
        if pass == Pass::Curvature {
            e.result = e.tangent * q + e.result * dq;
            dq = dq * x + q * Wide::new(e.direction, 0);
        } else {
            e.result = e.result * q;
        }
        q = q * x;
    }
}

fn power_of_two(max: f64) -> f64 {
    f64::from_bits(max.to_bits() & 0x7ff0_0000_0000_0000).max(f64::MIN_POSITIVE)
}

fn moments(row: &mut [Entry], pass: Pass, divisor: f64, std: bool) {
    // Center after power-of-two scaling and subtract a common origin before
    // averaging. The mean itself need not be representable in the input dtype.
    let seed = row.last().expect("nonempty group").seed;
    let scale = power_of_two(row.iter().fold(0f64, |m, e| m.max(e.x.abs())));
    let hscale = if pass == Pass::Reverse {
        1.
    } else {
        power_of_two(row.iter().fold(0f64, |m, e| m.max(e.direction.abs())))
    };
    let origin = row[0].x / scale;
    let h0 = row[0].direction / hscale;
    let (mut center, mut hcenter) = (0., 0.);
    for (i, e) in row.iter_mut().enumerate() {
        e.x = e.x / scale - origin;
        e.direction = e.direction / hscale - h0;
        center += (e.x - center) / (i + 1) as f64;
        hcenter += (e.direction - hcenter) / (i + 1) as f64;
    }
    let mut projection = 0.;
    let mut squares = 0.;
    for e in row.iter_mut() {
        e.x -= center;
        e.direction -= hcenter;
        squares += e.x * e.x;
        projection += e.x * e.direction;
    }
    if std && squares == 0. {
        for e in row {
            e.result = Wide::default();
        }
        return;
    }
    let sigma = (squares / divisor).sqrt();
    if pass == Pass::Tangent {
        let value = if std {
            product([projection, hscale], [divisor, sigma])
        } else {
            product([2., projection, scale, hscale], [divisor])
        };
        row[row.len() - 1].result = Wide::new(value, 0);
        return;
    }
    for e in row {
        let value = match (std, pass) {
            (false, Pass::Reverse) => product([2., seed, e.x, scale], [divisor]),
            (false, Pass::Curvature) => product([2., seed, e.direction, hscale], [divisor]),
            (true, Pass::Reverse) => product([seed, e.x], [divisor, sigma]),
            (true, Pass::Curvature) => product(
                [seed, hscale, e.direction - e.x * projection / squares],
                [divisor, scale, sigma],
            ),
            (_, Pass::Tangent) => unreachable!("one tangent per group"),
        };
        e.result = Wide::new(value, 0);
    }
}

impl StatisticsRule {
    pub(in crate::autograd) fn inspection(&self) -> (&'static str, usize) {
        use crate::autograd::inspection::saved_bytes;

        let name = match self.groups.kind {
            Kind::Product => "prod",
            Kind::Cumprod => "cumprod",
            Kind::Variance => "var",
            Kind::Std => "std",
        };
        (
            name,
            saved_bytes([Some(&self.groups.input), self.seed.as_deref()]),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::Wide;

    #[test]
    fn recover_after_out_of_range_intermediates() {
        let big = Wide::new(1e300, 0);
        let tiny = Wide::new(1e-300, 0);
        let zero = Wide::default();
        assert_eq!((big * big * zero).at(0), 0.);
        assert!(((big * big * tiny).at(0) / 1e300 - 1.).abs() < 1e-15);
        assert!(((tiny * tiny * big).at(0) / 1e-300 - 1.).abs() < 1e-15);
        assert_eq!((tiny + big).at(0), 1e300);
    }
}
