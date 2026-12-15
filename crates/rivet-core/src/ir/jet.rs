//! Taylor-mode transform of a pure scalar or array program. The lowered
//! result is ordinary SSA, so all its coefficient slots can be differentiated.
//! A missing positive-degree term denotes an exact structural zero.
use super::{Expr, Primitive, Program, TensorSpec, linear::nonlinear, make_ir};
use crate::ops::trace::{Source, Trace};
use crate::{Error, Result, Special, Tensor};
use std::collections::HashMap;

fn invalid(reason: &'static str) -> Error {
    Error::InvalidArgument { op: "jet", reason }
}
type Term = Option<Expr>;

/// Compute a degree-K expansion with one primal trace. Series are grouped
/// by input, then by increasing order. Outputs follow the same convention.
/// With factorial_scaled, slot k is the kth derivative. Otherwise it is
/// the coefficient of t^k, i.e. the derivative divided by k!.
pub fn jet(
    f: impl FnOnce(&[Expr]) -> Result<Vec<Expr>>,
    primals: &[Tensor],
    series: &[Vec<Tensor>],
    factorial_scaled: bool,
) -> Result<(Vec<Tensor>, Vec<Vec<Tensor>>)> {
    if primals.is_empty() || primals.len() != series.len() {
        return Err(invalid(
            "expected one series per primal and at least one primal",
        ));
    }
    let order = series[0].len();
    let specs = primals.iter().map(TensorSpec::of).collect::<Vec<_>>();
    for (s, coefficients) in specs.iter().zip(series) {
        if coefficients.len() != order {
            return Err(invalid("inconsistent Taylor orders"));
        }
        for t in coefficients {
            s.check(t)?
        }
    }
    let p = make_ir(f, &specs)?;
    let inputs = primals
        .iter()
        .chain(series.iter().flatten())
        .cloned()
        .collect::<Vec<_>>();
    let mut outputs = p.jet(order, factorial_scaled)?.run(&inputs)?;
    let mut coefficients = outputs.split_off(p.body.outputs.len()).into_iter();
    let per_output = (0..outputs.len())
        .map(|_| coefficients.by_ref().take(order).collect())
        .collect();
    Ok((outputs, per_output))
}

/// Taylor coefficients without factorial scaling.
pub fn jet2(
    f: impl FnOnce(&[Expr]) -> Result<Vec<Expr>>,
    primals: &[Tensor],
    series: &[Vec<Tensor>],
) -> Result<(Vec<Tensor>, Vec<Vec<Tensor>>)> {
    jet(f, primals, series, false)
}

fn add(total: &mut Term, value: Expr) -> Result<()> {
    *total = Some(if let Some(prev) = total.take() {
        prev.add(&value)?
    } else {
        value
    });
    Ok(())
}
fn scaled(value: Expr, factor: f64) -> Result<Expr> {
    if factor == 1. {
        return Ok(value);
    }
    let c = value.scalar(factor)?;
    value.mul(&c)
}
fn dense(term: Term, primal: &Expr) -> Result<Expr> {
    match term {
        Some(t) if t.spec() == primal.spec() => Ok(t),
        Some(t) => t.broadcast_as(&primal.spec().shape),
        None => primal.zeros_like(),
    }
}

// Slope expressions can depend on previous coefficients of their own
// output. They only request strictly lower orders at a nonlinear boundary.
struct Node {
    op: Option<Primitive>,
    args: Vec<usize>,
    terms: Vec<Term>,
    slopes: Vec<Option<usize>>,
}

// A coefficient graph may revisit the same two neighbors (sin/cos,
// Bessel recurrences) or normalized inputs (hypot and atan2). Intern
// these pure expressions before expanding them into higher orders.
// Static attributes are part of identity, including signed zero.
#[derive(PartialEq, Eq, Hash)]
enum Shared {
    Literal(u64, crate::DType),
    Unary(&'static str, usize),
    Power(u64, usize),
    Binary(&'static str, usize, usize),
    Special(Special, usize),
}

fn shared_key(op: &Primitive, args: &[usize]) -> Option<Shared> {
    use Primitive::*;
    Some(match (op, args) {
        (Scalar(f, d), []) => Shared::Literal(f.to_bits(), *d),
        (Special(s), [a]) => Shared::Special(*s, *a),
        (Powf(n), [a]) => Shared::Power(n.to_bits(), *a),
        (
            Neg | Sin | Cos | Log1p | Expm1 | Asin | Acos | Atan | Sinh | Cosh | Asinh | Acosh
            | Atanh | Deg2Rad | Rad2Deg | Softplus | Exp | Log | Sqrt | Sigmoid | Tanh
            | StopGradient,
            [a],
        ) => Shared::Unary(op.name(), *a),
        (Add | Sub | Mul | Div | Pow | Hypot | Atan2, [a, b]) => Shared::Binary(op.name(), *a, *b),
        _ => return None,
    })
}

struct Expansion<'a> {
    anchor: &'a Expr,
    scaled: bool,
    nodes: Vec<Node>,
    shared: HashMap<Shared, usize>,
}

/// Reuse the Taylor expansion's node cache for coefficient expressions.
struct JetTrace<'a, 'b> {
    expansion: &'a mut Expansion<'b>,
    args: &'a [usize],
    output: usize,
}

impl Trace for JetTrace<'_, '_> {
    type Value = usize;
    fn read(&self, source: Source) -> Result<usize> {
        Ok(match source {
            Source::Input(j) => self.args[j],
            Source::Output => self.output,
        })
    }
    fn bind(&mut self, op: Primitive, args: &[&usize]) -> Result<usize> {
        self.expansion.bind(op, args.iter().map(|&&v| v).collect())
    }
}

impl Expansion<'_> {
    fn primal(&self, id: usize) -> &Expr {
        self.nodes[id].terms[0].as_ref().expect("primal slot")
    }
    fn input(&mut self, x: &Expr, series: &[Expr]) -> usize {
        let id = self.nodes.len();
        self.nodes.push(Node {
            op: None,
            args: vec![],
            terms: std::iter::once(x)
                .chain(series)
                .cloned()
                .map(Some)
                .collect(),
            slopes: vec![],
        });
        id
    }
    fn bind(&mut self, op: Primitive, args: Vec<usize>) -> Result<usize> {
        let key = shared_key(&op, &args);
        if let Some(key) = &key
            && let Some(&id) = self.shared.get(key)
        {
            return Ok(id);
        }
        let id = self.nodes.len();
        let y = self.anchor.bind(
            op.clone(),
            &args.iter().map(|&a| self.primal(a)).collect::<Vec<_>>(),
        )?;
        if let Some(key) = key {
            self.shared.insert(key, id);
        }
        self.nodes.push(Node {
            slopes: vec![None; args.len()],
            op: Some(op),
            args,
            terms: vec![Some(y)],
        });
        Ok(id)
    }
    fn term(&mut self, id: usize, n: usize) -> Result<Term> {
        while self.nodes[id].terms.len() <= n {
            let k = self.nodes[id].terms.len();
            let t = self.next(id, k)?;
            self.nodes[id].terms.push(t);
        }
        Ok(self.nodes[id].terms[n].clone())
    }
    fn slope(&mut self, id: usize, pos: usize) -> Result<usize> {
        if let Some(s) = self.nodes[id].slopes[pos] {
            return Ok(s);
        }
        let op = self.nodes[id].op.clone().expect("operator");
        let args = self.nodes[id].args.clone();
        let input = self.primal(args[0]).spec().clone();
        let slope = match op {
            Primitive::Exp => id,
            Primitive::Sigmoid => {
                // 1 - σ(x) loses its tail in floating point. Use σ(-x)
                // for the constant and -σ(x)_k for higher coefficients.
                let complement = self.primal(args[0]).neg()?.sigmoid()?;
                let j = self.nodes.len();
                self.nodes.push(Node {
                    op: Some(Primitive::Neg),
                    args: vec![id],
                    terms: vec![Some(complement)],
                    slopes: vec![None],
                });
                self.bind(Primitive::Mul, vec![id, j])?
            }
            _ => {
                let mut trace = JetTrace {
                    expansion: self,
                    args: &args,
                    output: id,
                };
                nonlinear::coefficient(&mut trace, &op, pos, &input)?
            }
        };
        self.nodes[id].slopes[pos] = Some(slope);
        Ok(slope)
    }
    // Multiplication of truncated polynomials. In derivative coordinates
    // the n-th product term has binomial weights, avoiding a k! conversion.
    fn product(
        &mut self,
        op: Primitive,
        a: usize,
        b: usize,
        n: usize,
        skip_constant: bool,
    ) -> Result<Term> {
        let mut total = None;
        let mut weight = 1.;
        for k in 0..=n {
            if !(skip_constant && k == 0)
                && let Some(x) = self.term(a, k)?
                && let Some(y) = self.term(b, n - k)?
            {
                add(&mut total, scaled(x.bind(op.clone(), &[&x, &y])?, weight)?)?
            }
            if self.scaled {
                weight *= (n - k) as f64 / (k + 1) as f64;
            }
        }
        Ok(total)
    }
    fn chain(&mut self, id: usize, n: usize) -> Result<Term> {
        // (f(x))' = sum_i x_i' * partial_i f. The n-th output requires
        // only orders 0..n-1 of each coefficient. No Jacobian is formed.
        let mut total = None;
        for pos in 0..self.nodes[id].args.len() {
            let x = self.nodes[id].args[pos];
            let mut choose = 1.;
            for k in 1..=n {
                if let Some(dx) = self.term(x, k)? {
                    let slope = self.slope(id, pos)?;
                    if let Some(c) = self.term(slope, n - k)? {
                        let weight = if self.scaled {
                            choose
                        } else {
                            k as f64 / n as f64
                        };
                        add(&mut total, scaled(dx.mul(&c)?, weight)?)?;
                    }
                }
                if self.scaled {
                    choose *= (n - k) as f64 / k as f64
                }
            }
        }
        Ok(total)
    }
    fn next(&mut self, id: usize, n: usize) -> Result<Term> {
        use Primitive::*;
        let op = self.nodes[id].op.clone().expect("inputs supply all terms");
        let args = self.nodes[id].args.clone();
        use super::JetRule as J;
        let val = match op.rule().jet {
            J::Zero => None,
            J::Chain if matches!(op, WhereCond) => {
                let yes = self.term(args[1], n)?;
                let no = self.term(args[2], n)?;
                if yes.is_none() && no.is_none() {
                    return Ok(None);
                }
                let a = dense(yes, self.primal(args[1]))?;
                let b = dense(no, self.primal(args[2]))?;
                Some(self.primal(args[0]).where_cond(&a, &b)?)
            }
            J::Chain if matches!(op, Powf(0.)) => None,
            J::Chain if matches!(op, Powf(1.)) => self.term(args[0], n)?,
            J::Sum => {
                let lhs = self.term(args[0], n)?;
                let rhs = self.term(args[1], n)?;
                if lhs.is_none() && rhs.is_none() {
                    return Ok(None);
                }
                let a = dense(lhs, self.primal(args[0]))?;
                let b = dense(rhs, self.primal(args[1]))?;
                Some(a.bind(op, &[&a, &b])?)
            }
            J::Product => self.product(op, args[0], args[1], n, false)?,
            J::Quotient => {
                // Recover the unknown order in denominator * quotient.
                let rest = self.product(Mul, args[1], id, n, true)?;
                let top = self.term(args[0], n)?;
                if rest.is_none() && top.is_none() {
                    return Ok(None);
                }
                let mut numerator = dense(top, self.primal(args[0]))?;
                if let Some(rest) = rest {
                    numerator = numerator.sub(&rest)?
                }
                Some(numerator.div(self.primal(args[1]))?)
            }
            J::Linear => self
                .term(args[0], n)?
                .map(|d| d.bind(op, &[&d]))
                .transpose()?,
            J::Guard => self.term(args[1], n)?,
            J::Chain if matches!(op, Min(..) | Max(..)) => {
                let (Min(axes, keep) | Max(axes, keep)) = op else {
                    unreachable!()
                };
                self.chain(id, n)?.map(|v| v.sum(&axes, keep)).transpose()?
            }
            J::Chain => self.chain(id, n)?,
            J::Unsupported if matches!(op, Factor(_) | FactorJvp(_) | FactorVjp(_)) => {
                return Err(invalid("no matrix series rule"));
            }
            J::Unsupported => return Err(invalid("Taylor series for loops are unsupported")),
            J::Inline | J::Branch | J::Custom => return Err(invalid("missing region series")),
        };
        val.map(|x| dense(Some(x), self.primal(id))).transpose()
    }
}

impl Expansion<'_> {
    /// Build a flat argument vector for the transformed callee. A branch
    /// receives the original selector; only the selected result propagates.
    fn branch(&mut self, id: usize, region: &super::Branch, order: usize) -> Result<()> {
        let ids = self.nodes[id].args.clone();
        let mut actual = ids
            .iter()
            .map(|&j| self.primal(j).clone())
            .collect::<Vec<_>>();
        for &arg in &ids[1..] {
            for k in 1..=order {
                let x = self.term(arg, k)?;
                actual.push(dense(x, self.primal(arg))?);
            }
        }
        let arms = region
            .branches()
            .iter()
            .map(|p| p.jet(order, self.scaled))
            .collect::<Result<Vec<_>>>()?;
        let args = actual.iter().collect::<Vec<_>>();
        for k in 1..=order {
            let parts = arms
                .iter()
                .map(|p| p.pruned_outputs(&[p.outputs()[k]]))
                .collect();
            let term = self
                .anchor
                .bind(Primitive::Branch(region.derive(parts)?), &args)?;
            self.nodes[id].terms.push(Some(term));
        }
        Ok(())
    }

    /// Differentiate a custom tangent program, not the value implementation.
    /// Its already checked local map acts on x'(t) as another polynomial.
    fn custom(
        &mut self,
        id: usize,
        rule: &super::linear::CustomDerivative,
        order: usize,
    ) -> Result<()> {
        let ids = self.nodes[id].args.clone();
        let args = &ids[1..];
        let mut specs = args
            .iter()
            .map(|&j| self.primal(j).spec().clone())
            .collect::<Vec<_>>();
        let n = specs.len();
        specs.extend_from_within(..);
        let tangent = make_ir(
            |xs| {
                let mut total = None;
                for i in 0..n {
                    add(&mut total, rule.jet_term(&xs[..n], i, &xs[n + i])?)?;
                }
                Ok(vec![
                    total.ok_or_else(|| invalid("empty custom derivative"))?,
                ])
            },
            &specs,
        )?;
        let mut actual = args
            .iter()
            .map(|&x| self.primal(x).clone())
            .collect::<Vec<_>>();
        for &x in args {
            let first = self.term(x, 1)?;
            actual.push(dense(first, self.primal(x))?);
        }
        for shift in [0, 1] {
            for &x in args {
                for k in 1..order {
                    let term = self.term(x, k + shift)?;
                    let factor = if shift == 1 && !self.scaled {
                        (k + 1) as f64
                    } else {
                        1.
                    };
                    actual.push(scaled(dense(term, self.primal(x))?, factor)?);
                }
            }
        }
        for (k, t) in tangent
            .jet(order - 1, self.scaled)?
            .replay(&actual)?
            .into_iter()
            .enumerate()
        {
            self.nodes[id].terms.push(Some(scaled(
                t,
                if self.scaled { 1. } else { 1. / (k + 1) as f64 },
            )?));
        }
        Ok(())
    }
}

impl Program {
    /// Transform a program once into a truncated Taylor evaluator.
    /// Flat slots are primals followed by one series per primal in order.
    /// Output slots use the same grouping. A zero-order jet is the primal.
    pub fn jet(&self, order: usize, factorial_scaled: bool) -> Result<Self> {
        if self
            .body
            .steps
            .iter()
            .any(|s| s.op.rule().jet == super::JetRule::Inline)
        {
            return self.inline_remat()?.jet(order, factorial_scaled);
        }

        if order == 0 {
            return Ok(self.clone());
        }
        let n = self.body.inputs.len();
        if n == 0 {
            return Err(invalid("expected at least one Taylor input"));
        }
        let slots = order
            .checked_add(1)
            .and_then(|k| k.checked_mul(n))
            .ok_or(Error::ShapeElementCountOverflow)?;
        let mut specs = Vec::new();
        specs
            .try_reserve_exact(slots)
            .map_err(|_| Error::ShapeElementCountOverflow)?;
        specs.extend_from_slice(&self.body.inputs);
        for spec in &self.body.inputs {
            specs.extend(std::iter::repeat_n(spec.clone(), order));
        }
        let result = make_ir(
            |args| {
                let mut expansion = Expansion {
                    anchor: &args[0],
                    scaled: factorial_scaled,
                    nodes: vec![],
                    shared: HashMap::new(),
                };
                let mut vars = Vec::with_capacity(self.body.uses.len());
                for (v, terms) in args[..n].iter().zip(args[n..].chunks_exact(order)) {
                    vars.push(expansion.input(v, terms));
                }
                for step in &self.body.steps {
                    let ids = step.args.iter().map(|&j| vars[j]).collect();
                    let id = expansion.bind(step.op.clone(), ids)?;
                    match (step.op.rule().jet, &step.op) {
                        (super::JetRule::Branch, Primitive::Branch(region)) => {
                            expansion.branch(id, region, order)?
                        }
                        (super::JetRule::Custom, Primitive::Custom(rule)) => {
                            expansion.custom(id, rule, order)?
                        }
                        _ => {
                            expansion.term(id, order)?;
                        }
                    }
                    vars.push(id);
                }
                let mut ys = self
                    .body
                    .outputs
                    .iter()
                    .map(|&j| expansion.primal(vars[j]).clone())
                    .collect::<Vec<_>>();
                for &j in &self.body.outputs {
                    let id = vars[j];
                    for k in 1..=order {
                        let term = expansion.term(id, k)?;
                        ys.push(dense(term, expansion.primal(id))?);
                    }
                }
                Ok(ys)
            },
            &specs,
        )?
        .pruned();

        Ok(result)
    }
}
