use crate::tensor::ad::jet::{
    Polynomial,
    recurrences::{accumulate, reachable},
};
use crate::tensor::ad::rules::*;
use crate::{MatrixSide, TriangularOptions};

macro_rules! bilinear {
    ($($id:ident: $ty:ty;)+) => {$(
        rule!(Bilinear, $id(2,$ty), |[x,y],[dx,dy],a,z|{
            let (u,v)=(x.clone(),y.clone());
            dx.through(x,move |d|bind(p::$id,[d,&v],a))?
                .add(dy.through(y,move |d|bind(p::$id,[&u,d],a))?)
        });
    )+};
}
bilinear! {
    Outer: ();
    Cross: usize;
    TensordotAxes: usize;
    BatchMv: bool;
    SymmetricMatmul: bool;
    SymmetricMatmulWithSide: (bool,MatrixSide);
    SymmetricMv: bool;
}
rule!(
    Bilinear,
    Tensordot(2, (&[isize], &[isize])),
    |[x, y], [dx, dy], a, z| {
        let (u, v) = (x.clone(), y.clone());
        let axes = (a.0.to_vec(), a.1.to_vec());
        let other = axes.clone();
        dx.through(x, move |d| d.tensordot(&v, &axes.0, &axes.1))?
            .add(dy.through(y, move |d| u.tensordot(d, &other.0, &other.1))?)
    }
);

fn symmetric(x: &Tensor, upper: bool) -> Result<Tensor> {
    if upper {
        x.triu(0)?.add(&x.triu(1)?.t()?)
    } else {
        x.tril(0)?.add(&x.tril(-1)?.t()?)
    }
}
pub(super) fn update(c: &Tensor, p: Tensor, alpha: f64, beta: f64) -> Result<Tensor> {
    if alpha == 0. {
        return c.affine(beta, 0.);
    }
    let term = p.affine(alpha, 0.)?;
    if beta == 0. {
        Ok(term)
    } else {
        term.add(&c.affine(beta, 0.)?)
    }
}
fn gram(a: &Tensor, b: &Tensor, transpose: bool) -> Result<Tensor> {
    if transpose {
        a.t()?.matmul(b)
    } else {
        a.matmul(&b.t()?)
    }
}
formula!(Gram(1, bool), |[x], a| gram(x, x, a));
formula!(Addmv(3, (f64, f64)), |[c, x, y], a| update(
    c,
    x.mv(y)?,
    a.0,
    a.1
));
formula!(Addr(3, (f64, f64)), |[c, x, y], a| update(
    c,
    x.outer(y)?,
    a.0,
    a.1
));
formula!(BatchAddmv(3, (f64, f64, bool)), |[c, x, y], a| update(
    c,
    x.batch_mv(y, a.2)?,
    a.0,
    a.1
));
formula!(Baddbmm(3, (f64, f64)), |[c, x, y], a| update(
    c,
    x.broadcast_matmul(y)?,
    a.0,
    a.1
));
formula!(Addbmm(3, (f64, f64)), |[c, x, y], a| {
    let p = x.broadcast_matmul(y)?;
    let axes: Vec<_> = (0..p.rank() as isize - 2).collect();
    update(c, p.sum_dims(&axes, false)?, a.0, a.1)
});
formula!(SymmetricRank1Update(2, (f64, f64, bool)), |[c, x], a| {
    update(&symmetric(c, a.2)?, x.outer(x)?, a.0, a.1)
});
formula!(SymmetricRank2Update(3, (f64, f64, bool)), |[c, x, y], a| {
    let p = x.outer(y)?;
    update(&symmetric(c, a.2)?, p.add(&p.t()?)?, a.0, a.1)
});
formula!(GramUpdate(2, (bool, f64, f64, bool)), |[c, x], a| update(
    &symmetric(c, a.3)?,
    x.gram(a.0)?,
    a.1,
    a.2
));
formula!(
    SymmetricRank2kUpdate(3, (bool, f64, f64, bool)),
    |[c, x, y], a| {
        let p = gram(x, y, a.0)?;
        update(&symmetric(c, a.3)?, p.add(&p.t()?)?, a.1, a.2)
    }
);

fn options(a: (bool, bool)) -> TriangularOptions {
    TriangularOptions {
        upper: a.0,
        unit_diagonal: a.1,
        ..Default::default()
    }
}
fn triangle(x: &Tensor, a: TriangularOptions) -> Result<Tensor> {
    let offset = isize::from(a.unit_diagonal);
    let v = if a.upper {
        x.triu(offset)?
    } else {
        x.tril(-offset)?
    };
    if a.transpose { v.t() } else { Ok(v) }
}
fn multiply(a: &Tensor, b: &Tensor, side: MatrixSide, vector: bool) -> Result<Tensor> {
    match (side, vector) {
        (MatrixSide::Left, false) => a.broadcast_matmul(b),
        (MatrixSide::Right, false) => b.broadcast_matmul(a),
        (MatrixSide::Left, true) => a.batch_mv(b, false),
        (MatrixSide::Right, true) => a.batch_mv(b, true),
    }
}
fn tri_product(x: &Tensor, y: &Tensor, a: TriangularOptions) -> Result<Tensor> {
    let mut m = triangle(x, a)?;
    if a.unit_diagonal {
        let n = x.dim(0)?;
        m = m.add(&Tensor::eye(n, n, 0, x.dtype(), x.device())?)?;
    }
    multiply(&m, y, a.side, y.rank() == 1)
}
formula!(TriangularMatmul(2, (bool, bool)), |[x, y], a| tri_product(
    x,
    y,
    options(a)
));
formula!(TriangularMv(2, (bool, bool)), |[x, y], a| tri_product(
    x,
    y,
    options(a)
));
formula!(
    TriangularMatmulWithOptions(2, TriangularOptions),
    |[x, y], a| tri_product(x, y, a)
);

// Differentiate A Z = B (or Z A = B) and solve for dZ with the same A.
macro_rules! solve {
    ($id:ident,$ty:ty,|$a:ident,$y:ident| $opts:expr,$vector:expr) => {
        impl JetRule<p::$id, [&Tensor; 2], $ty> for Recurrence {
            fn apply_jet(
                op: p::$id,
                [x, $y]: [&Tensor; 2],
                $a: $ty,
                f: TransformFrame,
                k: usize,
            ) -> Result<Tensor> {
                Context::with_parent(|| {
                    let opts: Option<TriangularOptions> = $opts;
                    let vector = $vector;
                    let mut lhs = Polynomial::read(x, f, k);
                    let rhs = Polynomial::read($y, f, k);
                    let mut z = Polynomial::new(bind(op, [&lhs.base, &rhs.base], $a)?, k);
                    let side = if let Some(t) = opts {
                        for d in lhs.terms.values_mut() {
                            *d = triangle(d, t)?
                        }
                        t.side
                    } else {
                        MatrixSide::Left
                    };
                    // A0 Zn = Bn - sum_{j>0} Aj Z(n-j).
                    for n in jet::recurrences::quotient_degrees(&rhs, &lhs) {
                        let rest =
                            product_at(n, 1..n + 1, &lhs, &z, |m, v| multiply(m, v, side, vector))?;
                        let residual = difference(rhs.get(n), rest)?;
                        z.put(
                            n,
                            residual
                                .map(|r| bind(op, [&lhs.base, &r], $a))
                                .transpose()?,
                        );
                    }
                    z.finish(f)
                })
            }
        }
        rule!(Custom, $id(2, $ty), |[x, $y], [dx, dy], $a, z| {
            let opts: Option<TriangularOptions> = $opts;
            let vector = $vector;
            let solution = z.clone();
            let lhs = x.clone();
            let matrix = dx.through(x, move |d| {
                let (m, side) = match opts {
                    Some(t) => (triangle(d, t)?, t.side),
                    None => (d.clone(), MatrixSide::Left),
                };
                let rhs = multiply(&m, &solution, side, vector)?.neg()?;
                bind(p::$id, [&lhs, &rhs], $a)
            })?;
            let lhs = x.clone();
            matrix.add(dy.through($y, move |d| bind(p::$id, [&lhs, d], $a))?)
        });
    };
}
solve!(Solve, (), |a, y| None, y.rank() == 1);
solve!(
    TriangularSolve,
    (bool, bool),
    |a, y| Some(options(a)),
    y.rank() == 1
);
solve!(
    TriangularSolveWithOptions,
    TriangularOptions,
    |a, y| Some(a),
    y.rank() == 1
);
solve!(
    BatchTriangularSolve,
    TriangularOptions,
    |a, y| Some(a),
    false
);
solve!(
    BatchTriangularSolveVector,
    TriangularOptions,
    |a, y| Some(a),
    true
);

rule!(Custom, Inv(1, ()), |[x], [dx], a, z| {
    let inv = z.clone();
    dx.through(x, move |d| inv.matmul(d)?.matmul(&inv)?.neg())
});
rule!(Custom, Det(1, ()), |[x], [dx], a, z| {
    // Multilinearity in the rows remains valid at singular matrices.
    let matrix = x.clone();
    dx.through(x, move |d| {
        let mut out = Tensor::zeros((), d.dtype(), d.device())?;
        for i in 0..d.dim(0)? {
            let row = d.narrow(0, i, 1)?;
            out = out.add(&matrix.slice_scatter(&row, 0, i)?.det()?)?;
        }
        Ok(out)
    })
});
// Keep the projections in traceable matrix primitives. Selecting both
// triangles also prevents NaNs in discarded entries from leaking into sums.
fn on_diagonal(x: &Tensor) -> Result<Tensor> {
    x.tril(0)?.triu(0)
}
fn diagonal_matrix(x: &Tensor) -> Result<Tensor> {
    let n = x.dim(0)?;
    on_diagonal(&x.broadcast_as([n, n])?)
}
fn symmetric_pull(x: &Tensor) -> Result<Tensor> {
    x.tril(0)?.add(&x.t()?.tril(-1)?)
}
fn left_trans(l: &Tensor, x: &Tensor, unit: bool) -> Result<Tensor> {
    l.triangular_solve_with_options(
        x,
        TriangularOptions {
            transpose: true,
            unit_diagonal: unit,
            ..Default::default()
        },
    )
}
fn right_trans(r: &Tensor, x: &Tensor) -> Result<Tensor> {
    r.triangular_solve_with_options(
        x,
        TriangularOptions {
            transpose: true,
            upper: true,
            side: MatrixSide::Right,
            ..Default::default()
        },
    )
}
fn phi(x: &Tensor) -> Result<Tensor> {
    x.tril(-1)?.add(&on_diagonal(x)?.affine(0.5, 0.)?)
}
rule!(Custom, Cholesky(1, ()), |[x], [dx], a, z| {
    let l = z.clone();
    dx.paired(x, move |d, pull| {
        if pull {
            let g = phi(&l.t()?.matmul(d)?)?;
            let y = left_trans(&l, &g, false)?;
            return symmetric_pull(&left_trans(&l, &y.t()?, false)?.t()?);
        }
        let left = l.triangular_solve(&symmetric(d, false)?, false, false)?;
        let inner = l.triangular_solve(&left.t()?, false, false)?.t()?;
        let phi = phi(&inner)?;
        l.matmul(&phi)
    })
});

// For a wide matrix the first k columns determine Q. The remaining
// columns contribute only to R.
fn qr(d: &Tensor, q: &Tensor, r: &Tensor) -> Result<(Tensor, Tensor)> {
    let k = r.dim(0)?;
    let opts = TriangularOptions {
        upper: true,
        side: MatrixSide::Right,
        ..Default::default()
    };
    let y = r
        .narrow(1, 0, k)?
        .triangular_solve_with_options(&d.narrow(1, 0, k)?, opts)?;
    let b = q.t()?.matmul(&y)?;
    let lower = b.tril(-1)?;
    let rotation = lower.sub(&lower.t()?)?;
    let dq = y.sub(&q.matmul(&b.sub(&rotation)?)?)?;
    let dr = q.t()?.matmul(d)?.sub(&rotation.matmul(r)?)?;
    Ok((dq, dr))
}
fn gaps(s: &Tensor) -> Result<Tensor> {
    let n = s.dim(0)?;
    let eye = on_diagonal(&Tensor::ones([n, n], s.dtype(), s.device())?)?;
    let diff = s.unsqueeze(0)?.broadcast_sub(&s.unsqueeze(1)?)?;
    diff.add(&eye)?.recip()?.sub(&eye)
}
fn eigh(d: &Tensor, s: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor)> {
    let b = v.t()?.matmul(&symmetric(d, false)?)?.matmul(v)?;
    Ok((on_diagonal(&b)?.sum(0)?, v.matmul(&b.mul(&gaps(s)?)?)?))
}
fn qr_pull(g: &Tensor, q: &Tensor, r: &Tensor, first: bool) -> Result<Tensor> {
    let (k, n) = (r.dim(0)?, r.dim(1)?);
    let h = if first {
        q.t()?.matmul(g)?
    } else {
        g.matmul(&r.t()?)?.neg()?
    };
    let rot = h.sub(&h.t()?)?.tril(-1)?;
    let dy = if first {
        g.add(&q.matmul(&rot.sub(&h)?)?)?
    } else {
        q.matmul(&rot)?
    };
    let dx = right_trans(&r.narrow(1, 0, k)?, &dy)?;
    let dx = if n == k {
        dx
    } else {
        dx.pad_with_zeros(1, 0, n - k)?
    };
    if first { Ok(dx) } else { dx.add(&q.matmul(g)?) }
}
fn eigh_pull(g: &Tensor, s: &Tensor, v: &Tensor, first: bool) -> Result<Tensor> {
    let inner = if first {
        diagonal_matrix(g)?
    } else {
        v.t()?.matmul(g)?.mul(&gaps(s)?)?
    };
    symmetric_pull(&v.matmul(&inner)?.matmul(&v.t()?)?)
}
macro_rules! pair {
    ($id:ident,$fun:ident,$pull:ident) => {
        impl JvpRule<p::$id, [&Tensor; 1], ()> for Custom {
            fn apply(
                op: p::$id,
                [input]: [&Tensor; 1],
                (): (),
                frame: TransformFrame,
            ) -> Result<(Tensor, Tensor)> {
                let (x, dx) = input.split_ad(frame);
                Context::with_parent(|| {
                    let (u, v) = bind(op, [x], ())?;
                    let (a, b) = (u.clone(), v.clone());
                    let du = dx.clone().paired(x, move |d, pull| {
                        if pull {
                            $pull(d, &a, &b, true)
                        } else {
                            Ok($fun(d, &a, &b)?.0)
                        }
                    })?;
                    let (a, b) = (u.clone(), v.clone());
                    let dv = dx.paired(x, move |d, pull| {
                        if pull {
                            $pull(d, &a, &b, false)
                        } else {
                            Ok($fun(d, &a, &b)?.1)
                        }
                    })?;
                    Ok((u.lift_ad(frame, du)?, v.lift_ad(frame, dv)?))
                })
            }
        }
    };
}
pair!(Qr, qr, qr_pull);
pair!(Eigh, eigh, eigh_pull);

fn svd_component(d: &Tensor, u: &Tensor, s: &Tensor, vt: &Tensor, part: usize) -> Result<Tensor> {
    let (a, b, g) = if part == 2 {
        (vt.t()?, u.clone(), d.t()?)
    } else {
        (u.clone(), vt.t()?, d.clone())
    };
    let y = g.matmul(&b)?;
    let f = a.t()?.matmul(&y)?;
    if part == 1 {
        return on_diagonal(&f)?.sum(0);
    }
    let fs = f.broadcast_mul(s)?;
    let rot = fs.add(&fs.t()?)?.mul(&gaps(&s.square()?)?)?;
    let mut da = a.matmul(&rot)?;
    if a.dim(0)? > a.dim(1)? {
        let perp = y.sub(&a.matmul(&f)?)?.broadcast_div(s)?;
        da = da.add(&perp)?;
    }
    if part == 2 { da.t() } else { Ok(da) }
}
fn svd_pull(g: &Tensor, u: &Tensor, s: &Tensor, vt: &Tensor, part: usize) -> Result<Tensor> {
    if part == 1 {
        return u.broadcast_mul(g)?.matmul(vt);
    }
    let (a, bt, g) = if part == 2 {
        (vt.t()?, u.t()?, g.t()?)
    } else {
        (u.clone(), vt.clone(), g.clone())
    };
    let proj = a.t()?.matmul(&g)?;
    let h = proj.mul(&gaps(&s.square()?)?)?;
    let mut y = a.matmul(&h.add(&h.t()?)?.broadcast_mul(s)?)?;
    if a.dim(0)? > a.dim(1)? {
        y = y.add(&g.sub(&a.matmul(&proj)?)?.broadcast_div(s)?)?;
    }
    let dx = y.matmul(&bt)?;
    if part == 2 { dx.t() } else { Ok(dx) }
}
impl JvpRule<p::Svd, [&Tensor; 1], ()> for Custom {
    fn apply(
        op: p::Svd,
        [input]: [&Tensor; 1],
        (): (),
        frame: TransformFrame,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (x, dx) = input.split_ad(frame);
        Context::with_parent(|| {
            let (u, s, vt) = bind(op, [x], ())?;
            let part = |i| {
                let (a, b, c) = (u.clone(), s.clone(), vt.clone());
                dx.clone().paired(x, move |d, pull| {
                    if pull {
                        svd_pull(d, &a, &b, &c, i)
                    } else {
                        svd_component(d, &a, &b, &c, i)
                    }
                })
            };
            let (du, ds, dv) = (part(0)?, part(1)?, part(2)?);
            Ok((
                u.lift_ad(frame, du)?,
                s.lift_ad(frame, ds)?,
                vt.lift_ad(frame, dv)?,
            ))
        })
    }
}

// The interval excludes whichever endpoints are unknown at this step.
// A missing term never triggers a matrix kernel.
fn product_at(
    n: usize,
    range: std::ops::Range<usize>,
    x: &Polynomial,
    y: &Polynomial,
    op: impl Fn(&Tensor, &Tensor) -> Result<Tensor>,
) -> Result<Option<Tensor>> {
    let mut sum = None;
    for (&j, a) in x.terms.range(range) {
        if let Some(b) = y.get(n - j) {
            accumulate(&mut sum, op(a, b)?)?;
        }
    }
    Ok(sum)
}
fn difference(lhs: Option<&Tensor>, rhs: Option<Tensor>) -> Result<Option<Tensor>> {
    match (lhs, rhs) {
        (Some(a), Some(b)) => a.broadcast_sub(&b).map(Some),
        (Some(a), None) => Ok(Some(a.clone())),
        (None, Some(b)) => b.neg().map(Some),
        (None, None) => Ok(None),
    }
}

fn inverse_terms(x: &Polynomial, inv: Tensor, order: usize) -> Result<Polynomial> {
    let mut y = Polynomial::new(inv, order);
    for n in reachable(x) {
        let rest = product_at(n, 1..n + 1, x, &y, Tensor::matmul)?;
        y.put(n, rest.map(|v| y.base.matmul(&v)?.neg()).transpose()?);
    }
    Ok(y)
}
impl JetRule<p::Inv, [&Tensor; 1], ()> for Recurrence {
    fn apply_jet(
        _: p::Inv,
        [x]: [&Tensor; 1],
        (): (),
        f: TransformFrame,
        k: usize,
    ) -> Result<Tensor> {
        Context::with_parent(|| {
            let a = Polynomial::read(x, f, k);
            inverse_terms(&a, a.base.inv()?, k)?.finish(f)
        })
    }
}

// Faddeev-LeVerrier uses no inverse. This branch also covers multiple
// vanishing singular values at the expansion point.
fn singular_det(x: &Tensor) -> Result<Tensor> {
    let n = x.dim(0)?;
    let eye = Tensor::eye(n, n, 0, x.dtype(), x.device())?;
    let mut b = eye.clone();
    for i in 1..=n {
        let ab = x.matmul(&b)?;
        let c = ab.trace(0, 0, 1)?.affine(-1. / i as f64, 0.)?;
        if i == n {
            return if n % 2 == 0 { Ok(c) } else { c.neg() };
        }
        b = ab.add(&eye.broadcast_mul(&c)?)?;
    }
    Tensor::ones((), x.dtype(), x.device())
}
taylor!(Det(1, ()), |[x], a, z, f, k| {
    let base = jet::split(x, f).0;
    match Context::with_parent(|| base.inv()) {
        Ok(inv) => Context::with_parent(|| {
            // Jacobi's identity d det(A) = det(A) tr(A^{-1} dA).
            let xs = Polynomial::read(x, f, k);
            let inverse = inverse_terms(&xs, inv, k - 1)?;
            let mut y = Polynomial::new(z.clone(), k);
            let mut log_derivative = jet::JetTerms::new();
            for n in reachable(&xs) {
                let mut term = None;
                for (&j, v) in xs.terms.range(..=n) {
                    if let Some(u) = inverse.get(n - j) {
                        let trace = u.matmul(v)?.trace(0, 0, 1)?;
                        accumulate(&mut term, jet::scale(trace, j as f64)?)?;
                    }
                }
                if let Some(t) = term {
                    log_derivative.insert(n, t);
                }
                let mut dy = None;
                for (&i, d) in &log_derivative {
                    if let Some(v) = y.get(n - i) {
                        accumulate(&mut dy, v.mul(d)?)?
                    }
                }
                y.put(n, dy.map(|v| jet::scale(v, 1. / n as f64)).transpose()?);
            }
            y.finish(f)
        }),
        Err(crate::Error::SingularPivot { .. } | crate::Error::SingularMatrix { .. }) => {
            singular_det(x)
        }
        Err(e) => Err(e),
    }
});

impl JetRule<p::Cholesky, [&Tensor; 1], ()> for Recurrence {
    fn apply_jet(
        _: p::Cholesky,
        [x]: [&Tensor; 1],
        (): (),
        f: TransformFrame,
        k: usize,
    ) -> Result<Tensor> {
        Context::with_parent(|| {
            let a = Polynomial::read(x, f, k);
            let mut l = Polynomial::new(a.base.cholesky()?, k);
            for n in reachable(&a) {
                let cross = product_at(n, 1..n, &l, &l, |u, v| u.matmul(&v.t()?))?;
                let input = a.get(n).map(|d| symmetric(d, false)).transpose()?;
                let Some(residual) = difference(input.as_ref(), cross)? else {
                    continue;
                };
                let left = l.base.triangular_solve(&residual, false, false)?;
                let inner = l.base.triangular_solve(&left.t()?, false, false)?.t()?;
                let phi = phi(&inner)?;
                l.put(n, Some(l.base.matmul(&phi)?));
            }
            l.finish(f)
        })
    }
}

// From Q(t)^T Q(t) = I, the symmetric part of Q0^T Qn is fixed
// entirely by the already computed coefficients.
fn normal(n: usize, q: &Polynomial, transposed: bool) -> Result<Option<Tensor>> {
    let gram = product_at(n, 1..n, q, q, |u, v| {
        if transposed {
            u.matmul(&v.t()?)
        } else {
            u.t()?.matmul(v)
        }
    })?;
    gram.map(|g| {
        let c = if transposed {
            g.matmul(&q.base)?
        } else {
            q.base.matmul(&g)?
        };
        c.affine(-0.5, 0.)
    })
    .transpose()
}

impl JetRule<p::Qr, [&Tensor; 1], ()> for Recurrence {
    fn apply_jet(
        _: p::Qr,
        [x]: [&Tensor; 1],
        (): (),
        f: TransformFrame,
        k: usize,
    ) -> Result<(Tensor, Tensor)> {
        Context::with_parent(|| {
            let a = Polynomial::read(x, f, k);
            let (q, r) = a.base.qr()?;
            let (mut q, mut r) = (Polynomial::new(q, k), Polynomial::new(r, k));
            for n in reachable(&a) {
                let c = normal(n, &q, false)?;
                let mut known = product_at(n, 1..n, &q, &r, Tensor::matmul)?;
                if let Some(t) = &c {
                    accumulate(&mut known, t.matmul(&r.base)?)?
                }
                if let Some(residual) = difference(a.get(n), known)? {
                    let (dq, dr) = qr(&residual, &q.base, &r.base)?;
                    q.put(n, Some(if let Some(t) = c { dq.add(&t)? } else { dq }));
                    r.put(n, Some(dr));
                }
            }
            Ok((q.finish(f)?, r.finish(f)?))
        })
    }
}
impl JetRule<p::Eigh, [&Tensor; 1], ()> for Recurrence {
    fn apply_jet(
        _: p::Eigh,
        [x]: [&Tensor; 1],
        (): (),
        f: TransformFrame,
        k: usize,
    ) -> Result<(Tensor, Tensor)> {
        Context::with_parent(|| {
            let a = Polynomial::read(x, f, k);
            let (s, v) = a.base.eigh()?;
            let inv_gap = gaps(&s)?;
            let (mut s, mut v) = (Polynomial::new(s, k), Polynomial::new(v, k));
            for n in reachable(&a) {
                // A V = V diag(s). Normalization fixes the diagonal of V0^T Vn.
                let av = product_at(n, 1..n + 1, &a, &v, |x, y| symmetric(x, false)?.matmul(y))?;
                let vs = product_at(n, 1..n, &v, &s, Tensor::broadcast_mul)?;
                if let Some(rhs) = difference(av.as_ref(), vs)? {
                    let b = v.base.t()?.matmul(&rhs)?;
                    let mut rot = b.mul(&inv_gap)?;
                    if let Some(d) = product_at(n, 1..n, &v, &v, |l, r| l.mul(r)?.sum(0))? {
                        rot = rot.add(&diagonal_matrix(&d.affine(-0.5, 0.)?)?)?;
                    }
                    s.put(n, Some(on_diagonal(&b)?.sum(0)?));
                    v.put(n, Some(v.base.matmul(&rot)?));
                }
            }
            Ok((s.finish(f)?, v.finish(f)?))
        })
    }
}

impl JetRule<p::Svd, [&Tensor; 1], ()> for Recurrence {
    fn apply_jet(
        _: p::Svd,
        [x]: [&Tensor; 1],
        (): (),
        f: TransformFrame,
        k: usize,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        Context::with_parent(|| {
            let a = Polynomial::read(x, f, k);
            let (u, s, vt) = a.base.svd()?;
            // Cache U diag(s) so the three-factor convolution stays quadratic.
            let mut us = Polynomial::new(u.broadcast_mul(&s)?, k);
            let (mut u, mut s, mut vt) = (
                Polynomial::new(u, k),
                Polynomial::new(s, k),
                Polynomial::new(vt, k),
            );
            for n in reachable(&a) {
                let cu = normal(n, &u, false)?;
                let cv = normal(n, &vt, true)?;
                let inner = product_at(n, 1..n, &u, &s, Tensor::broadcast_mul)?;
                let mut known = product_at(n, 1..n, &us, &vt, Tensor::matmul)?;
                let mut left = inner.clone();
                if let Some(c) = &cu {
                    accumulate(&mut left, c.broadcast_mul(&s.base)?)?
                }
                if let Some(t) = left {
                    accumulate(&mut known, t.matmul(&vt.base)?)?
                }
                if let Some(c) = &cv {
                    accumulate(&mut known, us.base.matmul(c)?)?
                }
                let Some(residual) = difference(a.get(n), known)? else {
                    continue;
                };
                let component = |i| svd_component(&residual, &u.base, &s.base, &vt.base, i);
                let (mut du, ds, mut dv) = (component(0)?, component(1)?, component(2)?);
                if let Some(c) = cu {
                    du = du.add(&c)?
                }
                if let Some(c) = cv {
                    dv = dv.add(&c)?
                }
                let mut dus = inner;
                accumulate(&mut dus, du.broadcast_mul(&s.base)?)?;
                accumulate(&mut dus, u.base.broadcast_mul(&ds)?)?;
                us.put(n, dus);
                u.put(n, Some(du));
                s.put(n, Some(ds));
                vt.put(n, Some(dv));
            }
            Ok((u.finish(f)?, s.finish(f)?, vt.finish(f)?))
        })
    }
}

// With fixed pivots, P^T dA = dL U + L dU. The leading k by k
// blocks determine the strict lower and upper parts independently.
fn lu_delta(d: &Tensor, l: &Tensor, u: &Tensor) -> Result<(Tensor, Tensor)> {
    let k = u.dim(0)?;
    let top = |x: &Tensor| {
        if x.dim(0)? == k {
            Ok(x.clone())
        } else {
            x.narrow(0, 0, k)
        }
    };
    let left = |x: &Tensor| {
        if x.dim(1)? == k {
            Ok(x.clone())
        } else {
            x.narrow(1, 0, k)
        }
    };
    let y = top(l)?.triangular_solve(&top(d)?, false, true)?;
    let right = |x: &Tensor| {
        left(u)?.triangular_solve_with_options(
            x,
            TriangularOptions {
                upper: true,
                side: MatrixSide::Right,
                ..Default::default()
            },
        )
    };
    let strict = right(&left(&y)?)?.tril(-1)?;
    let du = y.sub(&strict.matmul(u)?)?;
    let dl = if l.dim(0)? == k {
        l.matmul(&strict)?
    } else {
        right(&d.sub(&l.matmul(&du)?)?)?
    };
    Ok((dl, du))
}
fn lu_pull(g: &Tensor, l: &Tensor, u: &Tensor, lower: bool) -> Result<Tensor> {
    let (m, k, n) = (l.dim(0)?, u.dim(0)?, u.dim(1)?);
    let lead = u.narrow(1, 0, k)?;
    let direct = if lower && m > k {
        Some(right_trans(&lead, g)?)
    } else {
        None
    };
    let dy = if let Some(v) = &direct {
        Some(l.t()?.matmul(v)?.neg()?)
    } else if lower {
        None
    } else {
        Some(g.clone())
    };
    let ds = if let Some(y) = &dy {
        y.matmul(&u.t()?)?.neg()?
    } else {
        l.t()?.matmul(g)?
    };
    let dz = right_trans(&lead, &ds.tril(-1)?)?;
    let dz = if n > k {
        dz.pad_with_zeros(1, 0, n - k)?
    } else {
        dz
    };
    let y = if let Some(v) = dy { dz.add(&v)? } else { dz };
    let dx = left_trans(&l.narrow(0, 0, k)?, &y, true)?;
    let dx = if m > k {
        dx.pad_with_zeros(0, 0, m - k)?
    } else {
        dx
    };
    if let Some(v) = direct {
        dx.add(&v)
    } else {
        Ok(dx)
    }
}
impl JvpRule<p::Lu, [&Tensor; 1], ()> for Custom {
    fn apply(
        op: p::Lu,
        [input]: [&Tensor; 1],
        (): (),
        frame: TransformFrame,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (x, dx) = input.split_ad(frame);
        Context::with_parent(|| {
            let (p, l, u) = bind(op, [x], ())?;
            let part = |lower: bool| {
                let (pt, l, u) = (p.t()?, l.clone(), u.clone());
                dx.clone().paired(x, move |d, pull| {
                    if pull {
                        return pt.t()?.matmul(&lu_pull(d, &l, &u, lower)?);
                    }
                    let (dl, du) = lu_delta(&pt.matmul(d)?, &l, &u)?;
                    Ok(if lower { dl } else { du })
                })
            };
            let (dl, du) = (part(true)?, part(false)?);
            Ok((p, l.lift_ad(frame, dl)?, u.lift_ad(frame, du)?))
        })
    }
}
impl JetRule<p::Lu, [&Tensor; 1], ()> for Recurrence {
    fn apply_jet(
        _: p::Lu,
        [x]: [&Tensor; 1],
        (): (),
        f: TransformFrame,
        k: usize,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        Context::with_parent(|| {
            let a = Polynomial::read(x, f, k);
            let (p, l, u) = a.base.lu()?;
            let (mut l, mut u) = (Polynomial::new(l, k), Polynomial::new(u, k));
            let pt = p.t()?;
            for n in reachable(&a) {
                let input = a.get(n).map(|d| pt.matmul(d)).transpose()?;
                let cross = product_at(n, 1..n, &l, &u, Tensor::matmul)?;
                if let Some(residual) = difference(input.as_ref(), cross)? {
                    let (dl, du) = lu_delta(&residual, &l.base, &u.base)?;
                    l.put(n, Some(dl));
                    u.put(n, Some(du));
                }
            }
            Ok((p, l.finish(f)?, u.finish(f)?))
        })
    }
}
