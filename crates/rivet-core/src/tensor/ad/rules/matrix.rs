use super::*;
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
                    let mut lhs = jet::values(x, f, k)?;
                    let rhs = jet::values($y, f, k)?;
                    let mut z = vec![bind(op, [&lhs[0], &rhs[0]], $a)?];
                    let side = if let Some(t) = opts {
                        for d in &mut lhs[1..] {
                            *d = triangle(d, t)?
                        }
                        t.side
                    } else {
                        MatrixSide::Left
                    };
                    // A0 Zn = Bn - sum_{j>0} choose(n,j) Aj Z(n-j).
                    for n in 1..=k {
                        let rest = jet::recurrences::convolution(n, 1, |j| {
                            multiply(&lhs[j], &z[n - j], side, vector)
                        })?;
                        z.push(bind(op, [&lhs[0], &rhs[n].broadcast_sub(&rest)?], $a)?);
                    }
                    jet::attach(z, f)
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
rule!(Custom, Cholesky(1, ()), |[x], [dx], a, z| {
    let l = z.clone();
    dx.through(x, move |d| {
        let left = l.triangular_solve(&symmetric(d, false)?, false, false)?;
        let inner = l.triangular_solve(&left.t()?, false, false)?.t()?;
        let phi = inner
            .tril(-1)?
            .add(&inner.diagonal(0, 0, 1)?.diag(0)?.affine(0.5, 0.)?)?;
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
    let eye = Tensor::eye(n, n, 0, s.dtype(), s.device())?;
    let diff = s.unsqueeze(0)?.broadcast_sub(&s.unsqueeze(1)?)?;
    diff.add(&eye)?.recip()?.sub(&eye)
}
fn eigh(d: &Tensor, s: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor)> {
    let b = v.t()?.matmul(&symmetric(d, false)?)?.matmul(v)?;
    Ok((b.diagonal(0, 0, 1)?, v.matmul(&b.mul(&gaps(s)?)?)?))
}
macro_rules! pair {
    ($id:ident,$fun:ident) => {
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
                    let du = dx.clone().through(x, move |d| Ok($fun(d, &a, &b)?.0))?;
                    let (a, b) = (u.clone(), v.clone());
                    let dv = dx.through(x, move |d| Ok($fun(d, &a, &b)?.1))?;
                    Ok((u.lift_ad(frame, du)?, v.lift_ad(frame, dv)?))
                })
            }
        }
    };
}
pair!(Qr, qr);
pair!(Eigh, eigh);

fn svd_component(d: &Tensor, u: &Tensor, s: &Tensor, vt: &Tensor, part: usize) -> Result<Tensor> {
    let (a, b, g) = if part == 2 {
        (vt.t()?, u.clone(), d.t()?)
    } else {
        (u.clone(), vt.t()?, d.clone())
    };
    let y = g.matmul(&b)?;
    let f = a.t()?.matmul(&y)?;
    if part == 1 {
        return f.diagonal(0, 0, 1);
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
                dx.clone()
                    .through(x, move |d| svd_component(d, &a, &b, &c, i))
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

use jet::recurrences::convolution;

// Mixed terms of the nth derivative of a product, excluding the two
// unknown nth coefficients. Every factorization below solves for those
// two endpoints using only the factorization at t=0.
fn mixed(n: usize, zero: &Tensor, mut term: impl FnMut(usize) -> Result<Tensor>) -> Result<Tensor> {
    let mut sum = zero.zeros_like()?;
    let mut weight = n as f64;
    for j in 1..n {
        sum = sum.add(&term(j)?.affine(weight, 0.)?)?;
        weight *= (n - j) as f64 / (j + 1) as f64;
    }
    Ok(sum)
}

fn inverse_terms(x: &[Tensor], inv: Tensor) -> Result<Vec<Tensor>> {
    let mut y = vec![inv];
    for n in 1..x.len() {
        let rest = convolution(n, 1, |j| x[j].matmul(&y[n - j]))?;
        y.push(y[0].matmul(&rest)?.neg()?);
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
            let a = jet::values(x, f, k)?;
            jet::attach(inverse_terms(&a, a[0].inv()?)?, f)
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
            let xs = jet::values(x, f, k)?;
            let inverse = inverse_terms(&xs[..k], inv)?;
            let log_derivative =
                jet::bilinear(&inverse, &xs[1..], |u, v| u.matmul(v)?.trace(0, 0, 1))?;
            let mut y = vec![z.clone()];
            for n in 0..k {
                y.push(convolution(n, 0, |j| y[j].mul(&log_derivative[n - j]))?);
            }
            jet::attach(y, f)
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
            let a = jet::values(x, f, k)?;
            let mut l = vec![a[0].cholesky()?];
            for n in 1..=k {
                let cross = mixed(n, &a[0], |j| l[j].matmul(&l[n - j].t()?))?;
                let residual = symmetric(&a[n], false)?.sub(&cross)?;
                let left = l[0].triangular_solve(&residual, false, false)?;
                let inner = l[0].triangular_solve(&left.t()?, false, false)?.t()?;
                let phi = inner
                    .tril(-1)?
                    .add(&inner.diagonal(0, 0, 1)?.diag(0)?.affine(0.5, 0.)?)?;
                l.push(l[0].matmul(&phi)?);
            }
            jet::attach(l, f)
        })
    }
}

// From Q(t)^T Q(t) = I, the symmetric part of Q0^T Qn is fixed
// entirely by the already computed coefficients.
fn normal(q: &[Tensor], transposed: bool) -> Result<Tensor> {
    let n = q.len();
    let mut sum = q[0].zeros_like()?;
    let mut weight = n as f64;
    for j in 1..n {
        let v = if transposed {
            q[j].matmul(&q[n - j].t()?)?.matmul(&q[0])?
        } else {
            q[0].matmul(&q[j].t()?.matmul(&q[n - j])?)?
        };
        sum = sum.add(&v.affine(-0.5 * weight, 0.)?)?;
        weight *= (n - j) as f64 / (j + 1) as f64;
    }
    Ok(sum)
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
            let a = jet::values(x, f, k)?;
            let (q, r) = a[0].qr()?;
            let (mut q, mut r) = (vec![q], vec![r]);
            for n in 1..=k {
                let c = normal(&q, false)?;
                let cross = mixed(n, &a[0], |j| q[j].matmul(&r[n - j]))?;
                let residual = a[n].sub(&cross)?.sub(&c.matmul(&r[0])?)?;
                let (dq, dr) = qr(&residual, &q[0], &r[0])?;
                q.push(dq.add(&c)?);
                r.push(dr);
            }
            Ok((jet::attach(q, f)?, jet::attach(r, f)?))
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
            let a = jet::values(x, f, k)?;
            let (s, v) = a[0].eigh()?;
            let inv_gap = gaps(&s)?;
            let (mut s, mut v) = (vec![s], vec![v]);
            for n in 1..=k {
                // A V = V diag(s). Off-diagonal entries determine rotation,
                // while normalization determines the diagonal of V0^T Vn.
                let cross = mixed(n, &v[0], |j| {
                    symmetric(&a[j], false)?
                        .matmul(&v[n - j])?
                        .sub(&v[j].broadcast_mul(&s[n - j])?)
                })?;
                let rhs = symmetric(&a[n], false)?.matmul(&v[0])?.add(&cross)?;
                let b = v[0].t()?.matmul(&rhs)?;
                let diag = mixed(n, &s[0], |j| v[j].mul(&v[n - j])?.sum(0))?.affine(-0.5, 0.)?;
                s.push(b.diagonal(0, 0, 1)?);
                v.push(v[0].matmul(&b.mul(&inv_gap)?.add(&diag.diag(0)?)?)?);
            }
            Ok((jet::attach(s, f)?, jet::attach(v, f)?))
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
            let a = jet::values(x, f, k)?;
            let (u, s, vt) = a[0].svd()?;
            // Cache U diag(s) so the three-factor convolution stays quadratic.
            let mut us = vec![u.broadcast_mul(&s)?];
            let (mut u, mut s, mut vt) = (vec![u], vec![s], vec![vt]);
            for n in 1..=k {
                let cu = normal(&u, false)?;
                let cv = normal(&vt, true)?;
                let inner = mixed(n, &us[0], |j| u[j].broadcast_mul(&s[n - j]))?;
                let outer = mixed(n, &a[0], |j| us[j].matmul(&vt[n - j]))?;
                let known = inner
                    .add(&cu.broadcast_mul(&s[0])?)?
                    .matmul(&vt[0])?
                    .add(&us[0].matmul(&cv)?)?
                    .add(&outer)?;
                let residual = a[n].sub(&known)?;
                let component = |part| svd_component(&residual, &u[0], &s[0], &vt[0], part);
                let (du, ds, dv) = (component(0)?, component(1)?, component(2)?);
                u.push(du.add(&cu)?);
                s.push(ds);
                vt.push(dv.add(&cv)?);
                us.push(
                    inner
                        .add(&u[n].broadcast_mul(&s[0])?)?
                        .add(&u[0].broadcast_mul(&s[n])?)?,
                );
            }
            Ok((jet::attach(u, f)?, jet::attach(s, f)?, jet::attach(vt, f)?))
        })
    }
}
