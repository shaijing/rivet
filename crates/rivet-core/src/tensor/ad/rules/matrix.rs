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
fn update(c: &Tensor, p: Tensor, alpha: f64, beta: f64) -> Result<Tensor> {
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
