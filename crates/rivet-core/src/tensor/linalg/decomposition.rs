//! Reduced real factorizations and matrix functions. Discrete pivot and
//! scaling choices are held fixed. All arithmetic stays on the tensor tape.
mod eig;
mod jacobi;
use super::{Tensor, TriangularOptions};
use crate::{DType, Error, Result, Shape, WithDType};

const RANK_LOSS: &str = "numerically dependent leading columns";

fn invalid(op: &'static str, reason: &'static str) -> Error {
    Error::InvalidArgument { op, reason }
}

fn dimensions(x: &Tensor, op: &'static str, square: bool) -> Result<(usize, usize)> {
    if !matches!(x.dtype(), DType::F32 | DType::F64) {
        return Err(Error::UnsupportedDTypeForOp {
            op,
            dtype: x.dtype(),
        });
    }
    let [.., m, n] = *x.dims() else {
        return Err(invalid(op, "expected at least two matrix dimensions"));
    };
    if square && m != n {
        return Err(invalid(op, "expected square matrices"));
    }
    Ok((m, n))
}

// Factor each independent matrix in F64, then return the caller's precision.
// Empty batches never run an artificial rank-deficient prototype.
fn matrices<const N: usize>(
    x: &Tensor,
    output_dims: [&[usize]; N],
    run: impl Fn(&Tensor) -> Result<[Tensor; N]>,
) -> Result<[Tensor; N]> {
    let [batch @ .., m, n] = x.dims() else {
        unreachable!("validated matrix input")
    };
    let count = Shape::from(batch).checked_elem_count()?;
    let a = x.to_dtype(DType::F64)?.reshape([count, *m, *n])?;
    let mut columns: [Vec<Tensor>; N] = std::array::from_fn(|_| Vec::new());
    for i in 0..count {
        for (output, t) in columns.iter_mut().zip(run(&a.get(i)?)?) {
            output.push(t);
        }
    }
    let mut result = Vec::with_capacity(N);
    for (mut parts, tail) in columns.into_iter().zip(output_dims) {
        let mut shape = batch.to_vec();
        shape.extend_from_slice(tail);
        let value = match parts.len() {
            0 => x.reshape(shape)?,
            1 => parts
                .pop()
                .expect("single matrix")
                .reshape(shape)?
                .to_dtype(x.dtype())?,
            _ => Tensor::stack(&parts.iter().collect::<Vec<_>>(), 0)?
                .reshape(shape)?
                .to_dtype(x.dtype())?,
        };
        result.push(value);
    }
    Ok(result.try_into().expect("fixed number of results"))
}

fn max_abs(x: &Tensor, op: &'static str) -> Result<f64> {
    if x.device().is_cuda() {
        if x.elem_count() == 0 {
            return Ok(0.);
        }
        let reduced = x.abs()?.max_all()?;
        #[cfg(feature = "autograd")]
        let reduced = reduced.detach();
        let value = reduced.cpu()?.to_scalar::<f64>()?;
        return if value.is_finite() {
            Ok(value)
        } else {
            Err(invalid(op, "expected finite matrix entries"))
        };
    }
    x.with_cpu_storage_inner(|data, layout| {
        let values = f64::cpu_storage_ref_as_slice(data)?;
        let mut maximum = 0f64;
        for i in layout.strided_index() {
            let v = values[i].abs();
            if !v.is_finite() {
                return Err(invalid(op, "expected finite matrix entries"));
            }
            maximum = maximum.max(v);
        }
        Ok(maximum)
    })
}

// Diagonal [13/13] Padé approximation after power-of-two scaling. The
// infinity norm is bounded by n * max_abs, computed in logarithms to avoid
// overflow. Each lane chooses its own scaling independently.
fn exp_one(a: &Tensor) -> Result<[Tensor; 1]> {
    let n = a.dims()[0];
    if n == 0 {
        return Ok([a.clone()]);
    }
    let log_bound = max_abs(a, "matrix_exp")?.log2() + (n as f64).log2();
    let steps = (log_bound - 2.).ceil().max(0.) as i32;
    let x = if steps > 1022 {
        a.mul_scalar(2f64.powi(-1022))?
            .mul_scalar(2f64.powi(1022 - steps))?
    } else {
        a.mul_scalar(2f64.powi(-steps))?
    };
    let eye = Tensor::eye(n, n, 0, x.dtype(), x.device())?;
    let x2 = x.matmul(&x)?;
    let x4 = x2.matmul(&x2)?;
    let x6 = x4.matmul(&x2)?;
    let mut c = [1f64; 14];
    for j in 1..=13 {
        c[j] = c[j - 1] * (14 - j) as f64 / (j * (27 - j)) as f64;
    }
    let polynomial = |k: usize| -> Result<Tensor> {
        x2.mul_scalar(c[k + 2])?
            .add(&x4.mul_scalar(c[k + 4])?)?
            .add(&x6.mul_scalar(c[k + 6])?)
    };
    let part = |k: usize| -> Result<Tensor> {
        x6.matmul(&polynomial(k + 6)?)?
            .add(&polynomial(k)?)?
            .add(&eye.mul_scalar(c[k])?)
    };
    let even = part(0)?;
    let odd = x.matmul(&part(1)?)?;
    let mut result = even.sub(&odd)?.solve(&even.add(&odd)?)?;
    for _ in 0..steps {
        result = result.matmul(&result)?;
    }
    Ok([result])
}

// Reorthogonalization makes the reduced basis insensitive to a first
// pass's projection roundoff. Normalizing by a positive norm fixes signs.
fn qr_one(a: &Tensor, epsilon: f64) -> Result<[Tensor; 2]> {
    let (m, n) = (a.dims()[0], a.dims()[1]);
    let k = m.min(n);
    if k == 0 {
        return Ok([a.reshape([m, k])?, a.reshape([k, n])?]);
    }
    let scale = max_abs(a, "qr")?;
    let cutoff = scale * (epsilon * m.max(n) as f64);
    let mut columns = Vec::with_capacity(k);
    for j in 0..k {
        let mut v = a.get_on_dim(1, j)?;
        if j != 0 {
            let basis = Tensor::stack(&columns.iter().collect::<Vec<_>>(), 1)?;
            for _ in 0..2 {
                let coeff = basis.t()?.mv(&v)?;
                v = v.sub(&basis.mv(&coeff)?)?;
            }
        }
        let norm = v.norm()?;
        if max_abs(&norm, "qr")? <= cutoff {
            return Err(invalid("qr", RANK_LOSS));
        }
        columns.push(v.broadcast_div(&norm)?);
    }
    let q = Tensor::stack(&columns.iter().collect::<Vec<_>>(), 1)?;
    let r = q.t()?.matmul(a)?.triu(0)?;
    Ok([q, r])
}

fn lu_one(a: &Tensor) -> Result<[Tensor; 3]> {
    let (m, n) = (a.dims()[0], a.dims()[1]);
    let k = m.min(n);
    let eye = Tensor::eye(m, m, 0, a.dtype(), a.device())?;
    if k == 0 {
        return Ok([eye, a.reshape([m, k])?, a.reshape([k, n])?]);
    }
    max_abs(a, "lu")?;
    if a.device().is_cuda() {
        let (order, _, singular) = cuda_pivots(a)?;
        if singular.is_some() {
            return Err(invalid("lu", "singular matrix with a zero pivot"));
        }
        return lu_with_order(a, eye, order);
    }
    let mut numeric = a.with_cpu_storage_inner(|data, layout| {
        let values = f64::cpu_storage_ref_as_slice(data)?;
        Ok(layout
            .strided_index()
            .map(|i| values[i])
            .collect::<Vec<_>>())
    })?;
    let mut pivots = vec![0; k];
    if crate::cpu_backend::linalg::dense::lu_factor(&mut numeric, m, n, &mut pivots).is_some() {
        return Err(invalid("lu", "singular matrix with a zero pivot"));
    }
    let mut order = (0..m as i64).collect::<Vec<_>>();
    for (i, pivot) in pivots.into_iter().enumerate() {
        order.swap(i, pivot);
    }
    lu_with_order(a, eye, order)
}

// Track pivot decisions on the host. Elimination and all matrix arithmetic
// stay on the GPU. Only the discrete pivot and its magnitude are read back.
pub(super) fn cuda_pivots(a: &Tensor) -> Result<(Vec<i64>, f64, Option<usize>)> {
    let (m, n) = (a.dims()[0], a.dims()[1]);
    let mut order = (0..m as i64).collect::<Vec<_>>();
    let mut sign = 1.;
    #[cfg(feature = "autograd")]
    let mut tail = a.detach();
    #[cfg(not(feature = "autograd"))]
    let mut tail = a.clone();
    for k in 0..m.min(n) {
        let column = tail.get_on_dim(1, 0)?.abs()?;
        let pivot = column.argmax(0)?.cpu()?.to_scalar::<i64>()? as usize;
        if column.get(pivot)?.cpu()?.to_scalar::<f64>()? == 0. {
            return Ok((order, sign, Some(k)));
        }
        if pivot != 0 {
            order.swap(k, k + pivot);
            sign = -sign;
            let mut ids = (0..(m - k) as i64).collect::<Vec<_>>();
            ids.swap(0, pivot);
            tail = tail.index_select(&Tensor::from_vec(ids, m - k, a.device())?, 0)?;
        }
        if k + 1 < m.min(n) {
            let row = tail.get(0)?;
            let rest = tail.narrow(0, 1, m - k - 1)?;
            let factors = rest.get_on_dim(1, 0)?.broadcast_div(&row.get(0)?)?;
            tail = rest
                .narrow(1, 1, n - k - 1)?
                .sub(&factors.outer(&row.narrow(0, 1, n - k - 1)?)?)?;
        }
    }
    Ok((order, sign, None))
}

pub(super) fn lu_with_order(a: &Tensor, eye: Tensor, order: Vec<i64>) -> Result<[Tensor; 3]> {
    let (m, n) = (a.dims()[0], a.dims()[1]);
    let k = m.min(n);
    let indices = Tensor::from_vec(order, m, a.device())?;
    let p = eye.index_select(&indices, 0)?.t()?;
    let mut tail = a.index_select(&indices, 0)?;
    let mut lower = Vec::with_capacity(k);
    let mut upper = Vec::with_capacity(k);
    let one = Tensor::ones(1, a.dtype(), a.device())?;
    for i in 0..k {
        let row = tail.get(0)?;
        let pivot = row.get(0)?;
        if max_abs(&pivot, "lu")? == 0. {
            return Err(invalid("lu", "singular matrix with a zero pivot"));
        }
        let rest = tail.narrow(0, 1, m - i - 1)?;
        let factors = rest.get_on_dim(1, 0)?.broadcast_div(&pivot)?;
        lower.push(Tensor::cat(&[&one, &factors], 0)?.pad_with_zeros(0, i, 0)?);
        upper.push(row.pad_with_zeros(0, i, 0)?);
        if i + 1 < k {
            let width = n - i - 1;
            tail = rest
                .narrow(1, 1, width)?
                .sub(&factors.outer(&row.narrow(0, 1, width)?)?)?;
        }
    }
    let l = Tensor::stack(&lower.iter().collect::<Vec<_>>(), 1)?;
    let u = Tensor::stack(&upper.iter().collect::<Vec<_>>(), 0)?;
    Ok([p, l, u])
}

impl Tensor {
    /// Integer matrix power over the last two axes. Negative powers require
    /// an invertible input. Power zero ignores the input values.
    pub fn matrix_power(&self, exponent: i64) -> Result<Self> {
        let (n, _) = dimensions(self, "matrix_power", true)?;
        if exponent == 0 {
            let id =
                Tensor::eye(n, n, 0, self.dtype(), self.device())?.broadcast_as(self.shape())?;
            #[cfg(feature = "autograd")]
            if self.requires_grad() && crate::autograd::is_grad_enabled() {
                return Tensor::ones((), DType::U8, self.device())?.where_cond(&id, self);
            }
            return Ok(id);
        }
        let mut base = if exponent < 0 {
            self.inverse()?
        } else {
            self.untracked_alias()
        };
        let mut power = exponent.unsigned_abs();
        let mut result: Option<Tensor> = None;
        loop {
            if power & 1 != 0 {
                result = Some(match result {
                    Some(v) => v.broadcast_matmul(&base)?,
                    None => base.clone(),
                });
            }
            power >>= 1;
            if power == 0 {
                return Ok(result.expect("at least one set bit"));
            }
            base = base.broadcast_matmul(&base)?;
        }
    }

    /// Matrix exponential of finite square matrices. Repeated eigenvalues
    /// are allowed, since the algorithm does not differentiate eigenvectors.
    pub fn matrix_exp(&self) -> Result<Self> {
        let (n, _) = dimensions(self, "matrix_exp", true)?;
        let [value] = matrices(self, [&[n, n]], exp_one)?;
        Ok(value)
    }

    /// Reduced QR with positive diagonal R. Requires the first min(m,n)
    /// columns to be numerically independent. Returns (...,m,k), (...,k,n).
    pub fn qr(&self) -> Result<(Self, Self)> {
        let (m, n) = dimensions(self, "qr", false)?;
        let k = m.min(n);
        let epsilon = if self.dtype() == DType::F32 {
            f32::EPSILON as f64
        } else {
            f64::EPSILON
        };
        let [q, r] = matrices(self, [&[m, k], &[k, n]], |a| qr_one(a, epsilon))?;
        Ok((q, r))
    }

    /// Partial-pivot LU with A = P L U. P is discrete and held fixed in
    /// differentiation. Rejects zero pivots. At pivot ties the selected
    /// branch is deterministic but a derivative across branches is undefined.
    pub fn lu(&self) -> Result<(Self, Self, Self)> {
        let (m, n) = dimensions(self, "lu", false)?;
        let k = m.min(n);
        let [p, l, u] = matrices(self, [&[m, m], &[m, k], &[k, n]], lu_one)?;
        Ok((p, l, u))
    }

    // QR is accurate without forming normal equations. At rank loss,
    // use a truncated SVD only for a constant matrix. A change of rank is
    // a nondifferentiable boundary for a variable matrix.
    fn solve_factors(&self) -> Result<Option<(Tensor, Tensor)>> {
        match self.qr() {
            Ok(factors) => Ok(Some(factors)),
            Err(Error::InvalidArgument {
                op: "qr",
                reason: RANK_LOSS,
            }) if !jacobi::tracking(self) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Minimum-norm least squares. A rank-one RHS is a vector; other RHSs
    /// are matrices. Differentiating the matrix requires full numerical rank.
    pub fn lstsq(&self, rhs: &Self) -> Result<Self> {
        let (m, n) = dimensions(self, "lstsq", false)?;
        self.check_linear_peer(rhs)?;
        let vector = rhs.rank() == 1;
        let b = if vector {
            rhs.unsqueeze(1)?
        } else {
            rhs.clone()
        };
        if b.rank() < 2 || b.dims()[b.rank() - 2] != m {
            return Err(invalid(
                "lstsq",
                "right hand side row count must match the matrix",
            ));
        }
        let options = TriangularOptions {
            upper: true,
            transpose: m < n,
            ..Default::default()
        };
        let tall = if m < n { self.t()? } else { self.clone() };
        let result = match tall.solve_factors()? {
            Some((q, r)) if m < n => q.broadcast_matmul(&r.batch_triangular_solve(&b, options)?)?,
            Some((q, r)) => r.batch_triangular_solve(&q.t()?.broadcast_matmul(&b)?, options)?,
            None => jacobi::pseudoinverse(self)?.broadcast_matmul(&b)?,
        };
        if vector {
            result.squeeze(result.rank() - 1)
        } else {
            Ok(result)
        }
    }

    /// Moore-Penrose inverse. Tracked matrices must have full numerical
    /// rank. For a deficient constant matrix the SVD cutoff is
    /// max(m,n) * dtype_epsilon * largest_singular_value.
    pub fn pinv(&self) -> Result<Self> {
        let (m, n) = dimensions(self, "pinv", false)?;
        if m < n {
            return self.t()?.pinv()?.t();
        }
        let Some((q, r)) = self.solve_factors()? else {
            return jacobi::pseudoinverse(self);
        };
        r.batch_triangular_solve(
            &q.t()?,
            TriangularOptions {
                upper: true,
                ..Default::default()
            },
        )
    }
}
