//! Matrix functions keep their checked numerical kernels behind a portable
//! IR instruction. Multiple results are packed along one trailing axis so
//! the primal factorization is shared. Its linear call captures the input;
//! transposition reverses the call, without constructing a dense Jacobian.
use super::{Expr, Primitive, TensorSpec, invalid};
use crate::shape::checked_element_count as count;
use crate::{Error, MatrixSide, Result, Shape, Tensor, TriangularOptions};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MatrixFunction {
    Inverse,
    Det,
    Slogdet,
    Cholesky,
    MatrixExp,
    Solve,
    Qr,
    Lu,
    Eigh,
    Eig,
    Svd,
    Pinv,
}
impl MatrixFunction {
    pub fn name(self) -> &'static str {
        match self {
            Self::Inverse => "inverse",
            Self::Det => "det",
            Self::Slogdet => "slogdet",
            Self::Cholesky => "cholesky",
            Self::MatrixExp => "matrix_exp",
            Self::Solve => "solve",
            Self::Qr => "qr",
            Self::Lu => "lu",
            Self::Eigh => "eigh",
            Self::Eig => "eig",
            Self::Svd => "svd",
            Self::Pinv => "pinv",
        }
    }
    pub fn parse(name: &str) -> Result<Self> {
        use MatrixFunction::*;
        [
            Inverse, Det, Slogdet, Cholesky, MatrixExp, Solve, Qr, Lu, Eigh, Eig, Svd, Pinv,
        ]
        .into_iter()
        .find(|f| f.name() == name)
        .ok_or_else(|| invalid("unknown matrix function"))
    }
    fn parts(self, dims: &[usize]) -> Result<Vec<Vec<usize>>> {
        let [.., m, n] = *dims else {
            return Err(invalid("matrix function expects at least two dimensions"));
        };
        let k = m.min(n);
        use MatrixFunction::*;
        Ok(match self {
            Qr => vec![vec![m, k], vec![k, n]],
            Lu => vec![vec![m, m], vec![m, k], vec![k, n]],
            Svd => vec![vec![m, k], vec![k], vec![k, n]],
            Pinv => vec![vec![n, m]],
            Solve => vec![vec![
                m,
                n.checked_sub(m)
                    .ok_or_else(|| invalid("missing solve columns"))?,
            ]],
            _ if m != n => return Err(invalid("expected square matrix")),
            Eig | Eigh => vec![vec![n], vec![n, n]],
            Slogdet => vec![vec![], vec![]],
            Det => vec![vec![]],
            _ => vec![vec![m, n]],
        })
    }
    pub(super) fn output(self, input: &TensorSpec) -> Result<Shape> {
        let dims = input.shape.dims();
        let mut parts = self.parts(dims)?;
        let mut shape = dims[..dims.len() - 2].to_vec();
        if parts.len() == 1 {
            shape.extend(parts.remove(0))
        } else {
            shape.push(parts.iter().try_fold(0usize, |s, p| {
                s.checked_add(count(p)?)
                    .ok_or(Error::ShapeElementCountOverflow)
            })?)
        }
        Ok(shape.into())
    }
    pub(super) fn evaluate(self, x: &Tensor) -> Result<Tensor> {
        use MatrixFunction::*;
        let parts = self.parts(x.dims())?;
        let outputs = match self {
            MatrixExp => return x.matrix_exp(),
            Inverse => return x.inverse(),
            Det => return x.det(),
            Cholesky => return x.cholesky(false),
            Pinv => return x.pinv(),
            Solve => {
                let axis = x.rank() - 1;
                let n = x.dim(axis - 1)?;
                return x
                    .narrow(axis, 0, n)?
                    .solve(&x.narrow(axis, n, x.dim(axis)? - n)?);
            }
            Qr => {
                let (q, r) = x.qr()?;
                vec![q, r]
            }
            Lu => {
                let (p, l, u) = x.lu()?;
                vec![p, l, u]
            }
            Svd => {
                let (u, s, v) = x.svd()?;
                vec![u, s, v]
            }
            Slogdet => {
                let (sign, log) = x.slogdet()?;
                vec![sign, log]
            }
            Eigh => {
                let (d, q) = x.eigh(false)?;
                vec![d, q]
            }
            Eig => {
                let (d, q) = x.eig()?;
                vec![d, q]
            }
        };
        let batch = &x.dims()[..x.rank() - 2];
        let lanes = outputs
            .iter()
            .zip(parts)
            .map(|(y, d)| {
                let mut shape = batch.to_vec();
                shape.push(count(&d)?);
                y.reshape(shape)
            })
            .collect::<Result<Vec<_>>>()?;
        Tensor::cat(&lanes.iter().collect::<Vec<_>>(), batch.len())
    }
    pub(super) fn linear(self, reverse: bool) -> Primitive {
        if reverse {
            Primitive::FactorVjp(self)
        } else {
            Primitive::FactorJvp(self)
        }
    }
    // Executed only by the interpreter, after staging the typed linear call.
    pub(super) fn derivative(self, x: &Tensor, d: &Tensor, reverse: bool) -> Result<Tensor> {
        if reverse {
            crate::autograd::vjp(|a| self.evaluate(a), x)?
                .1
                .apply_once(d)
        } else {
            Ok(crate::autograd::jvp(|a| self.evaluate(a), x, d)?.1)
        }
    }
}
impl Expr {
    fn factor(&self, f: MatrixFunction) -> Result<Self> {
        self.bind(Primitive::Factor(f), &[self])
    }
    fn factors<const N: usize>(&self, f: MatrixFunction) -> Result<[Self; N]> {
        let parts = f.parts(self.dims())?;
        let axis = self.dims().len() - 2;
        let packed = self.factor(f)?;
        let mut start = 0;
        parts
            .into_iter()
            .map(|tail| {
                let len = count(&tail)?;
                let mut shape = self.dims()[..axis].to_vec();
                shape.extend(tail);
                let out = packed.narrow(axis, start, len)?.reshape(shape)?;
                start += len;
                Ok(out)
            })
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| invalid("unexpected factor count"))
    }
    pub fn inverse(&self) -> Result<Self> {
        self.factor(MatrixFunction::Inverse)
    }
    pub fn matrix_exp(&self) -> Result<Self> {
        self.factor(MatrixFunction::MatrixExp)
    }
    pub fn det(&self) -> Result<Self> {
        self.factor(MatrixFunction::Det)
    }
    pub fn slogdet(&self) -> Result<(Self, Self)> {
        let [s, l] = self.factors(MatrixFunction::Slogdet)?;
        Ok((s.stop_gradient()?, l))
    }
    pub fn qr(&self) -> Result<(Self, Self)> {
        let [q, r] = self.factors(MatrixFunction::Qr)?;
        Ok((q, r))
    }
    pub fn lu(&self) -> Result<(Self, Self, Self)> {
        let [p, l, u] = self.factors(MatrixFunction::Lu)?;
        Ok((p.stop_gradient()?, l, u))
    }
    pub fn eig(&self) -> Result<(Self, Self)> {
        let [d, q] = self.factors(MatrixFunction::Eig)?;
        Ok((d, q))
    }
    pub fn eigh(&self, upper: bool) -> Result<(Self, Self)> {
        let x = if upper { self.mt()? } else { self.clone() };
        let [d, q] = x.factors(MatrixFunction::Eigh)?;
        Ok((d, q))
    }
    pub fn eigvalsh(&self, upper: bool) -> Result<Self> {
        Ok(self.eigh(upper)?.0)
    }
    pub fn svd(&self) -> Result<(Self, Self, Self)> {
        let [u, s, v] = self.factors(MatrixFunction::Svd)?;
        Ok((u, s, v))
    }
    pub fn svdvals(&self) -> Result<Self> {
        Ok(self.svd()?.1)
    }
    pub fn pinv(&self) -> Result<Self> {
        self.factor(MatrixFunction::Pinv)
    }
    pub fn lstsq(&self, rhs: &Self) -> Result<Self> {
        self.pinv()?.matmul(rhs)
    }
    pub fn matrix_power(&self, exponent: i64) -> Result<Self> {
        self.square_size()?;
        if exponent == 0 {
            return self.identity();
        }
        let mut a = if exponent < 0 {
            self.inverse()?
        } else {
            self.clone()
        };
        let mut power = exponent.unsigned_abs();
        let mut result = None::<Self>;
        while power > 0 {
            if power & 1 != 0 {
                result = Some(match result {
                    Some(x) => x.matmul(&a)?,
                    None => a.clone(),
                })
            }
            power >>= 1;
            if power != 0 {
                a = a.matmul(&a)?
            }
        }
        Ok(result.expect("nonzero exponent"))
    }
    pub fn cholesky(&self, upper: bool) -> Result<Self> {
        if upper {
            self.mt()?.factor(MatrixFunction::Cholesky)?.mt()
        } else {
            self.factor(MatrixFunction::Cholesky)
        }
    }
    pub fn solve(&self, b: &Self) -> Result<Self> {
        self.solve_with_options(b, false, b.dims().len() == 1)
    }
    pub fn solve_with_options(&self, b: &Self, transpose: bool, vector: bool) -> Result<Self> {
        let n = self.square_size()?;
        let a = if transpose { self.mt()? } else { self.clone() };
        let b = if vector {
            b.unsqueeze(b.dims().len())?
        } else {
            b.clone()
        };
        let [leading @ .., m, k] = b.dims() else {
            return Err(invalid("matrix RHS required"));
        };
        if *m != n {
            return Err(invalid("solve dimensions mismatch"));
        }
        let batch = Shape::from(&a.dims()[..a.dims().len() - 2])
            .broadcast_shape_binary_op(&Shape::from(leading))?;
        let axis = batch.rank() + 1;
        let a = a.broadcast_as([batch.dims(), &[n, n]].concat())?;
        let b = b.broadcast_as([batch.dims(), &[n, *k]].concat())?;
        let y = Self::cat(&[&a, &b], axis)?.factor(MatrixFunction::Solve)?;
        if vector { y.squeeze(axis) } else { Ok(y) }
    }
    pub fn batch_triangular_solve(&self, b: &Self, opts: TriangularOptions) -> Result<Self> {
        let a = self.triangle_matrix(opts)?;
        match opts.side {
            MatrixSide::Left => a.solve_with_options(b, false, false),
            MatrixSide::Right => a.solve_with_options(&b.mt()?, true, false)?.mt(),
        }
    }
    pub fn batch_triangular_solve_vector(&self, b: &Self, opts: TriangularOptions) -> Result<Self> {
        let a = self.triangle_matrix(opts)?;
        a.solve_with_options(b, opts.side == MatrixSide::Right, true)
    }
    pub fn triangular_solve_with_options(&self, b: &Self, opts: TriangularOptions) -> Result<Self> {
        if b.dims().len() == 1 {
            self.batch_triangular_solve_vector(b, opts)
        } else {
            self.batch_triangular_solve(b, opts)
        }
    }
    pub fn triangular_solve(&self, b: &Self, upper: bool, unit_diagonal: bool) -> Result<Self> {
        self.triangular_solve_with_options(
            b,
            TriangularOptions {
                upper,
                unit_diagonal,
                ..Default::default()
            },
        )
    }
    pub fn cholesky_solve(&self, b: &Self, upper: bool, vector: bool) -> Result<Self> {
        let solve = |v: &Self, transpose| {
            let opts = TriangularOptions {
                upper,
                transpose,
                ..Default::default()
            };
            if vector {
                self.batch_triangular_solve_vector(v, opts)
            } else {
                self.batch_triangular_solve(v, opts)
            }
        };
        solve(&solve(b, upper)?, !upper)
    }
    /// CSR structure is static. The values and the right-hand side are live.
    pub fn sparse_solve(
        &self,
        columns: &Tensor,
        row_ptr: &Tensor,
        b: &Self,
        transpose: bool,
    ) -> Result<Self> {
        if self.dims().len() != 1
            || columns.dims() != self.dims()
            || row_ptr.rank() != 1
            || row_ptr.elem_count() == 0
            || !columns.dtype().is_int()
            || !row_ptr.dtype().is_int()
        {
            return Err(invalid("invalid CSR signature"));
        }
        let n = row_ptr.elem_count() - 1;
        let ptr = row_ptr.to_dtype(crate::DType::I64)?.to_vec::<i64>()?;
        let cols = columns.to_dtype(crate::DType::I64)?.to_vec::<i64>()?;
        if ptr[0] != 0
            || ptr[n] != cols.len() as i64
            || ptr.windows(2).any(|p| p[1] < p[0])
            || cols.iter().any(|&j| j < 0 || j as usize >= n)
        {
            return Err(invalid("invalid CSR structure"));
        }
        let len = n.checked_mul(n).ok_or(Error::ShapeElementCountOverflow)?;
        let mut map = Vec::with_capacity(cols.len());
        for (i, p) in ptr.windows(2).enumerate() {
            for &j in &cols[p[0] as usize..p[1] as usize] {
                map.push((i * n + j as usize) as i64)
            }
        }
        let index = Tensor::from_vec(map, cols.len(), &self.spec.device)?;
        let a = self
            .scalar(0.)?
            .broadcast_as(len)?
            .index_add(&index, self, 0)?
            .reshape([n, n])?;
        a.solve_with_options(b, transpose, b.dims().len() == 1)
    }
}
