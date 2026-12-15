//! Staged contractions share the eager label planner and lower to shape,
//! reduction and matrix primitives, including broadcasted batch dimensions.
use super::{Expr, array::axes, invalid};
use crate::{DType, Error, MatrixSide, Result, Tensor, TriangularOptions, tensor::contractions};

impl contractions::Operand for Expr {
    fn alias(&self) -> Self {
        self.clone()
    }
    fn dims(&self) -> &[usize] {
        self.dims()
    }
    fn diagonal(&self, offset: isize, i: usize, j: usize) -> Result<Self> {
        self.diagonal(offset, i, j)
    }
    fn sum_dims(&self, dims: &[isize], keep: bool) -> Result<Self> {
        self.sum(&axes(dims, self.dims().len())?, keep)
    }
    fn permute(&self, axes: &[usize]) -> Result<Self> {
        self.permute(axes)
    }
    fn unsqueeze(&self, axis: usize) -> Result<Self> {
        self.unsqueeze(axis)
    }
    fn broadcast_mul(&self, rhs: &Self) -> Result<Self> {
        self.mul(rhs)
    }
    fn broadcast_as(&self, shape: &[usize]) -> Result<Self> {
        self.broadcast_as(shape)
    }
    fn reshape(&self, shape: Vec<usize>) -> Result<Self> {
        self.reshape(shape)
    }
    fn view(&self, shape: Vec<usize>) -> Result<Self> {
        self.reshape(shape)
    }
    fn matmul(&self, rhs: &Self) -> Result<Self> {
        self.matmul(rhs)
    }
    fn broadcast_matmul(&self, rhs: &Self) -> Result<Self> {
        self.matmul(rhs)
    }
    fn empty_product(&self, _: &Self, out: Vec<usize>) -> Result<Self> {
        self.scalar(0.)?.broadcast_as(out)
    }
}

impl Expr {
    fn check_contract(&self, x: &Self) -> Result<()> {
        self.check_scan_peer(x)?;
        if !self.spec.dtype.is_float()
            || self.spec.dtype != x.spec.dtype
            || !self.spec.device.same_device(&x.spec.device)
        {
            return Err(invalid(
                "contraction requires matching floating dtypes and devices",
            ));
        }
        Ok(())
    }
    pub fn tensordot(&self, rhs: &Self, left: &[isize], right: &[isize]) -> Result<Self> {
        self.check_contract(rhs)?;
        if left.len() != right.len() {
            return Err(invalid("tensordot axes must have equal length"));
        }
        contractions::dot(
            self,
            rhs,
            &axes(left, self.dims().len())?,
            &axes(right, rhs.dims().len())?,
        )
    }
    pub fn tensordot_axes(&self, rhs: &Self, count: usize) -> Result<Self> {
        let rank = self.dims().len();
        if count > rank.min(rhs.dims().len()) {
            return Err(invalid("axis count exceeds operand rank"));
        }
        self.check_contract(rhs)?;
        contractions::dot(
            self,
            rhs,
            &(rank - count..rank).collect::<Vec<_>>(),
            &(0..count).collect::<Vec<_>>(),
        )
    }
    pub fn einsum(equation: &str, operands: &[&Self]) -> Result<Self> {
        let first = operands.first().ok_or(Error::EmptyTensorList)?;
        for x in operands {
            first.check_contract(x)?
        }
        contractions::einsum(equation, operands)
    }
    pub(super) fn mt(&self) -> Result<Self> {
        let n = self.dims().len();
        if n < 2 {
            return Err(invalid("expected matrix axes"));
        }
        self.swap_dims(n - 1, n - 2)
    }
    pub(super) fn square_size(&self) -> Result<usize> {
        let [.., m, n] = self.dims() else {
            return Err(invalid("expected matrix axes"));
        };
        if m != n {
            return Err(invalid("expected square matrix"));
        }
        Ok(*n)
    }
    pub fn outer(&self, y: &Self) -> Result<Self> {
        self.check_contract(y)?;
        if self.dims().len() != 1 || y.dims().len() != 1 {
            return Err(invalid("outer expects two vectors"));
        }
        self.unsqueeze(1)?.mul(&y.unsqueeze(0)?)
    }
    pub fn gram(&self, transpose: bool) -> Result<Self> {
        if transpose {
            self.mt()?.matmul(self)
        } else {
            self.matmul(&self.mt()?)
        }
    }
    fn scale_by(&self, alpha: f64) -> Result<Self> {
        if alpha == 0. {
            return self.scalar(0.)?.broadcast_as(&self.spec.shape);
        }
        if alpha == 1. {
            return Ok(self.clone());
        }
        self.mul(&self.scalar(alpha)?)
    }
    fn accumulate(&self, x: &Self, alpha: f64, beta: f64) -> Result<Self> {
        self.check_contract(x)?;
        if self.dims() != x.dims() {
            return Err(invalid("addend must have the product shape"));
        }
        // Ignore inactive operands even when they contain infinities or NaNs.
        if beta == 0. {
            return x.scale_by(alpha);
        }
        if alpha == 0. {
            return self.scale_by(beta);
        }
        self.scale_by(beta)?.add(&x.scale_by(alpha)?)
    }
    pub fn addmm(&self, a: &Self, b: &Self, alpha: f64, beta: f64) -> Result<Self> {
        if a.dims().len() != 2 || b.dims().len() != 2 {
            return Err(invalid("addmm expects matrices"));
        }
        self.accumulate(&a.matmul(b)?, alpha, beta)
    }
    pub fn addmv(&self, a: &Self, b: &Self, alpha: f64, beta: f64) -> Result<Self> {
        if a.dims().len() != 2 || b.dims().len() != 1 {
            return Err(invalid("addmv expects a matrix and vector"));
        }
        self.accumulate(&a.matmul(b)?, alpha, beta)
    }
    pub fn addr(&self, x: &Self, y: &Self, alpha: f64, beta: f64) -> Result<Self> {
        self.accumulate(&x.outer(y)?, alpha, beta)
    }
    pub fn batch_mv(&self, x: &Self, transpose: bool) -> Result<Self> {
        if self.dims().len() < 2 || x.dims().is_empty() {
            return Err(invalid("invalid matrix-vector ranks"));
        }
        let a = if transpose { self.mt()? } else { self.clone() };
        let out = a.matmul(&x.unsqueeze(x.dims().len())?)?;
        out.squeeze(out.dims().len() - 1)
    }
    pub fn batch_addmv(
        &self,
        a: &Self,
        x: &Self,
        alpha: f64,
        beta: f64,
        transpose: bool,
    ) -> Result<Self> {
        self.accumulate(&a.batch_mv(x, transpose)?, alpha, beta)
    }
    pub fn batched_addmm(
        &self,
        a: &Self,
        b: &Self,
        alpha: f64,
        beta: f64,
        reduce: bool,
    ) -> Result<Self> {
        if a.dims().len() < 2 || b.dims().len() < 2 {
            return Err(invalid("expected matrix operands"));
        }
        let c = a.matmul(b)?;
        let value = if reduce {
            c.sum(&(0..c.dims().len() - 2).collect::<Vec<_>>(), false)?
        } else {
            c
        };
        self.accumulate(&value, alpha, beta)
    }
    pub fn addbmm(&self, a: &Self, b: &Self, alpha: f64, beta: f64) -> Result<Self> {
        self.batched_addmm(a, b, alpha, beta, true)
    }
    pub fn baddbmm(&self, a: &Self, b: &Self, alpha: f64, beta: f64) -> Result<Self> {
        self.batched_addmm(a, b, alpha, beta, false)
    }
    pub fn cross(&self, rhs: &Self, dim: usize) -> Result<Self> {
        self.check_contract(rhs)?;
        let shape = self.spec.shape.broadcast_shape_binary_op(&rhs.spec.shape)?;
        let x = self.broadcast_as(&shape)?;
        let y = rhs.broadcast_as(&shape)?;
        if x.dim(dim)? != 3 {
            return Err(invalid("cross axis must have length three"));
        }
        x.roll(-1, dim)?
            .mul(&y.roll(1, dim)?)?
            .sub(&x.roll(1, dim)?.mul(&y.roll(-1, dim)?)?)
    }
    pub fn cov(&self, dim: usize, correction: usize) -> Result<Self> {
        let n = self.dim(dim)?;
        if n <= correction {
            return Err(invalid("invalid covariance correction"));
        }
        if self.dims().len() == 1 {
            return self.var(&[dim], false, correction);
        }
        let x = self.movedim(dim as isize, -2)?.to_dtype(DType::F64)?;
        let axis = x.dims().len() - 2;
        let x = x.sub(&x.narrow(axis, 0, 1)?)?;
        let centered = x.sub(&x.mean(&[axis], true)?)?;
        centered
            .gram(true)?
            .div(&x.scalar((n - correction) as f64)?)?
            .to_dtype(self.spec.dtype)
    }
    pub(super) fn identity(&self) -> Result<Self> {
        let n = self.square_size()?;
        self.constant(&Tensor::eye(n, n, 0, self.spec.dtype, &self.spec.device)?)?
            .broadcast_as(&self.spec.shape)
    }
    pub fn matrix_copy(&self, transpose: bool, alpha: f64) -> Result<Self> {
        let x = if transpose { self.mt()? } else { self.clone() };
        x.mul(&x.scalar(alpha)?)
    }
    fn symmetric(&self, upper: bool) -> Result<Self> {
        self.square_size()?;
        if upper {
            self.triu(0)?.add(&self.triu(1)?.mt()?)
        } else {
            self.tril(0)?.add(&self.tril(-1)?.mt()?)
        }
    }
    pub fn symmetric_matmul_with_side(
        &self,
        b: &Self,
        upper: bool,
        side: MatrixSide,
    ) -> Result<Self> {
        let a = self.symmetric(upper)?;
        match side {
            MatrixSide::Left => a.matmul(b),
            MatrixSide::Right => b.matmul(&a),
        }
    }
    pub fn symmetric_matmul(&self, b: &Self, upper: bool) -> Result<Self> {
        self.symmetric_matmul_with_side(b, upper, MatrixSide::Left)
    }
    pub fn symmetric_mv(&self, b: &Self, upper: bool) -> Result<Self> {
        self.symmetric_matmul(b, upper)
    }
    pub fn symmetric_rank1_update(
        &self,
        x: &Self,
        alpha: f64,
        beta: f64,
        upper: bool,
    ) -> Result<Self> {
        self.symmetric(upper)?.accumulate(&x.outer(x)?, alpha, beta)
    }
    pub fn symmetric_rank2_update(
        &self,
        x: &Self,
        y: &Self,
        alpha: f64,
        beta: f64,
        upper: bool,
    ) -> Result<Self> {
        let p = x.outer(y)?;
        self.symmetric(upper)?
            .accumulate(&p.add(&p.mt()?)?, alpha, beta)
    }
    pub fn symmetric_rank2k_update(
        &self,
        a: &Self,
        b: &Self,
        transpose: bool,
        alpha: f64,
        beta: f64,
        upper: bool,
    ) -> Result<Self> {
        if a.dims() != b.dims() {
            return Err(invalid("expected equally shaped matrices"));
        }
        let p = if transpose {
            a.mt()?.matmul(b)?
        } else {
            a.matmul(&b.mt()?)?
        };
        self.symmetric(upper)?
            .accumulate(&p.add(&p.mt()?)?, alpha, beta)
    }
    pub fn gram_update(
        &self,
        a: &Self,
        transpose: bool,
        alpha: f64,
        beta: f64,
        upper: bool,
    ) -> Result<Self> {
        self.symmetric(upper)?
            .accumulate(&a.gram(transpose)?, alpha, beta)
    }
    pub(super) fn triangle_matrix(&self, opts: TriangularOptions) -> Result<Self> {
        self.square_size()?;
        let delta = isize::from(opts.unit_diagonal);
        let mut t = if opts.upper {
            self.triu(delta)?
        } else {
            self.tril(-delta)?
        };
        if opts.unit_diagonal {
            t = t.add(&self.identity()?)?
        }
        if opts.transpose { t.mt() } else { Ok(t) }
    }
    pub fn triangular_matmul_with_options(
        &self,
        b: &Self,
        opts: TriangularOptions,
    ) -> Result<Self> {
        let a = self.triangle_matrix(opts)?;
        match opts.side {
            MatrixSide::Left => a.matmul(b),
            MatrixSide::Right => b.matmul(&a),
        }
    }
    pub fn triangular_matmul(&self, rhs: &Self, upper: bool, unit_diagonal: bool) -> Result<Self> {
        self.triangular_matmul_with_options(
            rhs,
            TriangularOptions {
                upper,
                unit_diagonal,
                ..Default::default()
            },
        )
    }
    pub fn triangular_mv(&self, rhs: &Self, upper: bool, unit_diagonal: bool) -> Result<Self> {
        self.triangular_matmul(rhs, upper, unit_diagonal)
    }
}
