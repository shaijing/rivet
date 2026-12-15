use super::*;

#[pymethods]
impl PyExpr {
    fn tensordot_axes(&self, rhs: &PyExpr, count: usize) -> PyResult<Self> {
        Self::wrap(self.inner.tensordot_axes(&rhs.inner, count))
    }

    fn tensordot(&self, rhs: &PyExpr, left: Vec<isize>, right: Vec<isize>) -> PyResult<Self> {
        Self::wrap(self.inner.tensordot(&rhs.inner, &left, &right))
    }

    #[staticmethod]
    fn einsum(equation: &str, operands: Vec<PyRef<'_, PyExpr>>) -> PyResult<Self> {
        Self::wrap(Expr::einsum(
            equation,
            &operands.iter().map(|a| &a.inner).collect::<Vec<_>>(),
        ))
    }

    fn outer(&self, rhs: &PyExpr) -> PyResult<Self> {
        Self::wrap(self.inner.outer(&rhs.inner))
    }

    #[pyo3(signature=(transpose=false))]
    fn gram(&self, transpose: bool) -> PyResult<Self> {
        Self::wrap(self.inner.gram(transpose))
    }

    #[pyo3(signature=(dim=-1,correction=1))]
    fn cov(&self, dim: isize, correction: usize) -> PyResult<Self> {
        Self::wrap(self.inner.cov(self.axis(dim)?, correction))
    }

    #[pyo3(signature=(x,transpose=false))]
    fn batch_mv(&self, x: &PyExpr, transpose: bool) -> PyResult<Self> {
        Self::wrap(self.inner.batch_mv(&x.inner, transpose))
    }

    #[pyo3(signature=(rhs,dim=-1))]
    fn cross(&self, rhs: &PyExpr, dim: isize) -> PyResult<Self> {
        Self::wrap(self.inner.cross(&rhs.inner, self.axis(dim)?))
    }

    #[pyo3(signature=(a,b,alpha=1.,beta=1.))]
    fn addmm(&self, a: &PyExpr, b: &PyExpr, alpha: f64, beta: f64) -> PyResult<Self> {
        Self::wrap(self.inner.addmm(&a.inner, &b.inner, alpha, beta))
    }

    #[pyo3(signature=(a,b,alpha=1.,beta=1.))]
    fn addmv(&self, a: &PyExpr, b: &PyExpr, alpha: f64, beta: f64) -> PyResult<Self> {
        Self::wrap(self.inner.addmv(&a.inner, &b.inner, alpha, beta))
    }

    #[pyo3(signature=(a,b,alpha=1.,beta=1.))]
    fn addr(&self, a: &PyExpr, b: &PyExpr, alpha: f64, beta: f64) -> PyResult<Self> {
        Self::wrap(self.inner.addr(&a.inner, &b.inner, alpha, beta))
    }

    #[pyo3(signature=(a,b,alpha=1.,beta=1.))]
    fn baddbmm(&self, a: &PyExpr, b: &PyExpr, alpha: f64, beta: f64) -> PyResult<Self> {
        Self::wrap(self.inner.baddbmm(&a.inner, &b.inner, alpha, beta))
    }

    #[pyo3(signature=(a,b,alpha=1.,beta=1.))]
    fn addbmm(&self, a: &PyExpr, b: &PyExpr, alpha: f64, beta: f64) -> PyResult<Self> {
        Self::wrap(self.inner.addbmm(&a.inner, &b.inner, alpha, beta))
    }

    #[pyo3(signature=(a,b,alpha=1.,beta=1.,reduce=false))]
    fn batched_addmm(
        &self,
        a: &PyExpr,
        b: &PyExpr,
        alpha: f64,
        beta: f64,
        reduce: bool,
    ) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .batched_addmm(&a.inner, &b.inner, alpha, beta, reduce),
        )
    }

    #[pyo3(signature=(a,b,alpha=1.,beta=1.,transpose=false))]
    fn batch_addmv(
        &self,
        a: &PyExpr,
        b: &PyExpr,
        alpha: f64,
        beta: f64,
        transpose: bool,
    ) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .batch_addmv(&a.inner, &b.inner, alpha, beta, transpose),
        )
    }

    #[pyo3(signature=(transpose=false,alpha=1.))]
    fn matrix_copy(&self, transpose: bool, alpha: f64) -> PyResult<Self> {
        Self::wrap(self.inner.matrix_copy(transpose, alpha))
    }

    #[pyo3(signature=(a,transpose=false,alpha=1.,beta=1.,upper=false))]
    fn gram_update(
        &self,
        a: &PyExpr,
        transpose: bool,
        alpha: f64,
        beta: f64,
        upper: bool,
    ) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .gram_update(&a.inner, transpose, alpha, beta, upper),
        )
    }

    #[pyo3(signature=(x,alpha=1.,beta=1.,upper=false))]
    fn symmetric_rank1_update(
        &self,
        x: &PyExpr,
        alpha: f64,
        beta: f64,
        upper: bool,
    ) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .symmetric_rank1_update(&x.inner, alpha, beta, upper),
        )
    }

    #[pyo3(signature=(x,y,alpha=1.,beta=1.,upper=false))]
    fn symmetric_rank2_update(
        &self,
        x: &PyExpr,
        y: &PyExpr,
        alpha: f64,
        beta: f64,
        upper: bool,
    ) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .symmetric_rank2_update(&x.inner, &y.inner, alpha, beta, upper),
        )
    }

    #[pyo3(signature=(a,b,transpose=false,alpha=1.,beta=1.,upper=false))]
    #[allow(clippy::too_many_arguments)]
    fn symmetric_rank2k_update(
        &self,
        a: &PyExpr,
        b: &PyExpr,
        transpose: bool,
        alpha: f64,
        beta: f64,
        upper: bool,
    ) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .symmetric_rank2k_update(&a.inner, &b.inner, transpose, alpha, beta, upper),
        )
    }

    #[pyo3(signature=(rhs,upper=false))]
    fn symmetric_matmul(&self, rhs: &PyExpr, upper: bool) -> PyResult<Self> {
        Self::wrap(self.inner.symmetric_matmul(&rhs.inner, upper))
    }

    #[pyo3(signature=(rhs,upper=false,side="left"))]
    fn symmetric_matmul_with_side(&self, rhs: &PyExpr, upper: bool, side: &str) -> PyResult<Self> {
        Self::wrap(self.inner.symmetric_matmul_with_side(
            &rhs.inner,
            upper,
            match side {
                "left" => rivet_core::MatrixSide::Left,
                "right" => rivet_core::MatrixSide::Right,
                _ => return Err(PyValueError::new_err("expected left or right side")),
            },
        ))
    }

    #[pyo3(signature=(rhs,upper=false))]
    fn symmetric_mv(&self, rhs: &PyExpr, upper: bool) -> PyResult<Self> {
        Self::wrap(self.inner.symmetric_mv(&rhs.inner, upper))
    }

    #[pyo3(signature=(rhs,upper=false,unit_diagonal=false))]
    fn triangular_matmul(&self, rhs: &PyExpr, upper: bool, unit_diagonal: bool) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .triangular_matmul(&rhs.inner, upper, unit_diagonal),
        )
    }

    #[pyo3(signature=(rhs,upper=false,unit_diagonal=false,transpose=false,side="left"))]
    fn triangular_matmul_with_options(
        &self,
        rhs: &PyExpr,
        upper: bool,
        unit_diagonal: bool,
        transpose: bool,
        side: &str,
    ) -> PyResult<Self> {
        Self::wrap(self.inner.triangular_matmul_with_options(
            &rhs.inner,
            rivet_core::TriangularOptions {
                upper,
                unit_diagonal,
                transpose,
                side: match side {
                    "left" => rivet_core::MatrixSide::Left,
                    "right" => rivet_core::MatrixSide::Right,
                    _ => return Err(PyValueError::new_err("expected left or right side")),
                },
            },
        ))
    }

    #[pyo3(signature=(rhs,upper=false,unit_diagonal=false))]
    fn triangular_mv(&self, rhs: &PyExpr, upper: bool, unit_diagonal: bool) -> PyResult<Self> {
        Self::wrap(self.inner.triangular_mv(&rhs.inner, upper, unit_diagonal))
    }
}
