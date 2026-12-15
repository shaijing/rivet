use super::*;

#[pymethods]
impl PyExpr {
    fn qr(&self) -> PyResult<(Self, Self)> {
        self.inner
            .qr()
            .map(|(x, y)| (Self { inner: x }, Self { inner: y }))
            .map_err(invalid)
    }

    fn lu(&self) -> PyResult<(Self, Self, Self)> {
        self.inner
            .lu()
            .map(|(a, b, c)| (Self { inner: a }, Self { inner: b }, Self { inner: c }))
            .map_err(invalid)
    }

    #[pyo3(signature=(upper=false))]
    fn eigh(&self, upper: bool) -> PyResult<(Self, Self)> {
        self.inner
            .eigh(upper)
            .map(|(x, y)| (Self { inner: x }, Self { inner: y }))
            .map_err(invalid)
    }

    fn eig(&self) -> PyResult<(Self, Self)> {
        self.inner
            .eig()
            .map(|(x, y)| (Self { inner: x }, Self { inner: y }))
            .map_err(invalid)
    }

    fn svd(&self) -> PyResult<(Self, Self, Self)> {
        self.inner
            .svd()
            .map(|(a, b, c)| (Self { inner: a }, Self { inner: b }, Self { inner: c }))
            .map_err(invalid)
    }

    fn slogdet(&self) -> PyResult<(Self, Self)> {
        self.inner
            .slogdet()
            .map(|(x, y)| (Self { inner: x }, Self { inner: y }))
            .map_err(invalid)
    }

    fn matrix_exp(&self) -> PyResult<Self> {
        Self::wrap(self.inner.matrix_exp())
    }

    fn det(&self) -> PyResult<Self> {
        Self::wrap(self.inner.det())
    }

    fn pinv(&self) -> PyResult<Self> {
        Self::wrap(self.inner.pinv())
    }

    #[pyo3(signature=(upper=false))]
    fn cholesky(&self, upper: bool) -> PyResult<Self> {
        Self::wrap(self.inner.cholesky(upper))
    }

    fn inverse(&self) -> PyResult<Self> {
        Self::wrap(self.inner.inverse())
    }

    fn svdvals(&self) -> PyResult<Self> {
        Self::wrap(self.inner.svdvals())
    }

    #[pyo3(signature=(upper=false))]
    fn eigvalsh(&self, upper: bool) -> PyResult<Self> {
        Self::wrap(self.inner.eigvalsh(upper))
    }

    fn matrix_power(&self, exponent: i64) -> PyResult<Self> {
        Self::wrap(self.inner.matrix_power(exponent))
    }

    fn lstsq(&self, rhs: &PyExpr) -> PyResult<Self> {
        Self::wrap(self.inner.lstsq(&rhs.inner))
    }

    #[pyo3(signature=(rhs,transpose=false,vector=false))]
    fn solve_with_options(&self, rhs: &PyExpr, transpose: bool, vector: bool) -> PyResult<Self> {
        Self::wrap(self.inner.solve_with_options(&rhs.inner, transpose, vector))
    }

    fn solve(&self, rhs: &PyExpr) -> PyResult<Self> {
        Self::wrap(self.inner.solve(&rhs.inner))
    }

    #[pyo3(signature=(columns,row_ptr,rhs,transpose=false))]
    fn sparse_solve(
        &self,
        columns: &PyTensor,
        row_ptr: &PyTensor,
        rhs: &PyExpr,
        transpose: bool,
    ) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .sparse_solve(&columns.inner, &row_ptr.inner, &rhs.inner, transpose),
        )
    }

    #[pyo3(signature=(rhs,upper=false,unit_diagonal=false,transpose=false,side="left"))]
    fn batch_triangular_solve(
        &self,
        rhs: &PyExpr,
        upper: bool,
        unit_diagonal: bool,
        transpose: bool,
        side: &str,
    ) -> PyResult<Self> {
        Self::wrap(self.inner.batch_triangular_solve(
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

    #[pyo3(signature=(rhs,upper=false,unit_diagonal=false,transpose=false,side="left"))]
    fn batch_triangular_solve_vector(
        &self,
        rhs: &PyExpr,
        upper: bool,
        unit_diagonal: bool,
        transpose: bool,
        side: &str,
    ) -> PyResult<Self> {
        Self::wrap(self.inner.batch_triangular_solve_vector(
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

    #[pyo3(signature=(rhs,upper=false,unit_diagonal=false,transpose=false,side="left"))]
    fn triangular_solve_with_options(
        &self,
        rhs: &PyExpr,
        upper: bool,
        unit_diagonal: bool,
        transpose: bool,
        side: &str,
    ) -> PyResult<Self> {
        Self::wrap(self.inner.triangular_solve_with_options(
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
    fn triangular_solve(&self, rhs: &PyExpr, upper: bool, unit_diagonal: bool) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .triangular_solve(&rhs.inner, upper, unit_diagonal),
        )
    }

    #[pyo3(signature=(rhs,upper=false,vector=false))]
    fn cholesky_solve(&self, rhs: &PyExpr, upper: bool, vector: bool) -> PyResult<Self> {
        Self::wrap(self.inner.cholesky_solve(&rhs.inner, upper, vector))
    }
}
