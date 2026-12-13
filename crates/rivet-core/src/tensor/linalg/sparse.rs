use super::*;

fn invalid(reason: &'static str) -> Error {
    Error::InvalidArgument {
        op: "sparse_solve",
        reason,
    }
}

impl Tensor {
    /// Solve one square CSR system with CPU F32/F64 values and RHS [n] or
    /// [n,k]. Indices are zero-based integers. Duplicate entries sum.
    /// Transpose swaps the two matrix axes before solving. Pivoting uses
    /// F64 arithmetic with exact zero detection and no regularization.
    /// Fill-in can grow to quadratic storage for poorly ordered systems.
    pub fn sparse_solve(
        &self,
        columns: &Self,
        row_ptr: &Self,
        rhs: &Self,
        transpose: bool,
    ) -> Result<Self> {
        check_untracked!("sparse_solve", columns, row_ptr);
        self.check_linear_peer(rhs)?;
        if self.rank() != 1
            || columns.shape() != self.shape()
            || row_ptr.rank() != 1
            || row_ptr.elem_count() == 0
        {
            return Err(invalid(
                "expected equal-length values and columns vectors and nonempty row_ptr",
            ));
        }
        if !columns.dtype().is_int() || !row_ptr.dtype().is_int() {
            return Err(invalid("columns and row_ptr must have integer dtype"));
        }
        let n = row_ptr.elem_count() - 1;
        if !matches!(rhs.rank(), 1 | 2) || rhs.dims()[0] != n {
            return Err(invalid(
                "RHS must have shape [n] or [n, k] for n = len(row_ptr) - 1",
            ));
        }
        let pointers = row_ptr.to_dtype(DType::I64)?.cpu()?.to_vec::<i64>()?;
        if pointers[0] != 0
            || usize::try_from(pointers[n]).ok() != Some(self.elem_count())
            || pointers.windows(2).any(|v| v[0] > v[1])
        {
            return Err(invalid(
                "row_ptr must start at 0, be nondecreasing and end at the number of entries",
            ));
        }
        let rows = Tensor::from_exact_writer(self.shape(), self.device(), |out| {
            for (i, range) in pointers.windows(2).enumerate() {
                out.extend_repeated(i as i64, (range[1] - range[0]) as usize)?;
            }
            Ok(())
        })?;
        let cols = columns.to_dtype(DType::I64)?;
        let (rows, cols) = if transpose {
            (&cols, &rows)
        } else {
            (&rows, &cols)
        };
        if rhs.rank() == 1 {
            self.solve_coordinates(rows, cols, &rhs.unsqueeze(1)?)?
                .squeeze(1)
        } else {
            self.solve_coordinates(rows, cols, rhs)
        }
    }

    pub(crate) fn solve_coordinates(&self, rows: &Self, cols: &Self, b: &Self) -> Result<Self> {
        if self.device().is_cuda() {
            let n = b.dims()[0];
            let coords = Tensor::stack(&[rows, cols], 1)?;
            let matrix = Tensor::zeros([n, n], self.dtype(), self.device())?
                .scatter_nd(&coords, self, true)?;
            return matrix.solve(b);
        }
        let output = dispatch!(self, "sparse_solve", solve, self, rows, cols, b)?;
        #[cfg(feature = "autograd")]
        let output = output.record_linear_solve(self, b, Some((rows, cols)))?;
        Ok(output)
    }
}

fn solve<T: LinearFloat + WithDType>(
    a: &Tensor,
    rows: &Tensor,
    cols: &Tensor,
    b: &Tensor,
) -> Result<Tensor> {
    let values = linalg::sparse::solve(
        input::<T>(a, "sparse_solve")?,
        &rows.to_vec::<i64>()?,
        &cols.to_vec::<i64>()?,
        input::<T>(b, "sparse_solve")?,
    )?;
    finish(values, b.shape())
}
