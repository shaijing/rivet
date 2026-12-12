//! Real positive-definite factorizations. Only the selected triangle is
//! read. Compute each pivot in double precision, including for F32 input.
use super::{LinearFloat, Tensor, TriangularOptions, finish, values};
use crate::{DType, Error, Result, cpu_backend::buffer::AlignedBufferBuilder};

impl Tensor {
    /// Lower L with A = L Lᵀ, or upper U with A = Uᵀ U. The opposite
    /// triangle of the input and of the input tangent is ignored.
    pub fn cholesky(&self, upper: bool) -> Result<Self> {
        if upper {
            return self.t()?.cholesky(false)?.t()?.contiguous();
        }
        let output = dispatch!(self, "cholesky", factor, self)?;
        #[cfg(feature = "autograd")]
        let output = output.record_cholesky(self)?;
        Ok(output)
    }

    /// Solve from a Cholesky factor. With vector=true the final RHS axis
    /// is the system size. Otherwise the last two axes are rows and columns.
    pub fn cholesky_solve(&self, rhs: &Self, upper: bool, vector: bool) -> Result<Self> {
        let solve = |b: &Tensor, transpose| {
            let options = TriangularOptions {
                upper,
                transpose,
                ..Default::default()
            };
            if vector {
                self.batch_triangular_solve_vector(b, options)
            } else {
                self.batch_triangular_solve(b, options)
            }
        };
        solve(&solve(rhs, upper)?, !upper)
    }
}

fn factor<T: LinearFloat>(a: &Tensor) -> Result<Tensor> {
    let [.., m, n] = *a.dims() else {
        return Err(Error::InvalidArgument {
            op: "cholesky",
            reason: "expected [..., n, n]",
        });
    };
    if m != n {
        return Err(Error::InvalidArgument {
            op: "cholesky",
            reason: "expected square matrices",
        });
    }
    let mut out = AlignedBufferBuilder::<T>::new(a.elem_count())?;
    if a.elem_count() != 0 {
        let mut workspace = AlignedBufferBuilder::new(n * n)?;
        workspace.extend_repeated(0f64, n * n)?;
        let mut workspace = workspace.finish()?;
        let l = workspace.as_mut_slice();
        let data = values::<T>(a, "cholesky")?;
        let split = a.rank() - 2;
        let row = a.layout().stride()[split];
        let col = a.layout().stride()[split + 1];
        for (batch, base) in a.layout().block_offsets(split).enumerate() {
            for i in 0..n {
                for j in 0..=i {
                    let mut rem = data[base + i * row + j * col].to_f64();
                    for k in 0..j {
                        rem -= l[i * n + k] * l[j * n + k];
                    }
                    l[i * n + j] = if i == j {
                        if !rem.is_finite() || rem <= 0. {
                            return Err(Error::NotPositiveDefinite { batch, index: i });
                        }
                        rem.sqrt()
                    } else {
                        rem / l[j * n + j]
                    };
                }
            }
            out.extend_exact(l.iter().copied().map(T::from_f64))?;
        }
    }
    finish(out.finish()?, a.shape())
}
