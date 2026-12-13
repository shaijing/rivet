//! Public CPU F32/F64 extensions over the typed linear algebra kernels.
use super::*;
use crate::Layout;
use crate::cpu_backend::linalg::extensions::{
    self as kernels, ExtendedFloat, RankOptions, RankUpdate,
};

impl Tensor {
    /// Computes beta*C + alpha*x*x^T. Reads only C's selected triangle
    /// and returns a complete symmetric matrix.
    pub fn symmetric_rank1_update(
        &self,
        x: &Self,
        alpha: f64,
        beta: f64,
        upper: bool,
    ) -> Result<Self> {
        self.check_linear_peer(x)?;
        let output = dispatch!(
            self,
            "symmetric_rank1_update",
            rank,
            self,
            x,
            None,
            RankOptions {
                kind: RankUpdate::One,
                transpose: false,
                upper,
                alpha,
                beta
            }
        )?;
        #[cfg(feature = "autograd")]
        let output = output.record_gram(x, Some(self), false, upper, (alpha, beta))?;
        Ok(output)
    }
    /// Computes beta*C + alpha*(x*y^T + y*x^T), returning full symmetry.
    pub fn symmetric_rank2_update(
        &self,
        x: &Self,
        y: &Self,
        alpha: f64,
        beta: f64,
        upper: bool,
    ) -> Result<Self> {
        self.check_linear_peer(x)?;
        self.check_linear_peer(y)?;
        let output = dispatch!(
            self,
            "symmetric_rank2_update",
            rank,
            self,
            x,
            Some(y),
            RankOptions {
                kind: RankUpdate::Two,
                transpose: false,
                upper,
                alpha,
                beta
            }
        )?;
        #[cfg(feature = "autograd")]
        let output = output.record_rank_pair(self, x, y, false, upper, (alpha, beta))?;
        Ok(output)
    }
    /// Computes beta*C + alpha*A*A^T, or alpha*A^T*A when transpose=true.
    pub fn gram_update(
        &self,
        a: &Self,
        transpose: bool,
        alpha: f64,
        beta: f64,
        upper: bool,
    ) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if let Some(policy) = precision::pair(self, a) {
            let _guard = crate::autograd::AutocastGuard::new(None);
            return precision::full(self)?.gram_update(
                &policy.rounded(a)?,
                transpose,
                alpha,
                beta,
                upper,
            );
        }
        self.check_linear_peer(a)?;
        let output = dispatch!(
            self,
            "gram_update",
            rank,
            self,
            a,
            None,
            RankOptions {
                kind: RankUpdate::Gram,
                transpose,
                upper,
                alpha,
                beta
            }
        )?;
        #[cfg(feature = "autograd")]
        let output = output.record_gram(a, Some(self), transpose, upper, (alpha, beta))?;
        Ok(output)
    }
    /// Computes beta*C + alpha*(A*B^T+B*A^T); transpose=true instead
    /// uses A^T*B+B^T*A. A and B must have the same shape.
    pub fn symmetric_rank2k_update(
        &self,
        a: &Self,
        b: &Self,
        transpose: bool,
        alpha: f64,
        beta: f64,
        upper: bool,
    ) -> Result<Self> {
        self.check_linear_peer(a)?;
        self.check_linear_peer(b)?;
        let output = dispatch!(
            self,
            "symmetric_rank2k_update",
            rank,
            self,
            a,
            Some(b),
            RankOptions {
                kind: RankUpdate::TwoK,
                transpose,
                upper,
                alpha,
                beta
            }
        )?;
        #[cfg(feature = "autograd")]
        let output = output.record_rank_pair(self, a, b, transpose, upper, (alpha, beta))?;
        Ok(output)
    }
    /// Compute a fused broadcast product, optionally summing all batch
    /// dimensions before adding the scaled destination matrix.
    pub fn batched_addmm(
        &self,
        lhs: &Self,
        rhs: &Self,
        alpha: f64,
        beta: f64,
        reduce: bool,
    ) -> Result<Self> {
        if reduce {
            self.addbmm(lhs, rhs, alpha, beta)
        } else {
            self.baddbmm(lhs, rhs, alpha, beta)
        }
    }

    /// Adds a matrix product per broadcast batch. The addend must exactly
    /// match the resulting batch shape; no addend broadcasting occurs.
    pub fn baddbmm(&self, a: &Self, b: &Self, alpha: f64, beta: f64) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if let Some(policy) = precision::pair(a, b)
            && precision::eligible(self)
        {
            let _guard = crate::autograd::AutocastGuard::new(None);
            return precision::full(self)?.baddbmm(
                &policy.rounded(a)?,
                &policy.rounded(b)?,
                alpha,
                beta,
            );
        }
        self.check_linear_peer(a)?;
        self.check_linear_peer(b)?;
        let (a, b, shape) = broadcast_inputs(a, b, false)?;
        #[cfg(feature = "nvidia-cuda")]
        let output = if self.device().is_cuda() {
            cuda_affine_matmul(&a, &b, Some(self), shape, (alpha, beta))?
        } else {
            dispatch!(
                self, "baddbmm", batch, self, &a, &b, shape, alpha, beta, false
            )?
        };
        #[cfg(not(feature = "nvidia-cuda"))]
        let output = dispatch!(
            self, "baddbmm", batch, self, &a, &b, shape, alpha, beta, false
        )?;
        #[cfg(feature = "autograd")]
        let output =
            output.record_affine_product(Some(self), &a, &b, (alpha, beta), false, "baddbmm")?;
        Ok(output)
    }
    /// Adds the sum of all products across the broadcast batch dimensions.
    /// Writes every product directly into one matrix allocation.
    pub fn addbmm(&self, a: &Self, b: &Self, alpha: f64, beta: f64) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if let Some(policy) = precision::pair(a, b)
            && precision::eligible(self)
        {
            let _guard = crate::autograd::AutocastGuard::new(None);
            return precision::full(self)?.addbmm(
                &policy.rounded(a)?,
                &policy.rounded(b)?,
                alpha,
                beta,
            );
        }
        self.check_linear_peer(a)?;
        self.check_linear_peer(b)?;
        let (a, b, shape) = broadcast_inputs(a, b, true)?;
        #[cfg(feature = "nvidia-cuda")]
        let output = if self.device().is_cuda() {
            cuda_addbmm(self, &a, &b, shape, (alpha, beta))?
        } else {
            dispatch!(
                self, "addbmm", batch, self, &a, &b, shape, alpha, beta, true
            )?
        };
        #[cfg(not(feature = "nvidia-cuda"))]
        let output = dispatch!(
            self, "addbmm", batch, self, &a, &b, shape, alpha, beta, true
        )?;
        #[cfg(feature = "autograd")]
        let output =
            output.record_affine_product(Some(self), &a, &b, (alpha, beta), false, "addbmm")?;
        Ok(output)
    }
    /// Computes A*B or B*A using the chosen triangle of symmetric A=self.
    pub fn symmetric_matmul_with_side(
        &self,
        rhs: &Self,
        upper: bool,
        side: MatrixSide,
    ) -> Result<Self> {
        self.check_linear_peer(rhs)?;
        let options = TriangularOptions {
            upper,
            side,
            ..Default::default()
        };
        let result = dispatch!(
            self,
            "symmetric_matmul_with_side",
            structured,
            self,
            rhs,
            options,
            false,
            true
        )?;
        #[cfg(feature = "autograd")]
        let result = result.record_symmetric(self, rhs, upper, side)?;
        Ok(result)
    }
    /// Left-side triangular multiplication; unused triangle is ignored.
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
    pub fn triangular_matmul_with_options(
        &self,
        rhs: &Self,
        options: TriangularOptions,
    ) -> Result<Self> {
        self.check_linear_peer(rhs)?;
        let result = dispatch!(
            self,
            "triangular_matmul",
            structured,
            self,
            rhs,
            options,
            false,
            false
        )?;
        #[cfg(feature = "autograd")]
        let result = result.record_triangular(self, rhs, options, false)?;
        Ok(result)
    }
    /// Left-side triangular matrix-vector product, using TRMV when possible.
    pub fn triangular_mv(&self, rhs: &Self, upper: bool, unit_diagonal: bool) -> Result<Self> {
        if rhs.rank() != 1 {
            return Err(Error::InvalidRank {
                expected: 1,
                actual: rhs.rank(),
            });
        }
        self.triangular_matmul(&rhs.unsqueeze(1)?, upper, unit_diagonal)?
            .squeeze(1)
    }
    /// Solves op(A)*X=B or X*op(A)=B. Triangle refers to A before
    /// transposition. A vector RHS is supported for left-side solves.
    pub fn triangular_solve_with_options(
        &self,
        rhs: &Self,
        options: TriangularOptions,
    ) -> Result<Self> {
        self.check_linear_peer(rhs)?;
        if rhs.rank() == 1 && options.side == MatrixSide::Left {
            return self
                .triangular_solve_with_options(&rhs.unsqueeze(1)?, options)?
                .squeeze(1);
        }
        let result = dispatch!(
            self,
            "triangular_solve",
            structured,
            self,
            rhs,
            options,
            true,
            false
        )?;
        #[cfg(feature = "autograd")]
        let result = result.record_triangular(self, rhs, options, true)?;
        Ok(result)
    }
    /// Makes an independent contiguous copy, optionally transposing and
    /// scaling. A zero coefficient clears the output without reading values.
    pub fn matrix_copy(&self, transpose: bool, alpha: f64) -> Result<Self> {
        let output = dispatch!(self, "matrix_copy", matrix_copy, self, transpose, alpha)?;
        #[cfg(feature = "autograd")]
        let output = output.record_matrix_copy(self, transpose, alpha)?;
        Ok(output)
    }
    /// Returns a flattened logical index. Ties choose the first index;
    /// any NaN chooses the first NaN, consistently across BLAS providers.
    /// Empty tensors are rejected. CPU F32/F64 only.
    pub fn argmax_abs(&self) -> Result<usize> {
        if self.device().is_cuda() {
            #[cfg(feature = "autograd")]
            let data = self.detach();
            #[cfg(not(feature = "autograd"))]
            let data = self;
            return Ok(data
                .flatten_all()?
                .abs()?
                .argmax(0)?
                .cpu()?
                .to_scalar::<i64>()? as usize);
        }
        dispatch!(self, "argmax_abs", argmax_abs, self)
    }
}

fn rank<T: ExtendedFloat>(
    c: &Tensor,
    a: &Tensor,
    b: Option<&Tensor>,
    options: RankOptions,
) -> Result<Tensor> {
    if c.device().is_cuda() {
        let matrix = |x: &Tensor| -> Result<Tensor> {
            match (options.kind, x.rank()) {
                (RankUpdate::One | RankUpdate::Two, 1) => x.unsqueeze(1),
                (RankUpdate::Gram | RankUpdate::TwoK, 2) => {
                    if options.transpose {
                        x.t()
                    } else {
                        Ok(x.clone())
                    }
                }
                _ => Err(Error::InvalidArgument {
                    op: "rank_update",
                    reason: "invalid matrix or vector rank",
                }),
            }
        };
        let lhs = matrix(a)?;
        let rhs = b.map(matrix).transpose()?;
        if rhs.as_ref().is_some_and(|t| t.shape() != lhs.shape())
            || c.dims() != [lhs.dims()[0], lhs.dims()[0]]
        {
            return Err(Error::MatmulShapeMismatch {
                lhs: c.dims().to_vec(),
                rhs: lhs.dims().to_vec(),
            });
        }
        let seed = if options.beta == 0. {
            c.clone()
        } else if options.upper {
            c.triu(0)?.add(&c.triu(1)?.t()?)?
        } else {
            c.tril(0)?.add(&c.tril(-1)?.t()?)?
        };
        let result = seed.addmm(
            &lhs,
            &rhs.as_ref().unwrap_or(&lhs).t()?,
            options.alpha,
            options.beta,
        )?;
        return match rhs {
            Some(rhs) => result.addmm(&rhs, &lhs.t()?, options.alpha, 1.),
            None => Ok(result),
        };
    }
    finish(
        kernels::rank_update(
            input::<T>(c, "rank_update")?,
            input::<T>(a, "rank_update")?,
            b.map(|b| input::<T>(b, "rank_update")).transpose()?,
            options,
        )?,
        c.shape().clone(),
    )
}

pub(super) fn broadcast_matrix_inputs(a: &Tensor, b: &Tensor) -> Result<(Tensor, Tensor)> {
    if a.rank() < 2 || b.rank() < 2 {
        return Err(Error::MatmulShapeMismatch {
            lhs: a.dims().to_vec(),
            rhs: b.dims().to_vec(),
        });
    }
    let ad = a.dims();
    let bd = b.dims();
    let batch = Shape::from(ad[..ad.len() - 2].to_vec())
        .broadcast_shape_binary_op(&Shape::from(bd[..bd.len() - 2].to_vec()))?;
    let mut ashape = batch.dims().to_vec();
    ashape.extend_from_slice(&ad[ad.len() - 2..]);
    let mut bshape = batch.dims().to_vec();
    bshape.extend_from_slice(&bd[bd.len() - 2..]);
    Ok((a.broadcast_as(ashape)?, b.broadcast_as(bshape)?))
}

fn broadcast_inputs(a: &Tensor, b: &Tensor, reduce: bool) -> Result<(Tensor, Tensor, Shape)> {
    let (a, b) = broadcast_matrix_inputs(a, b)?;
    let rank = a.rank();
    let mut shape = if reduce {
        Vec::new()
    } else {
        a.dims()[..rank - 2].to_vec()
    };
    shape.extend_from_slice(&[a.dims()[rank - 2], b.dims()[rank - 1]]);
    Ok((a, b, shape.into()))
}

#[cfg(feature = "nvidia-cuda")]
fn cuda_addbmm(
    c: &Tensor,
    a: &Tensor,
    b: &Tensor,
    shape: Shape,
    (alpha, beta): (f64, f64),
) -> Result<Tensor> {
    let rank = a.rank();
    if a.dims()[rank - 1] != b.dims()[rank - 2] || c.shape() != &shape {
        return Err(Error::MatmulShapeMismatch {
            lhs: a.dims().to_vec(),
            rhs: b.dims().to_vec(),
        });
    }
    let (alpha, beta) = match c.dtype() {
        DType::F32 => (f64::from(alpha as f32), f64::from(beta as f32)),
        DType::F64 => (alpha, beta),
        dtype => {
            return Err(Error::UnsupportedDTypeForOp {
                op: "addbmm",
                dtype,
            });
        }
    };
    let run = || {
        let m = shape.dims()[0];
        let n = shape.dims()[1];
        let batches = Shape::from(a.dims()[..rank - 2].to_vec()).checked_elem_count()?;
        let sum = if alpha == 0. || batches == 0 || a.dims()[rank - 1] == 0 {
            if beta == 0. {
                return Tensor::zeros(shape, c.dtype(), c.device());
            }
            return c.affine(beta, 0.);
        } else {
            let mut dims = a.dims()[..rank - 2].to_vec();
            dims.extend([m, n]);
            cuda_affine_matmul(a, b, None, dims.into(), (alpha, 0.))?
                .reshape([batches, m, n])?
                .sum(0)?
        };
        if beta == 0. {
            Ok(sum)
        } else {
            sum.add(&c.affine(beta, 0.)?)
        }
    };
    #[cfg(feature = "autograd")]
    return crate::autograd::no_grad(run);
    #[cfg(not(feature = "autograd"))]
    run()
}

fn batch<T: ExtendedFloat>(
    c: &Tensor,
    a: &Tensor,
    b: &Tensor,
    shape: Shape,
    alpha: f64,
    beta: f64,
    reduce: bool,
) -> Result<Tensor> {
    finish(
        linalg::batched_fused(
            input::<T>(a, "batch")?,
            input::<T>(b, "batch")?,
            Some(input::<T>(c, "batch")?),
            alpha,
            beta,
            reduce,
        )?,
        shape,
    )
}
fn structured<T: ExtendedFloat>(
    a: &Tensor,
    b: &Tensor,
    o: TriangularOptions,
    solve: bool,
    symmetric: bool,
) -> Result<Tensor> {
    #[cfg(feature = "nvidia-cuda")]
    if let (Storage::Cuda(lhs), Storage::Cuda(rhs)) = (a.storage(), b.storage()) {
        if solve
            && !o.unit_diagonal
            && a.rank() == 2
            && a.dims()[0] == a.dims()[1]
            && a.dims()[0] != 0
        {
            let zeros = a
                .diagonal(0, 0, 1)?
                .to_dtype(DType::F64)?
                .eq_scalar(0f64)?
                .to_dtype(crate::DType::F32)?;
            if zeros.max_all()?.cpu()?.to_scalar::<f32>()? != 0. {
                let index = zeros.argmax(0)?.cpu()?.to_scalar::<i64>()? as usize;
                return Err(Error::SingularMatrix { index });
            }
        }
        let output = lhs.structured(a.layout(), rhs, b.layout(), o, solve, symmetric)?;
        return Tensor::from_exact_owned_storage(Storage::Cuda(output), b.shape().clone());
    }
    finish(
        kernels::structured(
            input::<T>(a, "structured")?,
            input::<T>(b, "structured")?,
            o,
            solve,
            symmetric,
        )?,
        b.shape().clone(),
    )
}
fn matrix_copy<T: ExtendedFloat>(x: &Tensor, transpose: bool, alpha: f64) -> Result<Tensor> {
    if x.device().is_cuda() {
        if x.rank() != 2 {
            return Err(Error::InvalidRank {
                expected: 2,
                actual: x.rank(),
            });
        }
        let x = if transpose { x.t()? } else { x.clone() };
        if alpha == 0. {
            return x.zeros_like();
        }
        return x.affine(alpha, 0.);
    }
    let out = kernels::matrix_copy(input::<T>(x, "matrix_copy")?, transpose, alpha)?;
    let dims = x.dims();
    let shape = if transpose {
        (dims[1], dims[0])
    } else {
        (dims[0], dims[1])
    };
    finish(out, shape)
}
fn argmax_abs<T: ExtendedFloat>(x: &Tensor) -> Result<usize> {
    kernels::argmax_abs(input::<T>(x, "argmax_abs")?)
}

impl ExclusiveTensor {
    pub(super) fn check_peer(&self, x: &Tensor) -> Result<()> {
        if self.dtype != x.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype,
                rhs: x.dtype(),
            });
        }
        if !self.device.same_device(x.device()) {
            return Err(Error::DeviceMismatch);
        }
        Ok(())
    }
    fn check_shape_peer(&self, x: &Tensor) -> Result<()> {
        self.check_peer(x)?;
        if self.layout.shape() != x.shape() {
            return Err(Error::ShapeMismatchBinary {
                lhs: self.layout.dims().to_vec(),
                rhs: x.dims().to_vec(),
            });
        }
        Ok(())
    }
    /// Computes beta*self + alpha*A*B per broadcast batch in the existing
    /// contiguous CPU F32/F64 view. Its shape must exactly match the result.
    /// Zero coefficients ignore operand values, including NaNs.
    pub fn baddbmm(&mut self, a: &Tensor, b: &Tensor, alpha: f64, beta: f64) -> Result<()> {
        check_untracked!("baddbmm", a, b);
        self.check_peer(a)?;
        self.check_peer(b)?;
        dispatch_exclusive!(
            self,
            "baddbmm",
            update_batch,
            self,
            a,
            b,
            alpha,
            beta,
            false
        )
    }

    /// Adds the ordered sum of broadcast batch products into this contiguous
    /// matrix. beta scales the destination once, before any products are added.
    pub fn addbmm(&mut self, a: &Tensor, b: &Tensor, alpha: f64, beta: f64) -> Result<()> {
        check_untracked!("addbmm", a, b);
        self.check_peer(a)?;
        self.check_peer(b)?;
        dispatch_exclusive!(self, "addbmm", update_batch, self, a, b, alpha, beta, true)
    }

    /// Overwrites this contiguous matrix with A*A^T, or A^T*A when transpose
    /// is true. Existing destination values are ignored, including NaNs.
    pub fn gram(&mut self, a: &Tensor, transpose: bool) -> Result<()> {
        check_untracked!("gram", a);
        self.check_peer(a)?;
        dispatch_exclusive!(self, "gram", update_gram, self, a, transpose)
    }

    /// Computes beta*self + alpha*A*A^T (A^T*A when transpose=true), reading
    /// only the selected seed triangle and publishing a full symmetric matrix.
    pub fn gram_update(
        &mut self,
        a: &Tensor,
        transpose: bool,
        alpha: f64,
        beta: f64,
        upper: bool,
    ) -> Result<()> {
        check_untracked!("gram_update", a);
        self.check_peer(a)?;
        dispatch_exclusive!(
            self,
            "gram_update",
            update_rank,
            self,
            a,
            None,
            RankOptions {
                kind: RankUpdate::Gram,
                transpose,
                upper,
                alpha,
                beta
            }
        )
    }

    /// Computes beta*self + alpha*x*x^T in this contiguous matrix, using only
    /// the selected seed triangle and mirroring the result to the other half.
    pub fn symmetric_rank1_update(
        &mut self,
        x: &Tensor,
        alpha: f64,
        beta: f64,
        upper: bool,
    ) -> Result<()> {
        check_untracked!("symmetric_rank1_update", x);
        self.check_peer(x)?;
        dispatch_exclusive!(
            self,
            "symmetric_rank1_update",
            update_rank,
            self,
            x,
            None,
            RankOptions {
                kind: RankUpdate::One,
                transpose: false,
                upper,
                alpha,
                beta
            }
        )
    }

    /// Computes beta*self + alpha*(x*y^T+y*x^T) in this contiguous matrix.
    /// Only the selected seed triangle is read; the result is fully symmetric.
    pub fn symmetric_rank2_update(
        &mut self,
        x: &Tensor,
        y: &Tensor,
        alpha: f64,
        beta: f64,
        upper: bool,
    ) -> Result<()> {
        check_untracked!("symmetric_rank2_update", x, y);
        self.check_peer(x)?;
        self.check_peer(y)?;
        dispatch_exclusive!(
            self,
            "symmetric_rank2_update",
            update_rank,
            self,
            x,
            Some(y),
            RankOptions {
                kind: RankUpdate::Two,
                transpose: false,
                upper,
                alpha,
                beta
            }
        )
    }

    /// Computes beta*self + alpha*(A*B^T+B*A^T), or A^T*B+B^T*A when
    /// transpose=true, preserving the selected-triangle seed semantics.
    pub fn symmetric_rank2k_update(
        &mut self,
        a: &Tensor,
        b: &Tensor,
        transpose: bool,
        alpha: f64,
        beta: f64,
        upper: bool,
    ) -> Result<()> {
        check_untracked!("symmetric_rank2k_update", a, b);
        self.check_peer(a)?;
        self.check_peer(b)?;
        dispatch_exclusive!(
            self,
            "symmetric_rank2k_update",
            update_rank,
            self,
            a,
            Some(b),
            RankOptions {
                kind: RankUpdate::TwoK,
                transpose,
                upper,
                alpha,
                beta
            }
        )
    }

    /// Updates an exclusive contiguous matrix without allocating an output.
    pub fn addmm(&mut self, a: &Tensor, b: &Tensor, alpha: f64, beta: f64) -> Result<()> {
        check_untracked!("addmm", a, b);
        self.check_peer(a)?;
        self.check_peer(b)?;
        dispatch_exclusive!(self, "addmm", update_mm, self, a, b, alpha, beta)
    }
    /// Updates an exclusive contiguous vector without allocating an output.
    pub fn addmv(&mut self, a: &Tensor, x: &Tensor, alpha: f64, beta: f64) -> Result<()> {
        check_untracked!("addmv", a, x);
        self.check_peer(a)?;
        self.check_peer(x)?;
        dispatch_exclusive!(self, "addmv", update_mv, self, a, x, alpha, beta)
    }
    /// Computes beta*self + alpha*x*y^T in the existing allocation.
    pub fn addr(&mut self, x: &Tensor, y: &Tensor, alpha: f64, beta: f64) -> Result<()> {
        check_untracked!("addr", x, y);
        self.check_peer(x)?;
        self.check_peer(y)?;
        dispatch_exclusive!(self, "addr", update_outer, self, x, y, alpha, beta)
    }
    /// Fused self <- alpha*x + beta*self. Zero coefficients ignore their
    /// operand values, including NaNs. Exact peer shapes are required.
    pub fn axpby(&mut self, alpha: f64, x: &Tensor, beta: f64) -> Result<()> {
        check_untracked!("axpby", x);
        self.check_shape_peer(x)?;
        dispatch_exclusive!(self, "axpby", update_axpby, self, alpha, x, beta)
    }
    /// Copies a matching tensor's logical values into the existing view.
    pub fn copy_from(&mut self, x: &Tensor) -> Result<()> {
        check_untracked!("copy_from", x);
        self.check_shape_peer(x)?;
        dispatch_exclusive!(self, "copy_from", update_copy, self, x)
    }
    /// Applies x'=c*x+s*y and y'=c*y-s*x to two separate exclusive views.
    pub fn rotate(&mut self, y: &mut Self, c: f64, s: f64) -> Result<()> {
        self.check_exclusive_peer(y)?;
        dispatch_exclusive!(self, "rotate", update_rotate, self, y, c, s)
    }
    pub fn swap(&mut self, y: &mut Self) -> Result<()> {
        self.check_exclusive_peer(y)?;
        dispatch_exclusive!(self, "swap", update_swap, self, y)
    }
    fn check_exclusive_peer(&self, y: &Self) -> Result<()> {
        if self.dtype != y.dtype {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype,
                rhs: y.dtype,
            });
        }
        if !self.device.same_device(&y.device) {
            return Err(Error::DeviceMismatch);
        }
        if self.layout.shape() != y.layout.shape() {
            return Err(Error::ShapeMismatchBinary {
                lhs: self.layout.dims().to_vec(),
                rhs: y.layout.dims().to_vec(),
            });
        }
        Ok(())
    }
}

fn matrix_dims(t: &ExclusiveTensor) -> Result<[usize; 2]> {
    let [m, n] = *t.layout.dims() else {
        return Err(Error::InvalidRank {
            expected: 2,
            actual: t.layout.dims().len(),
        });
    };
    Ok([m, n])
}

fn update_batch<T: ExtendedFloat>(
    t: &mut ExclusiveTensor,
    a: &Tensor,
    b: &Tensor,
    alpha: f64,
    beta: f64,
    reduce: bool,
) -> Result<()> {
    let op = if reduce { "addbmm" } else { "baddbmm" };
    let (a, b, shape) = broadcast_inputs(a, b, reduce)?;
    if t.layout.shape() != &shape {
        return Err(Error::ShapeMismatchBinary {
            lhs: t.layout.dims().to_vec(),
            rhs: shape.dims().to_vec(),
        });
    }
    let a = input::<T>(&a, op)?;
    let b = input::<T>(&b, op)?;
    linalg::batched_into(
        mutable_values::<T>(t, op)?,
        shape.dims(),
        a,
        b,
        alpha,
        beta,
        reduce,
    )
}

fn update_gram<T: ExtendedFloat>(
    t: &mut ExclusiveTensor,
    a: &Tensor,
    transpose: bool,
) -> Result<()> {
    let dims = matrix_dims(t)?;
    let a = input::<T>(a, "gram")?;
    linalg::gram_into(mutable_values::<T>(t, "gram")?, &dims, a, transpose)
}

fn update_rank<T: ExtendedFloat>(
    t: &mut ExclusiveTensor,
    a: &Tensor,
    b: Option<&Tensor>,
    options: RankOptions,
) -> Result<()> {
    let dims = matrix_dims(t)?;
    let a = input::<T>(a, "rank_update")?;
    let b = b.map(|b| input::<T>(b, "rank_update")).transpose()?;
    kernels::rank_update_into(mutable_values::<T>(t, "rank_update")?, &dims, a, b, options)
}

fn update_mm<T: ExtendedFloat>(
    t: &mut ExclusiveTensor,
    a: &Tensor,
    b: &Tensor,
    alpha: f64,
    beta: f64,
) -> Result<()> {
    let dims = matrix_dims(t)?;
    let a = input::<T>(a, "addmm")?;
    let b = input::<T>(b, "addmm")?;
    kernels::matmul_into(mutable_values::<T>(t, "addmm")?, &dims, a, b, alpha, beta)
}
fn update_mv<T: ExtendedFloat>(
    t: &mut ExclusiveTensor,
    a: &Tensor,
    x: &Tensor,
    alpha: f64,
    beta: f64,
) -> Result<()> {
    let [m] = *t.layout.dims() else {
        return Err(Error::InvalidRank {
            expected: 1,
            actual: t.layout.dims().len(),
        });
    };
    let [k] = *x.dims() else {
        return Err(Error::InvalidRank {
            expected: 1,
            actual: x.rank(),
        });
    };
    let layout = Layout::new(
        (k, 1).into(),
        vec![x.stride()[0], 1],
        x.layout().start_offset(),
    )?;
    let x = Input::new(values::<T>(x, "addmv")?, &layout)?;
    let a = input::<T>(a, "addmv")?;
    kernels::matmul_into(mutable_values::<T>(t, "addmv")?, &[m, 1], a, x, alpha, beta)
}
fn update_outer<T: ExtendedFloat>(
    t: &mut ExclusiveTensor,
    x: &Tensor,
    y: &Tensor,
    alpha: f64,
    beta: f64,
) -> Result<()> {
    let dims = matrix_dims(t)?;
    let x = input::<T>(x, "addr")?;
    let y = input::<T>(y, "addr")?;
    kernels::outer_into(mutable_values::<T>(t, "addr")?, &dims, x, y, alpha, beta)
}
fn update_axpby<T: ExtendedFloat>(
    t: &mut ExclusiveTensor,
    alpha: f64,
    x: &Tensor,
    beta: f64,
) -> Result<()> {
    let x = input::<T>(x, "axpby")?;
    kernels::axpby(mutable_values::<T>(t, "axpby")?, x, alpha, beta);
    Ok(())
}
fn update_copy<T: ExtendedFloat>(t: &mut ExclusiveTensor, x: &Tensor) -> Result<()> {
    let x = input::<T>(x, "copy_from")?;
    kernels::copy_into(mutable_values::<T>(t, "copy_from")?, x, false, 1.0);
    Ok(())
}
fn update_rotate<T: ExtendedFloat>(
    x: &mut ExclusiveTensor,
    y: &mut ExclusiveTensor,
    c: f64,
    s: f64,
) -> Result<()> {
    kernels::rotate(
        mutable_values::<T>(x, "rotate")?,
        mutable_values::<T>(y, "rotate")?,
        c,
        s,
    );
    Ok(())
}
fn update_swap<T: ExtendedFloat>(x: &mut ExclusiveTensor, y: &mut ExclusiveTensor) -> Result<()> {
    kernels::swap(
        mutable_values::<T>(x, "swap")?,
        mutable_values::<T>(y, "swap")?,
    );
    Ok(())
}

/// Constructs a Givens rotation: returns (c,s,r) with c*a+s*b=r and
/// c*b-s*a=0. Rejects nonfinite inputs; intermediate scaling avoids overflow.
pub fn givens_rotation(a: f64, b: f64) -> Option<(f64, f64, f64)> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    Some(kernels::givens(a, b))
}
