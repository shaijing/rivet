//! Diagonal views, triangular selection and vector statistics.

use rivet_kernels::buffer::StridedBufferRef;

use crate::backend::xla::PjrtBufferExt;
use crate::tensor::Tensor;
use crate::tensor::ops::Eager;
use crate::{Device, Error, Layout, Result, Shape};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Linear;
    167: Diagonal => Tensor::diagonal, View, Fixed(1) -> Tensor [offset, dim1, dim2] => linear jvp(Linear) ir(Diagonal "rivet.diagonal") lowering(Decomposition, cpu_all);
    168: Diag => Tensor::diag, Composite, Fixed(1) -> Tensor [offset] => linear jvp(Linear) ir(Offset "rivet.diag") lowering(Decomposition, cpu_all);
    169: Trace => Tensor::trace, Composite, Fixed(1) -> Tensor [offset, dim1, dim2] => linear jvp(Linear) ir(Diagonal "rivet.trace") lowering(Decomposition shared(all));
    170: Tril => Tensor::tril, Kernel, Fixed(1) -> Tensor [diagonal] => linear jvp(Linear) ir(Offset "rivet.tril") lowering(Decomposition shared(all));
    171: Triu => Tensor::triu, Kernel, Fixed(1) -> Tensor [diagonal] => linear jvp(Linear) ir(Offset "rivet.triu") lowering(Decomposition shared(all));
    172: TrilMask => Tensor::tril_mask, Factory, Fixed(0) -> Tensor [shape, diagonal, device] => factory eager(cpu all) jvp(Independent);
    173: TriuMask => Tensor::triu_mask, Factory, Fixed(0) -> Tensor [shape, diagonal, device] => factory eager(cpu all) jvp(Independent);
    174: Cross => Tensor::cross, Kernel, Fixed(2) -> Tensor [dim] => linear jvp(Bilinear) ir(Axis "rivet.cross") lowering(Decomposition, cpu_all);
    185: VectorNorm => Tensor::vector_norm, Kernel, Fixed(1) -> Tensor [dim, p, keepdim] => reduce jvp(Custom) jet(Recurrence) batch(Reduction) ir(VectorNorm "rivet.vector_norm") lowering(Decomposition, cpu_float);
    186: Normalize => Tensor::normalize, Kernel, Fixed(1) -> Tensor [dim, p, eps] => preserve jvp(Custom) jet(Recurrence) batch(Reduction) ir(Normalize "rivet.normalize") lowering(Decomposition, cpu_float);
    187: CosineSimilarity => Tensor::cosine_similarity, Kernel, Fixed(2) -> Tensor [dim, eps] => reduce jvp(Custom) jet(Recurrence) batch(Reduction) ir(CosineSimilarity "rivet.cosine_similarity") lowering(Decomposition, cpu_float);
    188: Cov => Tensor::cov, Kernel, Fixed(1) -> Tensor [dim, correction] => linear jvp(Custom) jet(Recurrence) ir(Correction "rivet.cov") lowering(Decomposition shared(float) => structured);
}

impl Tensor {
    /// Keep all other axes in order and append a shared diagonal axis.
    /// Positive offsets advance on dim2. Negative offsets advance on dim1.
    pub fn diagonal(&self, offset: isize, dim1: usize, dim2: usize) -> Result<Self> {
        bind(primitives::Diagonal, [self], (offset, dim1, dim2))
    }

    /// Extract a diagonal view of a matrix or place a vector into a fresh
    /// zero-filled square matrix.
    pub fn diag(&self, offset: isize) -> Result<Self> {
        bind(primitives::Diag, [self], offset)
    }

    /// Sum one diagonal per matrix, removing the two selected axes.
    pub fn trace(&self, offset: isize, dim1: usize, dim2: usize) -> Result<Self> {
        bind(primitives::Trace, [self], (offset, dim1, dim2))
    }

    /// Keep entries on or below the given diagonal of the last two axes.
    pub fn tril(&self, diagonal: isize) -> Result<Self> {
        bind(primitives::Tril, [self], diagonal)
    }

    /// Keep entries on or above the given diagonal of the last two axes.
    pub fn triu(&self, diagonal: isize) -> Result<Self> {
        bind(primitives::Triu, [self], diagonal)
    }

    /// U8 exclusion mask for tril. Nonzero entries are outside the triangle.
    pub fn tril_mask(shape: impl Into<Shape>, diagonal: isize, device: &Device) -> Result<Self> {
        bind(primitives::TrilMask, (), (shape, diagonal, device))
    }

    /// U8 exclusion mask for triu. Nonzero entries are outside the triangle.
    pub fn triu_mask(shape: impl Into<Shape>, diagonal: isize, device: &Device) -> Result<Self> {
        bind(primitives::TriuMask, (), (shape, diagonal, device))
    }
}

fn triangle(shape: Shape, diagonal: isize, upper: bool, device: &Device) -> Result<Tensor> {
    if shape.rank() < 2 {
        return Err(Error::InvalidArgument {
            op: "triangle",
            reason: "expected at least two dimensions",
        });
    }
    Tensor::from_exact_writer(&shape, device, |out| {
        Ok(rivet_kernels::factory::triangle_mask(
            shape.dims(),
            diagonal,
            upper,
            &mut out.builder,
        )?)
    })
}

impl Tensor {
    /// Lp norm along one axis. p=0 counts nonzero entries and +inf uses
    /// the largest absolute value. Empty lanes reduce to zero.
    pub fn vector_norm(&self, dim: usize, p: f64, keepdim: bool) -> Result<Self> {
        bind(primitives::VectorNorm, [self], (dim, p, keepdim))
    }

    /// Divide each vector by max(norm, eps). A zero vector remains zero,
    /// including when eps is zero.
    pub fn normalize(&self, dim: usize, p: f64, eps: f64) -> Result<Self> {
        bind(primitives::Normalize, [self], (dim, p, eps))
    }

    /// Broadcast inputs, normalize each L2 norm separately with eps, and
    /// compute their dot product in F64. The vector axis is removed.
    pub fn cosine_similarity(&self, rhs: &Self, dim: usize, eps: f64) -> Result<Self> {
        bind(primitives::CosineSimilarity, [self, rhs], (dim, eps))
    }

    /// Cross product of length-three vectors along the broadcast output axis.
    pub fn cross(&self, rhs: &Self, dim: usize) -> Result<Self> {
        bind(primitives::Cross, [self, rhs], dim)
    }

    /// Covariance over the observation axis. The final remaining axis
    /// identifies variables and earlier axes identify independent batches.
    /// A rank-one input yields its scalar variance.
    pub fn cov(&self, dim: usize, correction: usize) -> Result<Self> {
        bind(primitives::Cov, [self], (dim, correction))
    }
}

impl Eager<[&Tensor; 1], (isize, usize, usize)> for primitives::Diagonal {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (offset, dim1, dim2): (isize, usize, usize),
    ) -> Result<Self::Output> {
        let rows = this.dim(dim1)?;
        let cols = this.dim(dim2)?;
        if dim1 == dim2 {
            return Err(Error::DuplicateAxis { dim: dim1 });
        }
        let (row, col) = if offset < 0 {
            (offset.unsigned_abs(), 0)
        } else {
            (0, offset as usize)
        };
        let width = rows.saturating_sub(row).min(cols.saturating_sub(col));
        let mut dims = this.dims().to_vec();
        let mut strides = this.stride()?.to_vec();
        for axis in [dim1.max(dim2), dim1.min(dim2)] {
            dims.remove(axis);
            strides.remove(axis);
        }
        dims.push(width);
        let mut start = this.layout()?.start_offset();
        if width != 0 && this.elem_count() != 0 {
            for (axis, shift) in [(dim1, row), (dim2, col)] {
                start = shift
                    .checked_mul(this.stride()?[axis])
                    .and_then(|delta| start.checked_add(delta))
                    .ok_or(Error::StorageOutOfBounds)?;
            }
        }
        let stride = this.stride()?[dim1]
            .checked_add(this.stride()?[dim2])
            .ok_or(Error::StorageOutOfBounds)?;
        strides.push(stride);
        this.with_shared_storage(Layout::new(dims.into(), strides, start)?)
    }
}

impl Eager<[&Tensor; 1], isize> for primitives::Diag {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], offset: isize) -> Result<Self::Output> {
        match this.rank() {
            2 => this.diagonal(offset, 0, 1),
            1 => {
                let side = this.dims()[0]
                    .checked_add(offset.unsigned_abs())
                    .ok_or(Error::ShapeElementCountOverflow)?;
                this.with_storage(|storage, layout| {
                    numeric_type!(this.dtype(), |T| {
                        let input = StridedBufferRef::new(storage.as_slice::<T>()?, layout)?;
                        Tensor::from_exact_writer([side, side], this.device(), |out| {
                            Ok(rivet_kernels::factory::diag(
                                input,
                                offset,
                                &mut out.builder,
                            )?)
                        })
                    })
                })
            }
            _ => Err(Error::InvalidArgument {
                op: "diag",
                reason: "expected a vector or matrix",
            }),
        }
    }
}

impl Eager<[&Tensor; 1], (isize, usize, usize)> for primitives::Trace {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (offset, dim1, dim2): (isize, usize, usize),
    ) -> Result<Self::Output> {
        let view = this.diagonal(offset, dim1, dim2)?;
        let axis = view.rank() - 1;
        if view.dims()[axis] == 0 {
            return Tensor::zeros(&view.dims()[..axis], this.dtype(), this.device());
        }
        view.sum(axis)
    }
}

impl Eager<[&Tensor; 1], isize> for primitives::Tril {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], isize> for primitives::Triu {
    type Output = Tensor;
}

impl<S: Into<Shape>> Eager<(), (S, isize, &Device)> for primitives::TrilMask {
    type Output = Tensor;

    fn eager(self, (): (), (shape, diagonal, device): (S, isize, &Device)) -> Result<Self::Output> {
        triangle(shape.into(), diagonal, false, device)
    }
}

impl<S: Into<Shape>> Eager<(), (S, isize, &Device)> for primitives::TriuMask {
    type Output = Tensor;

    fn eager(self, (): (), (shape, diagonal, device): (S, isize, &Device)) -> Result<Self::Output> {
        triangle(shape.into(), diagonal, true, device)
    }
}

impl Eager<[&Tensor; 1], (usize, f64, bool)> for primitives::VectorNorm {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], (usize, f64, f64)> for primitives::Normalize {
    type Output = Tensor;
}

impl Eager<[&Tensor; 2], (usize, f64)> for primitives::CosineSimilarity {
    type Output = Tensor;
}

impl Eager<[&Tensor; 2], usize> for primitives::Cross {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], (usize, usize)> for primitives::Cov {
    type Output = Tensor;
}
