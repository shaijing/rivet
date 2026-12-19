//! Diagonal views, triangular selection and vector statistics.
use super::BinaryOp;
use super::element::{BinaryElement, ReduceElement};
use crate::tensor::Tensor;
use crate::tensor::ValidatedValues;
use crate::tensor::ops::Eager;
use crate::{DType, Device, Error, Layout, Result, Shape};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Linear;
    167: Diagonal => Tensor::diagonal, View, Fixed(1) -> Tensor [offset, dim1, dim2] => linear, NoKernel jvp(Linear) ir(Diagonal "rivet.diagonal") lowering(Decomposition, cpu);
    168: Diag => Tensor::diag, Composite, Fixed(1) -> Tensor [offset] => linear, NoKernel jvp(Linear) ir(Offset "rivet.diag") lowering(Decomposition, cpu);
    169: Trace => Tensor::trace, Composite, Fixed(1) -> Tensor [offset, dim1, dim2] => linear, NoKernel jvp(Linear) ir(Diagonal "rivet.trace") lowering(Decomposition shared(all));
    170: Tril => Tensor::tril, Kernel, Fixed(1) -> Tensor [diagonal] => linear, Structured jvp(Linear) ir(Offset "rivet.tril") lowering(Decomposition shared(all));
    171: Triu => Tensor::triu, Kernel, Fixed(1) -> Tensor [diagonal] => linear, Structured jvp(Linear) ir(Offset "rivet.triu") lowering(Decomposition shared(all));
    172: TrilMask => Tensor::tril_mask, Factory, Fixed(0) -> Tensor [shape, diagonal, device] => factory, Factory jvp(Independent);
    173: TriuMask => Tensor::triu_mask, Factory, Fixed(0) -> Tensor [shape, diagonal, device] => factory, Factory jvp(Independent);
    174: Cross => Tensor::cross, Kernel, Fixed(2) -> Tensor [dim] => linear, Structured jvp(Bilinear) ir(Axis "rivet.cross") lowering(Decomposition, cpu);
    185: VectorNorm => Tensor::vector_norm, Kernel, Fixed(1) -> Tensor [dim, p, keepdim] => reduce, Structured jvp(Custom) jet(Recurrence) ir(VectorNorm "rivet.vector_norm") lowering(Decomposition, cpu);
    186: Normalize => Tensor::normalize, Kernel, Fixed(1) -> Tensor [dim, p, eps] => preserve, Structured jvp(Custom) jet(Recurrence) ir(Normalize "rivet.normalize") lowering(Decomposition, cpu);
    187: CosineSimilarity => Tensor::cosine_similarity, Kernel, Fixed(2) -> Tensor [dim, eps] => reduce, Structured jvp(Custom) jet(Recurrence) ir(CosineSimilarity "rivet.cosine_similarity") lowering(Decomposition, cpu);
    188: Cov => Tensor::cov, Kernel, Fixed(1) -> Tensor [dim, correction] => linear, Structured jvp(Custom) jet(Recurrence) ir(Correction "rivet.cov") lowering(Decomposition shared(float) => structured);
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

// Return the half-open interval retained in a row without overflowing on
// isize::MIN or on offsets larger than the matrix width.
fn interval(row: usize, cols: usize, diagonal: isize, upper: bool) -> (usize, usize) {
    let cutoff = row as i128 + diagonal as i128;
    if upper {
        (cutoff.clamp(0, cols as i128) as usize, cols)
    } else {
        (0, (cutoff + 1).clamp(0, cols as i128) as usize)
    }
}

fn triangle(
    shape: Shape,
    diagonal: isize,
    upper: bool,
    device: &Device,
    input: Option<&Tensor>,
) -> Result<Tensor> {
    if shape.rank() < 2 {
        return Err(Error::InvalidArgument {
            op: "triangle",
            reason: "expected at least two dimensions",
        });
    }
    let axis = shape.rank() - 1;
    let rows = shape.dims()[axis - 1];
    let cols = shape.dims()[axis];
    let count = shape.checked_elem_count()?;
    if let Some(x) = input {
        x.with_storage(|storage, layout| {
            numeric_type!(x.dtype(), |T| {
                let values = ValidatedValues::new(storage.as_slice::<T>()?, layout)?;
                Tensor::from_exact_writer(shape, device, |out| {
                    if count == 0 {
                        return Ok(());
                    }
                    let step = layout.stride()[axis];
                    for (i, base) in layout.block_offsets(axis).enumerate() {
                        let (lo, hi) = interval(i % rows, cols, diagonal, upper);
                        out.extend_repeated(T::default(), lo)?;
                        if hi > lo {
                            values.append_run(&mut out.builder, base + lo * step, hi - lo, step)?;
                        }
                        out.extend_repeated(T::default(), cols - hi)?;
                    }
                    Ok(())
                })
            })
        })
    } else {
        Tensor::from_exact_writer(shape, device, |out| {
            if count == 0 {
                return Ok(());
            }
            for _ in 0..count / (rows * cols) {
                for row in 0..rows {
                    let (lo, hi) = interval(row, cols, diagonal, upper);
                    out.extend_repeated(1u8, lo)?;
                    out.extend_repeated(0, hi - lo)?;
                    out.extend_repeated(1, cols - hi)?;
                }
            }
            Ok(())
        })
    }
}

fn invalid(op: &'static str, reason: &'static str) -> Error {
    Error::InvalidArgument { op, reason }
}

fn float_input(x: &Tensor, op: &'static str) -> Result<()> {
    if !x.dtype().is_float() {
        return Err(Error::UnsupportedDTypeForOp {
            op,
            dtype: x.dtype(),
        });
    }
    Ok(())
}

fn broadcast_pair(x: &Tensor, y: &Tensor) -> Result<(Tensor, Tensor)> {
    if x.dtype() != y.dtype() {
        return Err(Error::DTypeMismatch {
            lhs: x.dtype(),
            rhs: y.dtype(),
        });
    }
    if !x.device().same_device(y.device()) {
        return Err(Error::DeviceMismatch);
    }
    let shape = x.shape().broadcast_shape_binary_op(y.shape())?;
    Ok((x.broadcast_as(&shape)?, y.broadcast_as(&shape)?))
}

// Move the vector axis to the end of the layout only. The resulting prefix
// offsets follow the logical order of the reduced output.
fn lanes(x: &Tensor, dim: usize) -> Result<Layout> {
    let mut order: Vec<_> = (0..x.rank()).filter(|&d| d != dim).collect();
    order.push(dim);
    x.layout()?.permute(&order)
}

fn reduced_shape(x: &Tensor, dim: usize, keepdim: bool) -> Shape {
    x.shape().clone().reduced(&[dim], keepdim)
}

// Store a norm as scale * factor so that normalization still works when
// a finite vector's norm overflows the output dtype.
struct ScaledNorm {
    scale: f64,
    factor: f64,
}

impl ScaledNorm {
    fn compute<T: ReduceElement>(
        data: &[T],
        base: usize,
        width: usize,
        step: usize,
        p: f64,
    ) -> Self {
        let value = |i: usize| data[base + i * step].to_f64().abs();
        let visits = if step == 0 { 1 } else { width };
        if p == 0. {
            let hits = (0..visits).filter(|&i| value(i) != 0.).count();
            return Self {
                scale: if step == 0 && hits != 0 {
                    width as f64
                } else {
                    hits as f64
                },
                factor: 1.,
            };
        }
        let mut scale = 0.0f64;
        for i in 0..visits {
            let v = value(i);
            if v.is_nan() {
                return Self {
                    scale: v,
                    factor: 1.,
                };
            }
            scale = scale.max(v);
        }
        if scale == 0. || scale.is_infinite() || p.is_infinite() {
            return Self { scale, factor: 1. };
        }
        let factor = if step == 0 {
            (width as f64).powf(p.recip())
        } else if p == 2. {
            (0..width)
                .map(|i| {
                    let z = value(i) / scale;
                    z * z
                })
                .sum::<f64>()
                .sqrt()
        } else if p == 1. {
            (0..width).map(|i| value(i) / scale).sum()
        } else {
            (0..width)
                .map(|i| (value(i) / scale).powf(p))
                .sum::<f64>()
                .powf(p.recip())
        };
        Self { scale, factor }
    }

    fn divide(&self, x: f64, eps: f64) -> f64 {
        if self.scale == 0. {
            return 0.;
        }
        if self.scale * self.factor < eps {
            x / eps
        } else {
            (x / self.scale) / self.factor
        }
    }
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
                let size = side
                    .checked_mul(side)
                    .ok_or(Error::ShapeElementCountOverflow)?;
                this.with_storage(|storage, layout| {
                    numeric_type!(this.dtype(), |T| {
                        let values = storage.as_slice::<T>()?;
                        Tensor::from_exact_writer([side, side], this.device(), |out| {
                            let mut cursor = 0;
                            for (i, pos) in layout.strided_index().enumerate() {
                                let index = if offset < 0 {
                                    (i + offset.unsigned_abs()) * side + i
                                } else {
                                    i * side + i + offset as usize
                                };
                                out.extend_repeated(T::default(), index - cursor)?;
                                out.write_next(values[pos])?;
                                cursor = index + 1;
                            }
                            out.extend_repeated(T::default(), size - cursor)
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

    fn eager(self, [this]: [&Tensor; 1], diagonal: isize) -> Result<Self::Output> {
        triangle(
            this.shape().clone(),
            diagonal,
            false,
            this.device(),
            Some(this),
        )
    }
}

impl Eager<[&Tensor; 1], isize> for primitives::Triu {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], diagonal: isize) -> Result<Self::Output> {
        triangle(
            this.shape().clone(),
            diagonal,
            true,
            this.device(),
            Some(this),
        )
    }
}

impl<S: Into<Shape>> Eager<(), (S, isize, &Device)> for primitives::TrilMask {
    type Output = Tensor;

    fn eager(self, (): (), (shape, diagonal, device): (S, isize, &Device)) -> Result<Self::Output> {
        triangle(shape.into(), diagonal, false, device, None)
    }
}

impl<S: Into<Shape>> Eager<(), (S, isize, &Device)> for primitives::TriuMask {
    type Output = Tensor;

    fn eager(self, (): (), (shape, diagonal, device): (S, isize, &Device)) -> Result<Self::Output> {
        triangle(shape.into(), diagonal, true, device, None)
    }
}

impl Eager<[&Tensor; 1], (usize, f64, bool)> for primitives::VectorNorm {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (dim, p, keepdim): (usize, f64, bool),
    ) -> Result<Self::Output> {
        let width = this.dim(dim)?;
        float_input(this, "vector_norm")?;
        if p.is_nan() || p < 0. {
            return Err(invalid("vector_norm", "p must be nonnegative"));
        }
        let shape = reduced_shape(this, dim, keepdim);
        if this.elem_count() == 0 {
            return Tensor::zeros(shape, this.dtype(), this.device());
        }
        if this.rank() == 1 && this.stride()?[0] != 0 {
            if p == 2. {
                return this.norm()?.view(shape);
            }
            if p == 1. && matches!(this.dtype(), DType::F32 | DType::F64) {
                return this.norm_l1()?.view(shape);
            }
        }
        let layout = lanes(this, dim)?;
        let step = this.stride()?[dim];
        this.with_storage(|storage, _| {
            numeric_type!(this.dtype(), |T| {
                let data = storage.as_slice::<T>()?;
                Tensor::from_exact_iter(
                    layout.as_ref().block_offsets(this.rank() - 1).map(|base| {
                        let n = ScaledNorm::compute(data, base, width, step, p);
                        <T as ReduceElement>::from_f64(n.scale * n.factor)
                    }),
                    shape,
                    this.device(),
                )
            })
        })
    }
}

impl Eager<[&Tensor; 1], (usize, f64, f64)> for primitives::Normalize {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (dim, p, eps): (usize, f64, f64)) -> Result<Self::Output> {
        let width = this.dim(dim)?;
        float_input(this, "normalize")?;
        if p.is_nan() || p <= 0. {
            return Err(invalid("normalize", "p must be positive"));
        }
        if eps < 0. || !eps.is_finite() {
            return Err(invalid("normalize", "eps must be finite and nonnegative"));
        }
        if this.elem_count() == 0 {
            return this.force_contiguous();
        }
        let layout = lanes(this, dim)?;
        let step = this.stride()?[dim];
        let inner = this.dims()[dim + 1..].iter().product::<usize>();
        this.with_storage(|storage, _| {
            numeric_type!(this.dtype(), |T| {
                let data = storage.as_slice::<T>()?;
                let count = this.elem_count();
                let mut output = this
                    .device()
                    .storage_from_exact_writer::<T, _>(count, |out| {
                        out.extend_repeated(T::default(), count)
                    })?;
                let values = output.as_mut_slice::<T>()?;
                for (lane, base) in layout.as_ref().block_offsets(this.rank() - 1).enumerate() {
                    let n = ScaledNorm::compute(data, base, width, step, p);
                    let dst = (lane / inner) * width * inner + lane % inner;
                    for i in 0..width {
                        let x = ReduceElement::to_f64(data[base + i * step]);
                        values[dst + i * inner] = <T as ReduceElement>::from_f64(n.divide(x, eps));
                    }
                }
                Tensor::from_exact_owned_storage(output, this.shape().clone())
            })
        })
    }
}

impl Eager<[&Tensor; 2], (usize, f64)> for primitives::CosineSimilarity {
    type Output = Tensor;

    fn eager(self, [this, rhs]: [&Tensor; 2], (dim, eps): (usize, f64)) -> Result<Self::Output> {
        float_input(this, "cosine_similarity")?;
        if eps < 0. || !eps.is_finite() {
            return Err(invalid(
                "cosine_similarity",
                "eps must be finite and nonnegative",
            ));
        }
        let (a, b) = broadcast_pair(this, rhs)?;
        let width = a.dim(dim)?;
        let shape = reduced_shape(&a, dim, false);
        if a.elem_count() == 0 {
            return Tensor::zeros(shape, a.dtype(), a.device());
        }
        let (la, lb) = (lanes(&a, dim)?, lanes(&b, dim)?);
        let (sa, sb) = (a.stride()?[dim], b.stride()?[dim]);
        let starts = la
            .as_ref()
            .block_offsets(a.rank() - 1)
            .zip(lb.as_ref().block_offsets(b.rank() - 1));
        a.with_storage(|left, _| {
            b.with_storage(|right, _| {
                numeric_type!(a.dtype(), |T| {
                    let x = left.as_slice::<T>()?;
                    let y = right.as_slice::<T>()?;
                    Tensor::from_exact_iter(
                        starts.map(|(i, j)| {
                            let nx = ScaledNorm::compute(x, i, width, sa, 2.);
                            let ny = ScaledNorm::compute(y, j, width, sb, 2.);
                            let dot = |k| {
                                nx.divide(ReduceElement::to_f64(x[i + k * sa]), eps)
                                    * ny.divide(ReduceElement::to_f64(y[j + k * sb]), eps)
                            };
                            let value = if sa == 0 && sb == 0 {
                                dot(0) * width as f64
                            } else {
                                (0..width).map(dot).sum()
                            };
                            <T as ReduceElement>::from_f64(value)
                        }),
                        shape,
                        a.device(),
                    )
                })
            })
        })
    }
}

impl Eager<[&Tensor; 2], usize> for primitives::Cross {
    type Output = Tensor;

    fn eager(self, [this, rhs]: [&Tensor; 2], dim: usize) -> Result<Self::Output> {
        let (a, b) = broadcast_pair(this, rhs)?;
        if a.dim(dim)? != 3 {
            return Err(invalid("cross", "the vector axis must have length three"));
        }
        if a.elem_count() == 0 {
            return a.force_contiguous();
        }
        let (sa, sb) = (a.stride()?[dim], b.stride()?[dim]);
        let inner = a.dims()[dim + 1..].iter().product::<usize>();
        // Each component reads the other two coordinates of the same lane.
        // Walking logical output order lets us write directly into the result.
        let starts = a.layout()?.strided_index().zip(b.layout()?.strided_index());
        a.with_storage(|left, _| {
            b.with_storage(|right, _| {
                numeric_type!(a.dtype(), |T| {
                    let x = left.as_slice::<T>()?;
                    let y = right.as_slice::<T>()?;
                    Tensor::from_exact_writer(a.shape(), a.device(), |out| {
                        for (index, (i, j)) in starts.enumerate() {
                            let k = (index / inner) % 3;
                            let (u, v) = [(1, 2), (2, 0), (0, 1)][k];
                            let (i, j) = (i - k * sa, j - k * sb);
                            let xy = T::apply(BinaryOp::Mul, x[i + u * sa], y[j + v * sb])?;
                            let yx = T::apply(BinaryOp::Mul, x[i + v * sa], y[j + u * sb])?;
                            out.write_next(T::apply(BinaryOp::Sub, xy, yx)?)?;
                        }
                        Ok(())
                    })
                })
            })
        })
    }
}

impl Eager<[&Tensor; 1], (usize, usize)> for primitives::Cov {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (dim, correction): (usize, usize),
    ) -> Result<Self::Output> {
        let n = this.dim(dim)?;
        float_input(this, "cov")?;
        if n <= correction {
            return Err(Error::InvalidReduction {
                op: "cov",
                dim,
                minimum: correction.saturating_add(1),
                actual: n,
            });
        }
        if this.rank() == 1 {
            return this.var_with_correction(dim, correction);
        }
        let x = this
            .movedim(dim as isize, -2)?
            .to_dtype(crate::DType::F64)?;
        let axis = x.rank() - 2;
        // Shift before averaging to retain small variations on a large offset.
        let shifted = x.broadcast_sub(&x.narrow(axis, 0, 1)?)?;
        let centered = shifted.broadcast_sub(&shifted.mean_keepdim(axis)?)?;
        let gram = if centered.rank() == 2 {
            centered.gram(true)?
        } else {
            centered.t()?.broadcast_matmul(&centered)?
        };
        gram.div_scalar((n - correction) as f64)?
            .to_dtype(this.dtype())
    }
}
