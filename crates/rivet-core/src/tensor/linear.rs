//! Diagonal views, triangular selection and vector statistics.
use super::Tensor;
#[cfg(feature = "autograd")]
use crate::autograd::precision;
use crate::cpu_backend::utils::{BinaryElement, ReduceElement, ValidatedValues};
use crate::ops::BinaryOp;
use crate::{DType, Device, Error, Layout, Result, Shape, WithDType};

impl Tensor {
    /// Keep all other axes in order and append a shared diagonal axis.
    /// Positive offsets advance on dim2. Negative offsets advance on dim1.
    pub fn diagonal(&self, offset: isize, dim1: usize, dim2: usize) -> Result<Self> {
        let rows = self.dim(dim1)?;
        let cols = self.dim(dim2)?;
        if dim1 == dim2 {
            return Err(Error::DuplicateAxis { dim: dim1 });
        }
        let (row, col) = if offset < 0 {
            (offset.unsigned_abs(), 0)
        } else {
            (0, offset as usize)
        };
        let width = rows.saturating_sub(row).min(cols.saturating_sub(col));
        let diagonal = |layout: &Layout| {
            let mut dims = layout.dims().to_vec();
            let mut strides = layout.stride().to_vec();
            for axis in [dim1.max(dim2), dim1.min(dim2)] {
                dims.remove(axis);
                strides.remove(axis);
            }
            dims.push(width);
            let mut start = layout.start_offset();
            if width != 0 && layout.elem_count() != 0 {
                for (axis, shift) in [(dim1, row), (dim2, col)] {
                    start = shift
                        .checked_mul(layout.stride()[axis])
                        .and_then(|delta| start.checked_add(delta))
                        .ok_or(Error::StorageOutOfBounds)?;
                }
            }
            let stride = layout.stride()[dim1]
                .checked_add(layout.stride()[dim2])
                .ok_or(Error::StorageOutOfBounds)?;
            strides.push(stride);
            Layout::new(dims.into(), strides, start)
        };
        let output = self.with_shared_storage(diagonal(self.layout())?)?;
        #[cfg(feature = "autograd")]
        let output = output.record_selection(self, |layout| Ok((diagonal(layout)?, Vec::new())))?;
        Ok(output)
    }

    /// Extract a diagonal view of a matrix or place a vector into a fresh
    /// zero-filled square matrix.
    pub fn diag(&self, offset: isize) -> Result<Self> {
        match self.rank() {
            2 => self.diagonal(offset, 0, 1),
            1 => {
                let side = self.dims()[0]
                    .checked_add(offset.unsigned_abs())
                    .ok_or(Error::ShapeElementCountOverflow)?;
                let size = side
                    .checked_mul(side)
                    .ok_or(Error::ShapeElementCountOverflow)?;
                if self.device().is_cuda() {
                    let start = if offset < 0 {
                        offset.unsigned_abs() * side
                    } else {
                        offset as usize
                    };
                    let positions = Layout::new(self.shape().clone(), vec![side + 1], start)?;
                    let output = self.fold_layout(&positions, &[side, side])?;
                    #[cfg(feature = "autograd")]
                    let output =
                        output.record_shape(self, || crate::autograd::ShapeRule::Diag(offset))?;
                    return Ok(output);
                }
                let output = self.with_cpu_storage_inner(|storage, layout| {
                    numeric_type!(self.dtype(), |T| {
                        let values = T::cpu_storage_ref_as_slice(storage)?;
                        Self::from_exact_writer([side, side], self.device(), |out| {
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
                })?;
                #[cfg(feature = "autograd")]
                let output =
                    output.record_shape(self, || crate::autograd::ShapeRule::Diag(offset))?;
                Ok(output)
            }
            _ => Err(Error::InvalidArgument {
                op: "diag",
                reason: "expected a vector or matrix",
            }),
        }
    }

    /// Sum one diagonal per matrix, removing the two selected axes.
    pub fn trace(&self, offset: isize, dim1: usize, dim2: usize) -> Result<Self> {
        let view = self.diagonal(offset, dim1, dim2)?;
        let axis = view.rank() - 1;
        if view.dims()[axis] == 0 {
            let output = Self::zeros(&view.dims()[..axis], self.dtype(), self.device())?;
            #[cfg(feature = "autograd")]
            let output = output.record_index(self, || {
                Ok(crate::autograd::IndexRule::Empty(self.shape().clone()))
            })?;
            return Ok(output);
        }
        view.sum(axis)
    }

    /// Keep entries on or below the given diagonal of the last two axes.
    pub fn tril(&self, diagonal: isize) -> Result<Self> {
        let output = triangle(
            self.shape().clone(),
            diagonal,
            false,
            self.device(),
            Some(self),
        )?;
        #[cfg(feature = "autograd")]
        let output = output.record_shape(self, || {
            crate::autograd::ShapeRule::Triangle(diagonal, false)
        })?;
        Ok(output)
    }

    /// Keep entries on or above the given diagonal of the last two axes.
    pub fn triu(&self, diagonal: isize) -> Result<Self> {
        let output = triangle(
            self.shape().clone(),
            diagonal,
            true,
            self.device(),
            Some(self),
        )?;
        #[cfg(feature = "autograd")]
        let output = output.record_shape(self, || {
            crate::autograd::ShapeRule::Triangle(diagonal, true)
        })?;
        Ok(output)
    }

    /// U8 exclusion mask for tril. Nonzero entries are outside the triangle.
    pub fn tril_mask(shape: impl Into<Shape>, diagonal: isize, device: &Device) -> Result<Self> {
        triangle(shape.into(), diagonal, false, device, None)
    }

    /// U8 exclusion mask for triu. Nonzero entries are outside the triangle.
    pub fn triu_mask(shape: impl Into<Shape>, diagonal: isize, device: &Device) -> Result<Self> {
        triangle(shape.into(), diagonal, true, device, None)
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
    if device.is_cuda()
        && let Some(x) = input
    {
        let mask = triangle([rows, cols].into(), diagonal, upper, device, None)?;
        return mask.where_cond(&Tensor::zeros((), x.dtype(), device)?, x);
    }
    if let Some(x) = input {
        x.with_cpu_storage_inner(|storage, layout| {
            numeric_type!(x.dtype(), |T| {
                let values = ValidatedValues::new(T::cpu_storage_ref_as_slice(storage)?, layout)?;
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
    x.layout().permute(&order)
}

fn reduced_shape(x: &Tensor, dim: usize, keepdim: bool) -> Shape {
    let mut dims = x.dims().to_vec();
    if keepdim {
        dims[dim] = 1;
    } else {
        dims.remove(dim);
    }
    dims.into()
}

// Store a norm as scale * factor so that normalization still works when
// a finite vector's norm overflows the output dtype.
pub(crate) struct ScaledNorm {
    pub(crate) scale: f64,
    pub(crate) factor: f64,
    // The p-th root may round to exactly one for large finite p.
    #[cfg(feature = "autograd")]
    pub(crate) mass: f64,
}

impl ScaledNorm {
    pub(crate) fn compute<T: ReduceElement>(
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
                #[cfg(feature = "autograd")]
                mass: 1.,
            };
        }
        let mut scale = 0.0f64;
        for i in 0..visits {
            let v = value(i);
            if v.is_nan() {
                return Self {
                    scale: v,
                    factor: 1.,
                    #[cfg(feature = "autograd")]
                    mass: 1.,
                };
            }
            scale = scale.max(v);
        }
        if scale == 0. || scale.is_infinite() || p.is_infinite() {
            return Self {
                scale,
                factor: 1.,
                #[cfg(feature = "autograd")]
                mass: 1.,
            };
        }
        let mass = if step == 0 {
            width as f64
        } else if p == 2. {
            (0..width)
                .map(|i| {
                    let z = value(i) / scale;
                    z * z
                })
                .sum::<f64>()
        } else if p == 1. {
            (0..width).map(|i| value(i) / scale).sum()
        } else {
            (0..width).map(|i| (value(i) / scale).powf(p)).sum::<f64>()
        };
        let factor = if p == 1. {
            mass
        } else if p == 2. && step != 0 {
            mass.sqrt()
        } else {
            mass.powf(p.recip())
        };
        Self {
            scale,
            factor,
            #[cfg(feature = "autograd")]
            mass,
        }
    }

    pub(crate) fn divide(&self, x: f64, eps: f64) -> f64 {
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
    // Normalize in scaled coordinates to avoid squaring the original magnitude.
    fn scaled_cuda_vector(&self, dim: usize, p: f64) -> Result<(Self, Self, Self)> {
        let wide = self.to_dtype(DType::F64)?;
        let magnitude = wide.abs()?;
        let scale = magnitude.max_keepdim(dim)?;
        let zero = scale.eq_scalar(0f64)?;
        let safe = zero.where_cond(&scale.ones_like()?, &scale)?;
        let unit = wide.broadcast_div(&safe)?;
        let factor = if p.is_infinite() {
            scale.ones_like()?
        } else {
            let mass = unit.abs()?.powf(p)?.sum_keepdim(dim)?;
            let trivial = zero.logical_or(&scale.is_inf()?)?;
            trivial
                .where_cond(&mass.ones_like()?, &mass)?
                .powf(1. / p)?
        };
        Ok((scale, unit, factor))
    }

    /// Lp norm along one axis. p=0 counts nonzero entries and +inf uses
    /// the largest absolute value. Empty lanes reduce to zero.
    pub fn vector_norm(&self, dim: usize, p: f64, keepdim: bool) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if precision::promote(self) {
            return precision::full(self)?.vector_norm(dim, p, keepdim);
        }
        let width = self.dim(dim)?;
        float_input(self, "vector_norm")?;
        if p.is_nan() || p < 0. {
            return Err(invalid("vector_norm", "p must be nonnegative"));
        }
        let shape = reduced_shape(self, dim, keepdim);
        if self.elem_count() == 0 {
            let output = Self::zeros(shape, self.dtype(), self.device())?;
            #[cfg(feature = "autograd")]
            let output = output.record_vector_norm(self, Some(dim), p, "vector_norm")?;
            return Ok(output);
        }
        if self.rank() == 1 && self.stride()[0] != 0 {
            if p == 2. {
                return self.norm()?.view(shape);
            }
            if p == 1. && matches!(self.dtype(), DType::F32 | DType::F64) {
                return self.norm_l1()?.view(shape);
            }
        }
        if self.device().is_cuda() {
            let value = if p == 0. {
                self.to_dtype(DType::F64)?
                    .ne_scalar(0f64)?
                    .to_dtype(DType::F64)?
                    .sum_keepdim(dim)?
            } else {
                let (scale, _, factor) = self.scaled_cuda_vector(dim, p)?;
                scale.mul(&factor)?
            };
            return value.to_dtype(self.dtype())?.reshape(shape);
        }
        let layout = lanes(self, dim)?;
        let step = self.stride()[dim];
        let output = self.with_cpu_storage_inner(|storage, _| {
            numeric_type!(self.dtype(), |T| {
                let data = T::cpu_storage_ref_as_slice(storage)?;
                Self::from_exact_iter(
                    layout.block_offsets(self.rank() - 1).map(|base| {
                        let n = ScaledNorm::compute(data, base, width, step, p);
                        <T as ReduceElement>::from_f64(n.scale * n.factor)
                    }),
                    shape,
                    self.device(),
                )
            })
        })?;
        #[cfg(feature = "autograd")]
        let output = output.record_vector_norm(self, Some(dim), p, "vector_norm")?;
        Ok(output)
    }

    /// Divide each vector by max(norm, eps). A zero vector remains zero,
    /// including when eps is zero.
    pub fn normalize(&self, dim: usize, p: f64, eps: f64) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if precision::promote(self) {
            return precision::full(self)?.normalize(dim, p, eps);
        }
        let width = self.dim(dim)?;
        float_input(self, "normalize")?;
        if p.is_nan() || p <= 0. {
            return Err(invalid("normalize", "p must be positive"));
        }
        if eps < 0. || !eps.is_finite() {
            return Err(invalid("normalize", "eps must be finite and nonnegative"));
        }
        if self.elem_count() == 0 {
            return self.force_contiguous();
        }
        if self.device().is_cuda() {
            let (scale, unit, factor) = self.scaled_cuda_vector(dim, p)?;
            let normalized = unit.broadcast_div(&factor)?;
            let result = if eps > 0. {
                let small = scale.mul(&factor)?.lt_scalar(eps)?;
                small.where_cond(&self.to_dtype(DType::F64)?.div_scalar(eps)?, &normalized)?
            } else {
                scale
                    .eq_scalar(0f64)?
                    .where_cond(&normalized.zeros_like()?, &normalized)?
            };
            return result.to_dtype(self.dtype());
        }
        let layout = lanes(self, dim)?;
        let step = self.stride()[dim];
        let inner = self.dims()[dim + 1..].iter().product::<usize>();
        let output = self.with_cpu_storage_inner(|storage, _| {
            numeric_type!(self.dtype(), |T| {
                let data = T::cpu_storage_ref_as_slice(storage)?;
                let count = self.elem_count();
                let mut output = T::into_cpu_storage_writer(count, |out| {
                    out.extend_repeated(T::default(), count)
                })?;
                let values = T::cpu_storage_as_mut_slice(&mut output)?;
                for (lane, base) in layout.block_offsets(self.rank() - 1).enumerate() {
                    let n = ScaledNorm::compute(data, base, width, step, p);
                    let dst = (lane / inner) * width * inner + lane % inner;
                    for i in 0..width {
                        let x = ReduceElement::to_f64(data[base + i * step]);
                        values[dst + i * inner] = <T as ReduceElement>::from_f64(n.divide(x, eps));
                    }
                }
                Self::from_exact_owned_storage(crate::Storage::Cpu(output), self.shape().clone())
            })
        })?;
        #[cfg(feature = "autograd")]
        let output = output.record_normalize(self, dim, p, eps)?;
        Ok(output)
    }

    /// Broadcast inputs, normalize each L2 norm separately with eps, and
    /// compute their dot product in F64. The vector axis is removed.
    pub fn cosine_similarity(&self, rhs: &Self, dim: usize, eps: f64) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if precision::promote_pair(self, rhs) {
            return precision::full(self)?.cosine_similarity(&precision::full(rhs)?, dim, eps);
        }
        float_input(self, "cosine_similarity")?;
        if eps < 0. || !eps.is_finite() {
            return Err(invalid(
                "cosine_similarity",
                "eps must be finite and nonnegative",
            ));
        }
        let (a, b) = broadcast_pair(self, rhs)?;
        let width = a.dim(dim)?;
        let shape = reduced_shape(&a, dim, false);
        if a.elem_count() == 0 {
            let output = Self::zeros(shape, a.dtype(), a.device())?;
            #[cfg(feature = "autograd")]
            let output = output.record_cosine(&a, &b, dim, eps)?;
            return Ok(output);
        }
        if a.device().is_cuda() {
            let x = a.to_dtype(DType::F64)?.normalize(dim, 2., eps)?;
            let y = b.to_dtype(DType::F64)?.normalize(dim, 2., eps)?;
            return x.mul(&y)?.sum(dim)?.to_dtype(a.dtype());
        }
        let (la, lb) = (lanes(&a, dim)?, lanes(&b, dim)?);
        let (sa, sb) = (a.stride()[dim], b.stride()[dim]);
        let starts = la
            .block_offsets(a.rank() - 1)
            .zip(lb.block_offsets(b.rank() - 1));
        let output = a.with_cpu_storage_inner(|left, _| {
            b.with_cpu_storage_inner(|right, _| {
                numeric_type!(a.dtype(), |T| {
                    let x = T::cpu_storage_ref_as_slice(left)?;
                    let y = T::cpu_storage_ref_as_slice(right)?;
                    Self::from_exact_iter(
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
        })?;
        #[cfg(feature = "autograd")]
        let output = output.record_cosine(&a, &b, dim, eps)?;
        Ok(output)
    }

    /// Cross product of length-three vectors along the broadcast output axis.
    pub fn cross(&self, rhs: &Self, dim: usize) -> Result<Self> {
        let (a, b) = broadcast_pair(self, rhs)?;
        if a.dim(dim)? != 3 {
            return Err(invalid("cross", "the vector axis must have length three"));
        }
        if a.elem_count() == 0 {
            let empty = Self::zeros(a.shape(), a.dtype(), a.device())?;
            #[cfg(feature = "autograd")]
            let empty = empty.record_cross(&a, &b, dim)?;
            return Ok(empty);
        }
        if a.device().is_cuda() {
            let term = |i, j| a.get_on_dim(dim, i)?.mul(&b.get_on_dim(dim, j)?);
            let component = |i, j| term(i, j)?.sub(&term(j, i)?);
            return Self::stack(
                &[&component(1, 2)?, &component(2, 0)?, &component(0, 1)?],
                dim,
            );
        }
        let (sa, sb) = (a.stride()[dim], b.stride()[dim]);
        let inner = a.dims()[dim + 1..].iter().product::<usize>();
        // Each component reads the other two coordinates of the same lane.
        // Walking logical output order lets us write directly into the result.
        let starts = a.layout().strided_index().zip(b.layout().strided_index());
        let result = a.with_cpu_storage_inner(|left, _| {
            b.with_cpu_storage_inner(|right, _| {
                numeric_type!(a.dtype(), |T| {
                    let x = T::cpu_storage_ref_as_slice(left)?;
                    let y = T::cpu_storage_ref_as_slice(right)?;
                    Self::from_exact_writer(a.shape(), a.device(), |out| {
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
        })?;
        #[cfg(feature = "autograd")]
        let result = result.record_cross(&a, &b, dim)?;
        Ok(result)
    }

    /// Covariance over the observation axis. The final remaining axis
    /// identifies variables and earlier axes identify independent batches.
    /// A rank-one input yields its scalar variance.
    pub fn cov(&self, dim: usize, correction: usize) -> Result<Self> {
        let n = self.dim(dim)?;
        float_input(self, "cov")?;
        if n <= correction {
            return Err(Error::InvalidReduction {
                op: "cov",
                dim,
                minimum: correction.saturating_add(1),
                actual: n,
            });
        }
        if self.rank() == 1 {
            return self.var_with_correction(dim, correction);
        }
        let cast = |value: Self, dtype| {
            #[cfg(feature = "autograd")]
            if value.requires_grad() && crate::autograd::is_grad_enabled() {
                return value.covariance_cast(dtype);
            }
            value.to_dtype(dtype)
        };
        let x = cast(self.movedim(dim as isize, -2)?, crate::DType::F64)?;
        let axis = x.rank() - 2;
        // Shift before averaging to retain small variations on a large offset.
        let shifted = x.broadcast_sub(&x.narrow(axis, 0, 1)?)?;
        let centered = shifted.broadcast_sub(&shifted.mean_keepdim(axis)?)?;
        let gram = if centered.rank() == 2 {
            centered.gram(true)?
        } else {
            centered.t()?.broadcast_matmul(&centered)?
        };
        cast(gram.div_scalar((n - correction) as f64)?, self.dtype())
    }
}
