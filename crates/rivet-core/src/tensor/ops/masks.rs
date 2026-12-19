use super::internal_kernel::{self, Classification, Logic};
use crate::tensor::Tensor;
use crate::tensor::ops::Eager;
use crate::{DType, Error, Result, Shape, TensorElement};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Masks;
    17: LogicalNot => Tensor::logical_not, Kernel, Fixed(1) -> Tensor [] => predicate, Structured jvp(Zero) ir(Plain "rivet.logical_not") lowering(Decomposition, cpu);
    18: LogicalAnd => Tensor::logical_and, Kernel, Fixed(2) -> Tensor [] => predicate, Structured jvp(Zero) ir(Plain "rivet.logical_and") lowering(Decomposition, cpu shared(mask));
    19: LogicalOr => Tensor::logical_or, Kernel, Fixed(2) -> Tensor [] => predicate, Structured jvp(Zero) ir(Plain "rivet.logical_or") lowering(Decomposition, cpu);
    20: LogicalXor => Tensor::logical_xor, Kernel, Fixed(2) -> Tensor [] => predicate, Structured jvp(Zero) ir(Plain "rivet.logical_xor") lowering(Decomposition, cpu);
    21: Any => Tensor::any, Kernel, Fixed(1) -> Tensor [] => reduce, Structured jvp(Zero) ir(Plain "rivet.any") lowering(Decomposition, cpu);
    22: All => Tensor::all, Kernel, Fixed(1) -> Tensor [] => reduce, Structured jvp(Zero) ir(Plain "rivet.all") lowering(Decomposition, cpu);
    23: OneHot => Tensor::one_hot, Kernel, Fixed(1) -> Tensor [num_classes] => special, Structured jvp(Zero) ir(Count "rivet.one_hot") lowering(Decomposition shared(integer) => mask_counts);
    24: OneHotFill => Tensor::one_hot_fill, Kernel, Fixed(1) -> Tensor [num_classes, dim, on_value, off_value, dtype, ignore_index] => special, Structured jvp(Zero) ir(OneHotFill "rivet.one_hot_fill") lowering(Decomposition shared(integer) => mask_counts);
    52: IsNan => Tensor::is_nan, Kernel, Fixed(1) -> Tensor [] => predicate, Structured jvp(Zero) ir(Plain "rivet.is_nan") lowering(Decomposition, cpu shared(all));
    53: IsInf => Tensor::is_inf, Kernel, Fixed(1) -> Tensor [] => predicate, Structured jvp(Zero) ir(Plain "rivet.is_inf") lowering(Decomposition, cpu shared(all));
    54: IsFinite => Tensor::is_finite, Kernel, Fixed(1) -> Tensor [] => predicate, Structured jvp(Zero) ir(Plain "rivet.is_finite") lowering(Decomposition, cpu shared(all));
    55: ContainsNan => Tensor::contains_nan, Kernel, Fixed(1) -> Bool [] => no_tensor, Structured jvp(Zero);
    56: MaskSelect => Tensor::mask_select, Kernel, Fixed(2) -> Tensor [] => special, Structured jvp(Custom) jet(Linear) ir(Plain "rivet.mask_select") lowering(Decomposition shared(all) => mask_counts);
    57: Argwhere => Tensor::argwhere, Kernel, Fixed(1) -> Tensor [] => special, Structured jvp(Zero) ir(Plain "rivet.argwhere") lowering(Decomposition shared(all) => mask_counts);
    58: Nonzero => Tensor::nonzero, Composite, Fixed(1) -> List [] => special, NoKernel jvp(Zero) ir(Plain "rivet.nonzero") lowering(Decomposition shared(all) => mask_counts);
    59: NanToNum => Tensor::nan_to_num, Kernel, Fixed(1) -> Tensor [nan, posinf, neginf] => preserve, Structured jvp(Custom) jet(Linear) ir(NanToNum "rivet.nan_to_num") lowering(Decomposition, cpu);
    60: IsClose => Tensor::is_close, Kernel, Fixed(2) -> Tensor [rtol, atol, equal_nan] => predicate, Structured jvp(Zero) ir(Close "rivet.is_close") lowering(Decomposition shared(all));
    61: AllClose => Tensor::all_close, Kernel, Fixed(2) -> Bool [rtol, atol, equal_nan] => predicate, Structured jvp(Zero);
    327: OneHotAs => Tensor::one_hot_as, Kernel, Fixed(1) -> Tensor [num_classes, dim, dtype, ignore_index] => special, Structured jvp(Zero) ir(OneHotAs "rivet.one_hot_as") lowering(Decomposition shared(integer) => mask_counts);
    328: AnyDim => Tensor::any_dim, Kernel, Fixed(1) -> Tensor [dim, keepdim] => reduce, Structured jvp(Zero) ir(DimKeep "rivet.any_dim") lowering(Decomposition, cpu);
    329: AllDim => Tensor::all_dim, Kernel, Fixed(1) -> Tensor [dim, keepdim] => reduce, Structured jvp(Zero) ir(DimKeep "rivet.all_dim") lowering(Decomposition, cpu);
}

pub(crate) use rivet_kernels::mask::Tolerance;
impl Tensor {
    pub(crate) fn nonzero_len(&self) -> Result<usize> {
        self.with_storage(|storage, layout| {
            numeric_type!(self.dtype(), |T| Ok(
                crate::host_kernels::kernels::count_hits(storage.as_slice::<T>()?, layout)
            ))
        })
    }

    fn mask_pair(&self, other: &Self) -> Result<(Self, Self)> {
        if !self.device().same_device(other.device()) {
            return Err(Error::DeviceMismatch);
        }
        if self.shape() == other.shape() {
            return Ok((self.clone(), other.clone()));
        }
        let shape = self.shape().broadcast_shape_binary_op(other.shape())?;
        Ok((
            self.broadcast_as(shape.clone())?,
            other.broadcast_as(shape)?,
        ))
    }

    /// Return a uint8 mask of NaN locations, or all zeros for integer data.
    pub fn is_nan(&self) -> Result<Self> {
        bind(primitives::IsNan, [self], ())
    }
    /// Return a uint8 mask of positive and negative infinities.
    pub fn is_inf(&self) -> Result<Self> {
        bind(primitives::IsInf, [self], ())
    }
    /// Return a uint8 mask of finite values.
    pub fn is_finite(&self) -> Result<Self> {
        bind(primitives::IsFinite, [self], ())
    }
    /// Return whether any element is NaN.
    pub fn contains_nan(&self) -> Result<bool> {
        bind(primitives::ContainsNan, [self], ())
    }

    /// Replace nonfinite values. Missing infinity replacements default to
    /// the largest positive and negative finite values of the input dtype.
    pub fn nan_to_num(&self, nan: f64, posinf: Option<f64>, neginf: Option<f64>) -> Result<Self> {
        bind(primitives::NanToNum, [self], (nan, posinf, neginf))
    }

    /// Invert a U8 mask, treating every nonzero byte as true.
    pub fn logical_not(&self) -> Result<Self> {
        bind(primitives::LogicalNot, [self], ())
    }

    fn logical(&self, rhs: &Self, op: Logic) -> Result<Self> {
        let (a, b) = self.mask_pair(rhs)?;
        internal_kernel::logical(&a, &b, op)
    }

    pub fn logical_and(&self, rhs: &Self) -> Result<Self> {
        bind(primitives::LogicalAnd, [self, rhs], ())
    }
    pub fn logical_or(&self, rhs: &Self) -> Result<Self> {
        bind(primitives::LogicalOr, [self, rhs], ())
    }
    pub fn logical_xor(&self, rhs: &Self) -> Result<Self> {
        bind(primitives::LogicalXor, [self, rhs], ())
    }

    /// Reduce one axis or the entire mask. Empty OR is false, empty AND is true.
    fn reduce_truth(&self, dim: Option<usize>, keepdim: bool, all: bool) -> Result<Self> {
        let shape = if let Some(axis) = dim {
            self.dim(axis)?;
            let mut dims = self.dims().to_vec();
            if keepdim {
                dims[axis] = 1;
            } else {
                dims.remove(axis);
            }
            Shape::from(dims)
        } else {
            Shape::from(())
        };
        internal_kernel::reduce_truth(self, dim, all, shape)
    }
    pub fn any(&self) -> Result<Self> {
        bind(primitives::Any, [self], ())
    }
    pub fn all(&self) -> Result<Self> {
        bind(primitives::All, [self], ())
    }
    pub fn any_dim(&self, dim: usize, keepdim: bool) -> Result<Self> {
        bind(primitives::AnyDim, [self], (dim, keepdim))
    }
    pub fn all_dim(&self, dim: usize, keepdim: bool) -> Result<Self> {
        bind(primitives::AllDim, [self], (dim, keepdim))
    }

    /// Flatten selected values in logical row-major order after broadcasting.
    pub fn mask_select(&self, mask: &Self) -> Result<Self> {
        bind(primitives::MaskSelect, [self, mask], ())
    }
    /// Row-major nonzero coordinates as I64 `[hits, rank]`, including `[hits, 0]` for scalars.
    pub fn argwhere(&self) -> Result<Self> {
        bind(primitives::Argwhere, [self], ())
    }

    /// One I64 index vector per axis. A scalar has no axes.
    pub fn nonzero(&self) -> Result<Vec<Self>> {
        bind(primitives::Nonzero, [self], ())
    }

    /// Encode integer labels with F32 1/0 values on the last axis.
    pub fn one_hot(&self, num_classes: usize) -> Result<Self> {
        bind(primitives::OneHot, [self], num_classes)
    }

    /// Encode with a selected output dtype, insertion axis and optional ignored label.
    pub fn one_hot_as(
        &self,
        num_classes: usize,
        dim: isize,
        dtype: DType,
        ignore_index: Option<i64>,
    ) -> Result<Self> {
        bind(
            primitives::OneHotAs,
            [self],
            (num_classes, dim, dtype, ignore_index),
        )
    }

    /// Insert a class axis. Ignored labels leave every class at the off value.
    pub fn one_hot_fill<T: TensorElement>(
        &self,
        num_classes: usize,
        dim: isize,
        on_value: T,
        off_value: T,
        ignore_index: Option<i64>,
    ) -> Result<Self> {
        bind(
            primitives::OneHotFill,
            [self],
            (num_classes, dim, on_value, off_value, ignore_index),
        )
    }

    fn close_inputs(
        &self,
        other: &Self,
        rtol: f64,
        atol: f64,
        equal_nan: bool,
    ) -> Result<(Self, Self, Tolerance)> {
        if !rtol.is_finite() || !atol.is_finite() || rtol < 0.0 || atol < 0.0 {
            return Err(Error::InvalidTolerance);
        }
        if self.dtype() != other.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: other.dtype(),
            });
        }
        let (a, b) = self.mask_pair(other)?;
        Ok((
            a,
            b,
            Tolerance {
                rtol,
                atol,
                equal_nan,
            },
        ))
    }

    /// Compare with a relative tolerance scaled by the right-hand magnitude.
    pub fn is_close(&self, other: &Self, rtol: f64, atol: f64, equal_nan: bool) -> Result<Self> {
        bind(primitives::IsClose, [self, other], (rtol, atol, equal_nan))
    }

    /// Stop at the first mismatch. Empty broadcasts compare equal.
    pub fn all_close(&self, other: &Self, rtol: f64, atol: f64, equal_nan: bool) -> Result<bool> {
        bind(primitives::AllClose, [self, other], (rtol, atol, equal_nan))
    }
}

impl Eager<[&Tensor; 1], ()> for primitives::IsNan {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (): ()) -> Result<Self::Output> {
        internal_kernel::classify(this, Classification::Nan)
    }
}

impl Eager<[&Tensor; 1], ()> for primitives::IsInf {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (): ()) -> Result<Self::Output> {
        internal_kernel::classify(this, Classification::Infinite)
    }
}

impl Eager<[&Tensor; 1], ()> for primitives::IsFinite {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (): ()) -> Result<Self::Output> {
        internal_kernel::classify(this, Classification::Finite)
    }
}

impl Eager<[&Tensor; 1], ()> for primitives::ContainsNan {
    type Output = bool;

    fn eager(self, [this]: [&Tensor; 1], (): ()) -> Result<Self::Output> {
        internal_kernel::contains_nan(this)
    }
}

impl Eager<[&Tensor; 1], (f64, Option<f64>, Option<f64>)> for primitives::NanToNum {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (nan, posinf, neginf): (f64, Option<f64>, Option<f64>),
    ) -> Result<Self::Output> {
        if this.dtype().is_int() {
            return Ok(this.clone());
        }
        internal_kernel::nan_to_num(this, nan, posinf, neginf)
    }
}

impl Eager<[&Tensor; 1], ()> for primitives::LogicalNot {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (): ()) -> Result<Self::Output> {
        if this.dtype() != DType::U8 {
            return Err(Error::UnexpectedDType {
                expected: DType::U8,
                actual: this.dtype(),
            });
        }
        this.eq_scalar(0u8)
    }
}

impl Eager<[&Tensor; 2], ()> for primitives::LogicalAnd {
    type Output = Tensor;

    fn eager(self, [this, rhs]: [&Tensor; 2], (): ()) -> Result<Self::Output> {
        this.logical(rhs, Logic::And)
    }
}

impl Eager<[&Tensor; 2], ()> for primitives::LogicalOr {
    type Output = Tensor;

    fn eager(self, [this, rhs]: [&Tensor; 2], (): ()) -> Result<Self::Output> {
        this.logical(rhs, Logic::Or)
    }
}

impl Eager<[&Tensor; 2], ()> for primitives::LogicalXor {
    type Output = Tensor;

    fn eager(self, [this, rhs]: [&Tensor; 2], (): ()) -> Result<Self::Output> {
        this.logical(rhs, Logic::Xor)
    }
}

impl Eager<[&Tensor; 1], ()> for primitives::Any {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (): ()) -> Result<Self::Output> {
        this.reduce_truth(None, false, false)
    }
}

impl Eager<[&Tensor; 1], ()> for primitives::All {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (): ()) -> Result<Self::Output> {
        this.reduce_truth(None, false, true)
    }
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::AnyDim {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (dim, keepdim): (usize, bool)) -> Result<Self::Output> {
        this.reduce_truth(Some(dim), keepdim, false)
    }
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::AllDim {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (dim, keepdim): (usize, bool)) -> Result<Self::Output> {
        this.reduce_truth(Some(dim), keepdim, true)
    }
}

impl Eager<[&Tensor; 2], ()> for primitives::MaskSelect {
    type Output = Tensor;

    fn eager(self, [this, mask]: [&Tensor; 2], (): ()) -> Result<Self::Output> {
        let (x, mask) = this.mask_pair(mask)?;
        internal_kernel::mask_select(&x, &mask)
    }
}

impl Eager<[&Tensor; 1], ()> for primitives::Argwhere {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (): ()) -> Result<Self::Output> {
        internal_kernel::argwhere(this)
    }
}

impl Eager<[&Tensor; 1], ()> for primitives::Nonzero {
    type Output = Vec<Tensor>;

    fn eager(self, [this]: [&Tensor; 1], (): ()) -> Result<Self::Output> {
        let hits = this.argwhere()?;
        (0..this.rank())
            .map(|axis| hits.get_on_dim(1, axis))
            .collect()
    }
}

impl Eager<[&Tensor; 1], usize> for primitives::OneHot {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], num_classes: usize) -> Result<Self::Output> {
        this.one_hot_fill(num_classes, -1, 1f32, 0f32, None)
    }
}

impl Eager<[&Tensor; 1], (usize, isize, DType, Option<i64>)> for primitives::OneHotAs {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (num_classes, dim, dtype, ignore_index): (usize, isize, DType, Option<i64>),
    ) -> Result<Self::Output> {
        macro_rules! encode {
            ($ty:ty) => {
                this.one_hot_fill(
                    num_classes,
                    dim,
                    <$ty as crate::tensor::RangeElement>::one(),
                    <$ty as crate::tensor::RangeElement>::zero(),
                    ignore_index,
                )
            };
        }
        match dtype {
            DType::U8 => encode!(u8),
            DType::U32 => encode!(u32),
            DType::I16 => encode!(i16),
            DType::I32 => encode!(i32),
            DType::I64 => encode!(i64),
            DType::F16 => encode!(half::f16),
            DType::BF16 => encode!(half::bf16),
            DType::F32 => encode!(f32),
            DType::F64 => encode!(f64),
        }
    }
}

impl<T: TensorElement> Eager<[&Tensor; 1], (usize, isize, T, T, Option<i64>)>
    for primitives::OneHotFill
{
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (num_classes, dim, on_value, off_value, ignore_index): (usize, isize, T, T, Option<i64>),
    ) -> Result<Self::Output> {
        if !this.dtype().is_int() {
            return Err(Error::UnsupportedDTypeForOp {
                op: "one_hot",
                dtype: this.dtype(),
            });
        }
        if num_classes == 0 {
            return Err(Error::InvalidClassCount { num_classes });
        }
        let axis = this.normalize_insert_axis(dim)?;
        let mut shape = this.dims().to_vec();
        shape.insert(axis, num_classes);
        let shape = Shape::from(shape);
        let count = shape.checked_elem_count()?;
        // Initialize the final aligned allocation once. Each label updates
        // one private slot before publishing the immutable tensor.
        let mut output = this
            .device()
            .storage_from_exact_writer::<T, _>(count, |out| {
                out.extend_repeated(off_value, count)
            })?;
        if count != 0 {
            let stride = crate::tensor::checked_element_count(&this.dims()[axis..])?;
            let outer_stride = num_classes * stride;
            let values = output.as_mut_slice::<T>()?;
            internal_kernel::visit_labels(this, num_classes, ignore_index, |i, label| {
                let outer = i / stride;
                let inner = i % stride;
                values[outer * outer_stride + label * stride + inner] = on_value;
            })?;
        }
        Tensor::from_exact_owned_storage(output, shape)
    }
}

impl Eager<[&Tensor; 2], (f64, f64, bool)> for primitives::IsClose {
    type Output = Tensor;

    fn eager(
        self,
        [this, other]: [&Tensor; 2],
        (rtol, atol, equal_nan): (f64, f64, bool),
    ) -> Result<Self::Output> {
        let (a, b, tol) = this.close_inputs(other, rtol, atol, equal_nan)?;
        Tensor::from_exact_writer(a.shape().clone(), a.device(), |out| {
            internal_kernel::compare_close(&a, &b, tol, Some(out))?;
            Ok(())
        })
    }
}

impl Eager<[&Tensor; 2], (f64, f64, bool)> for primitives::AllClose {
    type Output = bool;

    fn eager(
        self,
        [this, other]: [&Tensor; 2],
        (rtol, atol, equal_nan): (f64, f64, bool),
    ) -> Result<Self::Output> {
        let (a, b, tol) = this.close_inputs(other, rtol, atol, equal_nan)?;
        internal_kernel::compare_close(&a, &b, tol, None)
    }
}
