use crate::backend::xla::PjrtBufferExt;
use crate::tensor::Tensor;
use crate::tensor::ops::Eager;
use crate::{DType, Result, TensorElement};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Masks;
    17: LogicalNot => Tensor::logical_not, Kernel, Fixed(1) -> Tensor [] => predicate jvp(Zero) batch(Elementwise) ir(Plain "rivet.logical_not") lowering(Decomposition, cpu_mask);
    18: LogicalAnd => Tensor::logical_and, Kernel, Fixed(2) -> Tensor [] => predicate jvp(Zero) batch(Broadcasting) ir(Plain "rivet.logical_and") lowering(Decomposition, cpu_mask shared(mask));
    19: LogicalOr => Tensor::logical_or, Kernel, Fixed(2) -> Tensor [] => predicate jvp(Zero) batch(Broadcasting) ir(Plain "rivet.logical_or") lowering(Decomposition, cpu_mask);
    20: LogicalXor => Tensor::logical_xor, Kernel, Fixed(2) -> Tensor [] => predicate jvp(Zero) batch(Broadcasting) ir(Plain "rivet.logical_xor") lowering(Decomposition, cpu_mask);
    21: Any => Tensor::any, Kernel, Fixed(1) -> Tensor [] => reduce jvp(Zero) batch(Reduction) ir(Plain "rivet.any") lowering(Decomposition, cpu_mask);
    22: All => Tensor::all, Kernel, Fixed(1) -> Tensor [] => reduce jvp(Zero) batch(Reduction) ir(Plain "rivet.all") lowering(Decomposition, cpu_mask);
    23: OneHot => Tensor::one_hot, Kernel, Fixed(1) -> Tensor [num_classes] => special jvp(Zero) ir(Count "rivet.one_hot") lowering(Decomposition shared(integer) => mask_counts);
    24: OneHotFill => Tensor::one_hot_fill, Kernel, Fixed(1) -> Tensor [num_classes, dim, on_value, off_value, dtype, ignore_index] => special jvp(Zero) param(Mixed) ir(OneHotFill "rivet.one_hot_fill") lowering(Decomposition shared(integer) => mask_counts);
    52: IsNan => Tensor::is_nan, Kernel, Fixed(1) -> Tensor [] => predicate jvp(Zero) batch(Elementwise) ir(Plain "rivet.is_nan") lowering(Decomposition, cpu_all shared(all));
    53: IsInf => Tensor::is_inf, Kernel, Fixed(1) -> Tensor [] => predicate jvp(Zero) batch(Elementwise) ir(Plain "rivet.is_inf") lowering(Decomposition, cpu_all shared(all));
    54: IsFinite => Tensor::is_finite, Kernel, Fixed(1) -> Tensor [] => predicate jvp(Zero) batch(Elementwise) ir(Plain "rivet.is_finite") lowering(Decomposition, cpu_all shared(all));
    55: ContainsNan => Tensor::contains_nan, Kernel, Fixed(1) -> Bool [] => no_tensor eager(cpu all) jvp(Zero);
    56: MaskSelect => Tensor::mask_select, Kernel, Fixed(2) -> Tensor [] => special jvp(Custom) jet(Linear) ir(Plain "rivet.mask_select") lowering(Decomposition shared(all) => mask_counts);
    57: Argwhere => Tensor::argwhere, Kernel, Fixed(1) -> Tensor [] => special jvp(Zero) ir(Plain "rivet.argwhere") lowering(Decomposition shared(all) => mask_counts);
    58: Nonzero => Tensor::nonzero, Composite, Fixed(1) -> List [] => special jvp(Zero) ir(Plain "rivet.nonzero") lowering(Decomposition shared(all) => mask_counts);
    59: NanToNum => Tensor::nan_to_num, Kernel, Fixed(1) -> Tensor [nan, posinf, neginf] => preserve jvp(Custom) jet(Linear) batch(Elementwise, (f64, Option<f64>, Option<f64>)) param(Mixed) ir(NanToNum "rivet.nan_to_num") lowering(Decomposition, cpu_all);
    60: IsClose => Tensor::is_close, Kernel, Fixed(2) -> Tensor [rtol, atol, equal_nan] => predicate jvp(Zero) batch(Broadcasting, (f64, f64, bool)) param(Mixed) ir(Close "rivet.is_close") lowering(Decomposition shared(all));
    61: AllClose => Tensor::all_close, Kernel, Fixed(2) -> Bool [rtol, atol, equal_nan] => predicate eager(cpu all) jvp(Zero);
    327: OneHotAs => Tensor::one_hot_as, Kernel, Fixed(1) -> Tensor [num_classes, dim, dtype, ignore_index] => special jvp(Zero) ir(OneHotAs "rivet.one_hot_as") lowering(Decomposition shared(integer) => mask_counts);
    328: AnyDim => Tensor::any_dim, Kernel, Fixed(1) -> Tensor [dim, keepdim] => reduce jvp(Zero) batch(Reduction) ir(DimKeep "rivet.any_dim") lowering(Decomposition, cpu_mask);
    329: AllDim => Tensor::all_dim, Kernel, Fixed(1) -> Tensor [dim, keepdim] => reduce jvp(Zero) batch(Reduction) ir(DimKeep "rivet.all_dim") lowering(Decomposition, cpu_mask);
}

impl Tensor {
    pub(crate) fn nonzero_len(&self) -> Result<usize> {
        self.with_storage(|storage, layout| {
            numeric_type!(self.dtype(), |T| Ok(rivet_kernels::mask::count_hits(
                rivet_kernels::buffer::StridedBufferRef::new(storage.as_slice::<T>()?, layout)?
            )))
        })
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

    /// Compare with a relative tolerance scaled by the right-hand magnitude.
    pub fn is_close(&self, other: &Self, rtol: f64, atol: f64, equal_nan: bool) -> Result<Self> {
        bind(primitives::IsClose, [self, other], (rtol, atol, equal_nan))
    }

    /// Reduce the elementwise comparison over all axes. Empty broadcasts compare equal.
    pub fn all_close(&self, other: &Self, rtol: f64, atol: f64, equal_nan: bool) -> Result<bool> {
        bind(primitives::AllClose, [self, other], (rtol, atol, equal_nan))
    }
}

impl Eager<[&Tensor; 1], ()> for primitives::IsNan {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], ()> for primitives::IsInf {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], ()> for primitives::IsFinite {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], ()> for primitives::ContainsNan {
    type Output = bool;

    fn eager(self, [this]: [&Tensor; 1], (): ()) -> Result<Self::Output> {
        Ok(this.is_nan()?.any()?.to_scalar::<u8>()? != 0)
    }
}

impl Eager<[&Tensor; 1], (f64, Option<f64>, Option<f64>)> for primitives::NanToNum {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], ()> for primitives::LogicalNot {
    type Output = Tensor;
}

impl Eager<[&Tensor; 2], ()> for primitives::LogicalAnd {
    type Output = Tensor;
}

impl Eager<[&Tensor; 2], ()> for primitives::LogicalOr {
    type Output = Tensor;
}

impl Eager<[&Tensor; 2], ()> for primitives::LogicalXor {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], ()> for primitives::Any {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], ()> for primitives::All {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::AnyDim {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], (usize, bool)> for primitives::AllDim {
    type Output = Tensor;
}

impl Eager<[&Tensor; 2], ()> for primitives::MaskSelect {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], ()> for primitives::Argwhere {
    type Output = Tensor;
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
}

impl Eager<[&Tensor; 1], (usize, isize, DType, Option<i64>)> for primitives::OneHotAs {
    type Output = Tensor;
}

impl<T: TensorElement> Eager<[&Tensor; 1], (usize, isize, T, T, Option<i64>)>
    for primitives::OneHotFill
{
    type Output = Tensor;
}

impl Eager<[&Tensor; 2], (f64, f64, bool)> for primitives::IsClose {
    type Output = Tensor;
}

impl Eager<[&Tensor; 2], (f64, f64, bool)> for primitives::AllClose {
    type Output = bool;

    fn eager(
        self,
        [this, other]: [&Tensor; 2],
        (rtol, atol, equal_nan): (f64, f64, bool),
    ) -> Result<Self::Output> {
        Ok(this
            .is_close(other, rtol, atol, equal_nan)?
            .all()?
            .to_scalar::<u8>()?
            != 0)
    }
}
