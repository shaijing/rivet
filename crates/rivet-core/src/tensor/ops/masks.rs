use crate::tensor::Tensor;
use crate::tensor::storage::masks;
use crate::{DType, Error, Layout, Result, Shape, Storage, TensorElement};

crate::tensor::ops::define_ops! { Masks;
    LogicalNot => Tensor::logical_not, Kernel, Fixed(1) -> Tensor [] => predicate, unary;
    LogicalAnd => Tensor::logical_and, Kernel, Fixed(2) -> Tensor [] => predicate, binary;
    LogicalOr => Tensor::logical_or, Kernel, Fixed(2) -> Tensor [] => predicate, binary;
    LogicalXor => Tensor::logical_xor, Kernel, Fixed(2) -> Tensor [] => predicate, binary;
    Any => Tensor::any, Kernel, Fixed(1) -> Tensor [] => reduce, unary;
    All => Tensor::all, Kernel, Fixed(1) -> Tensor [] => reduce, unary;
    OneHot => Tensor::one_hot, Kernel, Fixed(1) -> Tensor [num_classes] => special;
    OneHotFill => Tensor::one_hot_fill, Kernel, Fixed(1) -> Tensor [num_classes, dim, on_value, off_value, ignore_index] => special;
    IsNan => Tensor::is_nan, Kernel, Fixed(1) -> Tensor [] => predicate, unary;
    IsInf => Tensor::is_inf, Kernel, Fixed(1) -> Tensor [] => predicate, unary;
    IsFinite => Tensor::is_finite, Kernel, Fixed(1) -> Tensor [] => predicate, unary;
    ContainsNan => Tensor::contains_nan, Kernel, Fixed(1) -> Bool [] => no_tensor, unary;
    MaskSelect => Tensor::mask_select, Kernel, Fixed(2) -> Tensor [] => special, binary;
    Argwhere => Tensor::argwhere, Kernel, Fixed(1) -> Tensor [] => special, unary;
    Nonzero => Tensor::nonzero, Composite, Fixed(1) -> List [] => special, unary;
    NanToNum => Tensor::nan_to_num, Kernel, Fixed(1) -> Tensor [nan, posinf, neginf] => preserve;
    IsClose => Tensor::is_close, Kernel, Fixed(2) -> Tensor [rtol, atol, equal_nan] => predicate;
    AllClose => Tensor::all_close, Kernel, Fixed(2) -> Bool [rtol, atol, equal_nan] => predicate;
    OneHotAs => Tensor::one_hot_as, Kernel, Fixed(1) -> Tensor [num_classes, dim, dtype, ignore_index] => special;
    AnyDim => Tensor::any_dim, Kernel, Fixed(1) -> Tensor [dim, keepdim] => reduce, axis_keep;
    AllDim => Tensor::all_dim, Kernel, Fixed(1) -> Tensor [dim, keepdim] => reduce, axis_keep;
}

#[derive(Clone, Copy)]
pub(crate) struct Tolerance {
    pub rtol: f64,
    pub atol: f64,
    pub equal_nan: bool,
}

impl Tensor {
    fn mask_input(&self) -> (&Storage, &Layout) {
        (self.storage(), self.layout())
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

    fn classify(&self, predicate: impl Fn(f64) -> bool) -> Result<Self> {
        let (data, layout) = self.mask_input();
        let mask = masks::classify(data, layout, predicate)?;
        Self::from_exact_owned_storage(mask, self.shape().clone())
    }

    /// Return a uint8 mask of NaN locations, or all zeros for integer data.
    pub fn is_nan(&self) -> Result<Self> {
        self.classify(f64::is_nan)
    }
    /// Return a uint8 mask of positive and negative infinities.
    pub fn is_inf(&self) -> Result<Self> {
        self.classify(f64::is_infinite)
    }
    /// Return a uint8 mask of finite values.
    pub fn is_finite(&self) -> Result<Self> {
        self.classify(f64::is_finite)
    }
    /// Stop on the first NaN without materializing a mask.
    pub fn contains_nan(&self) -> Result<bool> {
        let (data, layout) = self.mask_input();
        Ok(masks::contains_nan(data, layout))
    }

    /// Replace nonfinite values. Missing infinity replacements default to
    /// the largest positive and negative finite values of the input dtype.
    pub fn nan_to_num(&self, nan: f64, posinf: Option<f64>, neginf: Option<f64>) -> Result<Self> {
        if self.dtype().is_int() {
            return Ok(self.clone());
        }
        let (data, layout) = self.mask_input();
        let values = masks::nan_to_num(data, layout, nan, posinf, neginf)?;
        Self::from_exact_owned_storage(values, self.shape().clone())
    }

    /// Invert a U8 mask, treating every nonzero byte as true.
    pub fn logical_not(&self) -> Result<Self> {
        if self.dtype() != DType::U8 {
            return Err(Error::UnexpectedDType {
                expected: DType::U8,
                actual: self.dtype(),
            });
        }
        self.eq_scalar(0u8)
    }

    fn logical(&self, rhs: &Self, op: impl Fn(bool, bool) -> bool) -> Result<Self> {
        let (a, b) = self.mask_pair(rhs)?;
        let output = masks::logical(a.mask_input(), b.mask_input(), op)?;
        Self::from_exact_owned_storage(output, a.shape().clone())
    }

    pub fn logical_and(&self, rhs: &Self) -> Result<Self> {
        self.logical(rhs, |x, y| x && y)
    }
    pub fn logical_or(&self, rhs: &Self) -> Result<Self> {
        self.logical(rhs, |x, y| x || y)
    }
    pub fn logical_xor(&self, rhs: &Self) -> Result<Self> {
        self.logical(rhs, |x, y| x ^ y)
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
        let (data, layout) = self.mask_input();
        let output = masks::reduce_truth(data, layout, dim, all, &shape)?;
        Self::from_exact_owned_storage(output, shape)
    }
    pub fn any(&self) -> Result<Self> {
        self.reduce_truth(None, false, false)
    }
    pub fn all(&self) -> Result<Self> {
        self.reduce_truth(None, false, true)
    }
    pub fn any_dim(&self, dim: usize, keepdim: bool) -> Result<Self> {
        self.reduce_truth(Some(dim), keepdim, false)
    }
    pub fn all_dim(&self, dim: usize, keepdim: bool) -> Result<Self> {
        self.reduce_truth(Some(dim), keepdim, true)
    }

    /// Flatten selected values in logical row-major order after broadcasting.
    pub fn mask_select(&self, mask: &Self) -> Result<Self> {
        let (x, mask) = self.mask_pair(mask)?;
        let values = masks::mask_select(x.mask_input(), mask.mask_input())?;
        let shape = Shape::from(values.len());
        Self::from_exact_owned_storage(values, shape)
    }
    /// Row-major nonzero coordinates as I64 `[hits, rank]`, including `[hits, 0]` for scalars.
    pub fn argwhere(&self) -> Result<Self> {
        let (data, layout) = self.mask_input();
        let (values, shape) = masks::argwhere(data, layout)?;
        Self::from_exact_owned_storage(values, shape)
    }

    /// One I64 index vector per axis. A scalar has no axes.
    pub fn nonzero(&self) -> Result<Vec<Self>> {
        let hits = self.argwhere()?;
        (0..self.rank())
            .map(|axis| hits.get_on_dim(1, axis))
            .collect()
    }

    /// Encode integer labels with F32 1/0 values on the last axis.
    pub fn one_hot(&self, num_classes: usize) -> Result<Self> {
        self.one_hot_fill(num_classes, -1, 1f32, 0f32, None)
    }

    /// Encode with a selected output dtype, insertion axis and optional ignored label.
    pub fn one_hot_as(
        &self,
        num_classes: usize,
        dim: isize,
        dtype: DType,
        ignore_index: Option<i64>,
    ) -> Result<Self> {
        macro_rules! encode {
            ($ty:ty) => {
                self.one_hot_fill(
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

    /// Insert a class axis. Ignored labels leave every class at the off value.
    pub fn one_hot_fill<T: TensorElement>(
        &self,
        num_classes: usize,
        dim: isize,
        on_value: T,
        off_value: T,
        ignore_index: Option<i64>,
    ) -> Result<Self> {
        if !self.dtype().is_int() {
            return Err(Error::UnsupportedDTypeForOp {
                op: "one_hot",
                dtype: self.dtype(),
            });
        }
        if num_classes == 0 {
            return Err(Error::InvalidClassCount { num_classes });
        }
        let axis = self.normalize_insert_axis(dim)?;
        let mut shape = self.dims().to_vec();
        shape.insert(axis, num_classes);
        let shape = Shape::from(shape);
        let count = shape.checked_elem_count()?;
        // Initialize the final aligned allocation once. Each label updates
        // one private slot before publishing the immutable tensor.
        let mut output = self
            .device()
            .storage_from_exact_writer::<T, _>(count, |out| {
                out.extend_repeated(off_value, count)
            })?;
        if count != 0 {
            let stride = crate::tensor::checked_element_count(&self.dims()[axis..])?;
            let outer_stride = num_classes * stride;
            let values = output.as_mut_slice::<T>()?;
            let (labels, layout) = self.mask_input();
            masks::visit_labels(labels, layout, num_classes, ignore_index, |i, label| {
                let outer = i / stride;
                let inner = i % stride;
                values[outer * outer_stride + label * stride + inner] = on_value;
            })?;
        }
        Self::from_exact_owned_storage(output, shape)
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
        let (a, b, tol) = self.close_inputs(other, rtol, atol, equal_nan)?;
        Self::from_exact_writer(a.shape().clone(), a.device(), |out| {
            masks::compare_close(a.mask_input(), b.mask_input(), tol, Some(out))?;
            Ok(())
        })
    }

    /// Stop at the first mismatch. Empty broadcasts compare equal.
    pub fn all_close(&self, other: &Self, rtol: f64, atol: f64, equal_nan: bool) -> Result<bool> {
        let (a, b, tol) = self.close_inputs(other, rtol, atol, equal_nan)?;
        masks::compare_close(a.mask_input(), b.mask_input(), tol, None)
    }
}
