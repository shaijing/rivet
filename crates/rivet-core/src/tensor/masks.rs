use super::Tensor;
use crate::cpu_backend::masks::{self, Tolerance};
use crate::{CpuStorage, DType, Error, Layout, Result, Shape, Storage, WithDType};

impl Tensor {
    fn mask_input(&self) -> Result<(&CpuStorage, &Layout)> {
        Ok((self.storage().cpu()?, self.layout()))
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
            self.broadcast_for_discrete(shape.clone())?,
            other.broadcast_for_discrete(shape)?,
        ))
    }

    pub(super) fn classify(&self, predicate: impl Fn(f64) -> bool) -> Result<Self> {
        let (data, layout) = self.mask_input()?;
        let mask = masks::classify(data, layout, predicate)?;
        Self::from_exact_owned_storage(Storage::Cpu(mask), self.shape().clone())
    }

    /// Return a uint8 mask of NaN locations, or all zeros for integer data.
    pub fn is_nan(&self) -> Result<Self> {
        if self.device().is_cuda() {
            #[cfg(feature = "autograd")]
            let input = self.detach();
            #[cfg(not(feature = "autograd"))]
            let input = self;
            let x = input.to_dtype(DType::F64)?;
            return x.ne(&x);
        }
        self.classify(f64::is_nan)
    }
    /// Return a uint8 mask of positive and negative infinities.
    pub fn is_inf(&self) -> Result<Self> {
        if self.device().is_cuda() {
            #[cfg(feature = "autograd")]
            let input = self.detach();
            #[cfg(not(feature = "autograd"))]
            let input = self;
            let x = input.to_dtype(DType::F64)?;
            return x.abs()?.eq_scalar(f64::INFINITY);
        }
        self.classify(f64::is_infinite)
    }
    /// Return a uint8 mask of finite values.
    pub fn is_finite(&self) -> Result<Self> {
        if self.device().is_cuda() {
            #[cfg(feature = "autograd")]
            let input = self.detach();
            #[cfg(not(feature = "autograd"))]
            let input = self;
            let x = input.to_dtype(DType::F64)?;
            return x.abs()?.lt_scalar(f64::INFINITY);
        }
        self.classify(f64::is_finite)
    }
    /// Stop on the first NaN without materializing a mask.
    pub fn contains_nan(&self) -> Result<bool> {
        if self.device().is_cuda() {
            return self.is_nan()?.any()?.cpu()?.to_bool();
        }
        let (data, layout) = self.mask_input()?;
        Ok(masks::contains_nan(data, layout))
    }

    /// Replace nonfinite values. Missing infinity replacements default to
    /// the largest positive and negative finite values of the input dtype.
    /// Only finite inputs pass directions and cotangents through unchanged.
    pub fn nan_to_num(&self, nan: f64, posinf: Option<f64>, neginf: Option<f64>) -> Result<Self> {
        if self.dtype().is_int() {
            return Ok(self.clone());
        }
        if self.device().is_cuda() {
            let max = match self.dtype() {
                DType::F16 => half::f16::MAX.to_f64(),
                DType::BF16 => half::bf16::MAX.to_f64(),
                DType::F32 => f64::from(f32::MAX),
                _ => f64::MAX,
            };
            let scalar = |v| Self::full(v, (), self.device())?.to_dtype(self.dtype());
            let x = self.to_dtype(DType::F64)?;
            let positive = x.eq_scalar(f64::INFINITY)?;
            let negative = x.eq_scalar(f64::NEG_INFINITY)?;
            let fixed = positive.where_cond(&scalar(posinf.unwrap_or(max))?, self)?;
            let fixed = negative.where_cond(&scalar(neginf.unwrap_or(-max))?, &fixed)?;
            return self.is_nan()?.where_cond(&scalar(nan)?, &fixed);
        }
        let (data, layout) = self.mask_input()?;
        let values = masks::nan_to_num(data, layout, nan, posinf, neginf)?;
        let output = Self::from_exact_owned_storage(Storage::Cpu(values), self.shape().clone())?;
        #[cfg(feature = "autograd")]
        let output = output.record([self], || {
            use crate::autograd::{ActivationRule, VjpRule};
            // Selection discards NaN/Inf seeds at replaced positions, unlike
            // multiplication by a zero coefficient.
            let mask = self.is_finite()?.save_value("nan_to_num")?;
            Ok(VjpRule::Activation(ActivationRule::Where(mask)))
        })?;
        Ok(output)
    }

    /// Invert a U8 mask, treating every nonzero byte as true.
    pub fn logical_not(&self) -> Result<Self> {
        if self.dtype() != DType::U8 {
            return Err(Error::UnexpectedDType {
                expected: DType::U8,
                actual: self.dtype(),
            });
        }
        if self.device().is_cuda() {
            return self.to_dtype(DType::F32)?.eq_scalar(0f32);
        }
        self.eq_scalar(0u8)
    }

    fn logical(&self, rhs: &Self, op: impl Fn(bool, bool) -> bool) -> Result<Self> {
        let (a, b) = self.mask_pair(rhs)?;
        if self.device().is_cuda() {
            for t in [&a, &b] {
                if t.dtype() != DType::U8 {
                    return Err(Error::UnexpectedDType {
                        expected: DType::U8,
                        actual: t.dtype(),
                    });
                }
            }
            let left = a.to_dtype(DType::F32)?.ne_scalar(0f32)?;
            let right = b.to_dtype(DType::F32)?.ne_scalar(0f32)?;
            let row = |flag| {
                right.where_cond(
                    &Self::full(u8::from(op(flag, true)), (), self.device())?,
                    &Self::full(u8::from(op(flag, false)), (), self.device())?,
                )
            };
            return left.where_cond(&row(true)?, &row(false)?);
        }
        let output = masks::logical(a.mask_input()?, b.mask_input()?, op)?;
        Self::from_exact_owned_storage(Storage::Cpu(output), a.shape().clone())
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
        if self.device().is_cuda() {
            if self.dtype() != DType::U8 {
                return Err(Error::UnexpectedDType {
                    expected: DType::U8,
                    actual: self.dtype(),
                });
            }
            let flags = self.to_dtype(DType::F32)?;
            let flags = if all {
                flags.eq_scalar(0f32)?
            } else {
                flags.ne_scalar(0f32)?
            };
            let flags = flags.to_dtype(DType::F32)?;
            let count = match dim {
                Some(d) => flags.sum(d)?.reshape(shape)?,
                None => flags.sum_all()?,
            };
            return if all {
                count.eq_scalar(0f32)
            } else {
                count.ne_scalar(0f32)
            };
        }
        let (data, layout) = self.mask_input()?;
        let output = masks::reduce_truth(data, layout, dim, all, &shape)?;
        Self::from_exact_owned_storage(Storage::Cpu(output), shape)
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
        check_untracked!("mask_select", mask);
        let (x, mask) = self.mask_pair(mask)?;
        if self.device().is_cuda() {
            if mask.dtype() != DType::U8 {
                return Err(Error::UnexpectedDType {
                    expected: DType::U8,
                    actual: mask.dtype(),
                });
            }
            let ids = mask.flatten_all()?.argwhere()?.flatten_all()?;
            return x.flatten_all()?.index_select(&ids, 0);
        }
        let values = masks::mask_select(x.mask_input()?, mask.mask_input()?)?;
        let shape = Shape::from(values.len());
        let output = Self::from_exact_owned_storage(Storage::Cpu(values), shape)?;
        #[cfg(feature = "autograd")]
        let output = output.record([self], || {
            Ok(crate::autograd::VjpRule::Mask(
                crate::autograd::MaskRule::Select {
                    mask: mask.save_value("mask_select")?,
                    input: self.shape().clone(),
                },
            ))
        })?;
        Ok(output)
    }
    /// Row-major nonzero coordinates as I64 `[hits, rank]`, including `[hits, 0]` for scalars.
    pub fn argwhere(&self) -> Result<Self> {
        if self.device().is_cuda() {
            #[cfg(feature = "autograd")]
            let x = self.detach();
            #[cfg(not(feature = "autograd"))]
            let x = self;
            let flags = x
                .flatten_all()?
                .to_dtype(DType::F64)?
                .ne_scalar(0f64)?
                .to_dtype(DType::F64)?;
            let n = flags.sum_all()?.cpu()?.to_scalar::<f64>()? as usize;
            if n == 0 || self.rank() == 0 {
                return Self::zeros([n, self.rank()], DType::I64, self.device());
            }
            let linear = flags.argtopk(n, 0, true, false)?.to_dtype(DType::F64)?;
            let mut coordinates = Vec::with_capacity(self.rank());
            for (&size, &stride) in self
                .dims()
                .iter()
                .zip(self.shape().stride_contiguous().iter())
            {
                coordinates.push(
                    linear
                        .div_scalar(stride as f64)?
                        .floor()?
                        .fmod_scalar(size as f64)?
                        .to_dtype(DType::I64)?,
                );
            }
            return Self::stack(&coordinates.iter().collect::<Vec<_>>(), 1);
        }
        let (data, layout) = self.mask_input()?;
        let (values, shape) = masks::argwhere(data, layout)?;
        Self::from_exact_owned_storage(Storage::Cpu(values), shape)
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
                    <$ty as super::RangeElement>::one(),
                    <$ty as super::RangeElement>::zero(),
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
    pub fn one_hot_fill<T: WithDType>(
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
        let mut output =
            T::into_cpu_storage_writer(count, |out| out.extend_repeated(off_value, count))?;
        if count != 0 {
            let stride = crate::shape::checked_element_count(&self.dims()[axis..])?;
            let outer_stride = num_classes * stride;
            let values = T::cpu_storage_as_mut_slice(&mut output)?;
            let (labels, layout) = self.mask_input()?;
            masks::visit_labels(labels, layout, num_classes, ignore_index, |i, label| {
                let outer = i / stride;
                let inner = i % stride;
                values[outer * outer_stride + label * stride + inner] = on_value;
            })?;
        }
        Self::from_exact_owned_storage(Storage::Cpu(output), shape)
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
        #[cfg(feature = "nvidia-cuda")]
        if let (Storage::Cuda(x), Storage::Cuda(y)) = (a.storage(), b.storage())
            && rtol == 0.
            && atol == 0.
            && equal_nan
        {
            let mask = x.equal_nan(a.layout(), y, b.layout())?;
            return Self::from_exact_owned_storage(Storage::Cuda(mask), a.shape().clone());
        }
        if self.device().is_cuda() && self.dtype().is_float() {
            let a = a.to_dtype(DType::F64)?;
            let b = b.to_dtype(DType::F64)?;
            let limit = b.abs()?.affine(rtol, atol)?;
            let close = a.sub(&b)?.abs()?.le(&limit)?;
            let finite = a.is_finite()?.logical_and(&b.is_finite()?)?;
            let matched = a.eq(&b)?.logical_or(&close.logical_and(&finite)?)?;
            if equal_nan {
                return matched.logical_or(&a.is_nan()?.logical_and(&b.is_nan()?)?);
            }
            return Ok(matched);
        }
        Self::from_exact_writer(a.shape().clone(), a.device(), |out| {
            masks::compare_close(a.mask_input()?, b.mask_input()?, tol, Some(out))?;
            Ok(())
        })
    }

    /// Stop at the first mismatch. Empty broadcasts compare equal.
    pub fn all_close(&self, other: &Self, rtol: f64, atol: f64, equal_nan: bool) -> Result<bool> {
        if self.device().is_cuda() && self.dtype().is_float() {
            return self
                .is_close(other, rtol, atol, equal_nan)?
                .all()?
                .cpu()?
                .to_bool();
        }
        let (a, b, tol) = self.close_inputs(other, rtol, atol, equal_nan)?;
        masks::compare_close(a.mask_input()?, b.mask_input()?, tol, None)
    }
}
