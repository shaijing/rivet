use super::Tensor;
#[cfg(feature = "autograd")]
use crate::autograd::graph::ProductOp;
#[cfg(feature = "autograd")]
use crate::autograd::precision;
#[cfg(feature = "autograd")]
use crate::autograd::{ActivationRule, ArithmeticRule, LocalOp, VjpRule};
use crate::ops::{BinaryOp, CmpOp, ElementwiseOp, ReduceOp, UnaryOp};
use crate::storage::Storage;
use crate::{DType, Error, Result, Shape, WithDType};

impl Tensor {
    fn with_two_storage<R>(
        lhs: &Self,
        rhs: &Self,
        f: impl FnOnce(&Storage, &Storage) -> Result<R>,
    ) -> Result<R> {
        f(lhs.storage(), rhs.storage())
    }

    fn binary(&self, rhs: &Self, op: BinaryOp) -> Result<Self> {
        self.binary_with_ties(rhs, op, true)
    }

    fn binary_with_ties(&self, rhs: &Self, op: BinaryOp, _split: bool) -> Result<Self> {
        if self.shape() != rhs.shape() {
            return Err(Error::ShapeMismatchBinary {
                lhs: self.dims().to_vec(),
                rhs: rhs.dims().to_vec(),
            });
        }
        if self.dtype() != rhs.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: rhs.dtype(),
            });
        }
        if !self.device().same_device(rhs.device()) {
            return Err(Error::DeviceMismatch);
        }

        let lhs_storage = self.storage();
        let rhs_storage = rhs.storage();
        let storage = Storage::binary(lhs_storage, self.layout(), rhs_storage, rhs.layout(), op)?;
        let output = Self::from_exact_owned_storage(storage, self.shape().clone())?;
        #[cfg(feature = "autograd")]
        if matches!(op, BinaryOp::Minimum | BinaryOp::Maximum) {
            return output.record_pair(self, rhs, _split);
        }
        Ok(output)
    }

    fn broadcast_binary(&self, rhs: &Self, op: BinaryOp) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if precision::promote_pair(self, rhs) {
            return precision::full(self)?.broadcast_binary(&precision::full(rhs)?, op);
        }
        if self.dtype() != rhs.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: rhs.dtype(),
            });
        }
        if !self.device().same_device(rhs.device()) {
            return Err(Error::DeviceMismatch);
        }
        let shape = self.shape().broadcast_shape_binary_op(rhs.shape())?;
        // Expand only the operands that need it. Each expansion records its
        // own inverse reduction before the same-shape primitive is applied.
        let left = (self.shape() != &shape)
            .then(|| self.broadcast_as(&shape))
            .transpose()?;
        let right = (rhs.shape() != &shape)
            .then(|| rhs.broadcast_as(shape))
            .transpose()?;
        let lhs = left.as_ref().unwrap_or(self);
        let rhs = right.as_ref().unwrap_or(rhs);
        match op {
            BinaryOp::Add => lhs.add(rhs),
            BinaryOp::Sub => lhs.sub(rhs),
            BinaryOp::Mul => lhs.mul(rhs),
            BinaryOp::Div => lhs.div(rhs),
            BinaryOp::Minimum | BinaryOp::Maximum => lhs.binary(rhs, op),
        }
    }

    fn unary(&self, op: UnaryOp) -> Result<Self> {
        let storage = self.storage();
        let storage = Storage::unary(storage, self.layout(), op)?;
        Self::from_exact_owned_storage(storage, self.shape().clone())
    }

    fn binary_scalar<T: WithDType>(&self, scalar: T, op: BinaryOp) -> Result<Self> {
        if self.dtype() != T::DTYPE {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: T::DTYPE,
            });
        }
        let storage = self.storage();
        let storage = Storage::binary_scalar(storage, self.layout(), scalar, op)?;
        Self::from_exact_owned_storage(storage, self.shape().clone())
    }

    pub fn add(&self, rhs: &Self) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if precision::promote_pair(self, rhs) {
            return precision::full(self)?.add(&precision::full(rhs)?);
        }
        let output = self.binary(rhs, BinaryOp::Add)?;
        #[cfg(feature = "autograd")]
        let output = output.record_add(self, rhs)?;
        Ok(output)
    }

    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if precision::promote_pair(self, rhs) {
            return precision::full(self)?.sub(&precision::full(rhs)?);
        }
        let output = self.binary(rhs, BinaryOp::Sub)?;
        #[cfg(feature = "autograd")]
        let output = output.record([self, rhs], || Ok(VjpRule::Arithmetic(ArithmeticRule::Sub)))?;
        Ok(output)
    }

    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if precision::promote_pair(self, rhs) {
            return precision::full(self)?.mul(&precision::full(rhs)?);
        }
        let output = self.binary(rhs, BinaryOp::Mul)?;
        #[cfg(feature = "autograd")]
        let output = output.record_mul(self, rhs)?;
        Ok(output)
    }

    pub fn div(&self, rhs: &Self) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if precision::promote_pair(self, rhs) {
            return precision::full(self)?.div(&precision::full(rhs)?);
        }
        let output = self.binary(rhs, BinaryOp::Div)?;
        #[cfg(feature = "autograd")]
        let output = output.record([self, rhs], || {
            let denominator = rhs.save_value("div")?;
            let numerator = if !rhs.requires_grad() {
                None
            } else if self.id() == rhs.id() {
                Some(denominator.clone())
            } else {
                Some(self.save_value("div")?)
            };
            Ok(VjpRule::Arithmetic(ArithmeticRule::Div {
                numerator,
                denominator,
            }))
        })?;
        Ok(output)
    }

    pub fn broadcast_add(&self, rhs: &Self) -> Result<Self> {
        if self.shape() == rhs.shape() {
            return self.add(rhs);
        }
        self.broadcast_binary(rhs, BinaryOp::Add)
    }

    pub fn broadcast_sub(&self, rhs: &Self) -> Result<Self> {
        if self.shape() == rhs.shape() {
            return self.sub(rhs);
        }
        self.broadcast_binary(rhs, BinaryOp::Sub)
    }

    pub fn broadcast_mul(&self, rhs: &Self) -> Result<Self> {
        if self.shape() == rhs.shape() {
            return self.mul(rhs);
        }
        self.broadcast_binary(rhs, BinaryOp::Mul)
    }

    pub fn broadcast_div(&self, rhs: &Self) -> Result<Self> {
        if self.shape() == rhs.shape() {
            return self.div(rhs);
        }
        self.broadcast_binary(rhs, BinaryOp::Div)
    }

    pub fn add_scalar<T: WithDType>(&self, rhs: T) -> Result<Self> {
        let output = self.binary_scalar(rhs, BinaryOp::Add)?;
        #[cfg(feature = "autograd")]
        let output = output.record([self], || Ok(VjpRule::Add))?;
        Ok(output)
    }

    pub fn sub_scalar<T: WithDType>(&self, rhs: T) -> Result<Self> {
        let output = self.binary_scalar(rhs, BinaryOp::Sub)?;
        #[cfg(feature = "autograd")]
        let output = output.record([self], || Ok(VjpRule::Arithmetic(ArithmeticRule::Sub)))?;
        Ok(output)
    }

    pub fn mul_scalar<T: WithDType>(&self, rhs: T) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if self.requires_grad() && crate::autograd::is_grad_enabled() {
            return self.broadcast_mul(&Self::full(rhs, (), self.device())?);
        }
        self.binary_scalar(rhs, BinaryOp::Mul)
    }

    pub fn div_scalar<T: WithDType>(&self, rhs: T) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if self.requires_grad() && crate::autograd::is_grad_enabled() {
            return self.broadcast_div(&Self::full(rhs, (), self.device())?);
        }
        self.binary_scalar(rhs, BinaryOp::Div)
    }

    pub fn neg(&self) -> Result<Self> {
        let output = self.unary(UnaryOp::Neg)?;
        #[cfg(feature = "autograd")]
        let output = output.record([self], || Ok(VjpRule::Arithmetic(ArithmeticRule::Neg)))?;
        Ok(output)
    }

    pub fn abs(&self) -> Result<Self> {
        let output = self.unary(UnaryOp::Abs)?;
        #[cfg(feature = "autograd")]
        let output = output.record_unary(self, LocalOp::Abs, "abs")?;
        Ok(output)
    }

    /// Applies `value * mul + add` element-wise in the tensor's dtype.
    pub fn affine(&self, mul: f64, add: f64) -> Result<Self> {
        if self.elem_count() == 0 {
            return Ok(self.untracked_alias());
        }
        let storage = self.storage();
        let storage = Storage::affine(storage, self.layout(), mul, add)?;
        let output = Self::from_exact_owned_storage(storage, self.shape().clone())?;
        #[cfg(feature = "autograd")]
        let output = output.record([self], || Ok(VjpRule::Scale(mul)))?;
        Ok(output)
    }

    /// Applies the Exponential Linear Unit function element-wise.
    pub fn elu(&self, alpha: f64) -> Result<Self> {
        if self.elem_count() == 0 {
            return Ok(self.untracked_alias());
        }
        let storage = self.storage();
        let storage = Storage::elu(storage, self.layout(), alpha)?;
        let output = Self::from_exact_owned_storage(storage, self.shape().clone())?;
        #[cfg(feature = "autograd")]
        let output = output.record_unary(self, LocalOp::Elu(alpha), "elu")?;
        Ok(output)
    }

    /// Raises every element to a scalar floating-point exponent.
    pub fn powf(&self, exponent: f64) -> Result<Self> {
        if self.elem_count() == 0 {
            return Ok(self.untracked_alias());
        }
        let storage = self.storage();
        let storage = Storage::powf(storage, self.layout(), exponent)?;
        let output = Self::from_exact_owned_storage(storage, self.shape().clone())?;
        #[cfg(feature = "autograd")]
        let output = output.record_unary(self, LocalOp::Power(exponent), "powf")?;
        Ok(output)
    }

    /// Raises each element of `self` to the matching element of `rhs`.
    pub fn pow(&self, rhs: &Self) -> Result<Self> {
        if self.shape() != rhs.shape() {
            return Err(Error::ShapeMismatchBinary {
                lhs: self.dims().to_vec(),
                rhs: rhs.dims().to_vec(),
            });
        }
        if self.dtype() != rhs.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: rhs.dtype(),
            });
        }
        if !self.device().same_device(rhs.device()) {
            return Err(Error::DeviceMismatch);
        }
        let storage = Self::with_two_storage(self, rhs, |lhs_storage, rhs_storage| {
            Storage::pow(lhs_storage, self.layout(), rhs_storage, rhs.layout())
        })?;
        let output = Self::from_exact_owned_storage(storage, self.shape().clone())?;
        #[cfg(feature = "autograd")]
        let output = output.record([self, rhs], || {
            Ok(VjpRule::Arithmetic(ArithmeticRule::Power {
                base: self.save_value("pow")?,
                exponent: rhs.save_value("pow")?,
            }))
        })?;
        Ok(output)
    }

    /// Broadcasting version of [`Tensor::pow`].
    pub fn broadcast_pow(&self, rhs: &Self) -> Result<Self> {
        if self.dtype() != rhs.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: rhs.dtype(),
            });
        }
        if !self.device().same_device(rhs.device()) {
            return Err(Error::DeviceMismatch);
        }
        let shape = self.shape().broadcast_shape_binary_op(rhs.shape())?;
        let lhs = self.broadcast_as(shape.clone())?;
        let rhs = rhs.broadcast_as(shape.clone())?;
        lhs.pow(&rhs)
    }

    /// Computes the dot product of two same-shaped floating-point vectors.
    pub fn dot(&self, rhs: &Self) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if let Some(policy) = precision::pair(self, rhs) {
            return policy.product(self, rhs, precision::Product::Dot);
        }
        if self.rank() != 1 || rhs.rank() != 1 || self.shape() != rhs.shape() {
            return Err(Error::ShapeMismatchBinary {
                lhs: self.dims().to_vec(),
                rhs: rhs.dims().to_vec(),
            });
        }
        if self.dtype() != rhs.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: rhs.dtype(),
            });
        }
        if !self.device().same_device(rhs.device()) {
            return Err(Error::DeviceMismatch);
        }
        let storage = Self::with_two_storage(self, rhs, |lhs_storage, rhs_storage| {
            Storage::dot(lhs_storage, self.layout(), rhs_storage, rhs.layout())
        })?;
        let output = Self::from_exact_owned_storage(storage, Shape::from(()))?;
        #[cfg(feature = "autograd")]
        let output = output.record_product(self, rhs, ProductOp::Dot)?;
        Ok(output)
    }

    /// Computes the Frobenius/L2 norm of all elements.
    pub fn norm(&self) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if precision::promote(self) {
            return precision::full(self)?.norm();
        }
        let storage = self.storage();
        let storage = Storage::norm(storage, self.layout())?;
        let output = Self::from_exact_owned_storage(storage, Shape::from(()))?;
        #[cfg(feature = "autograd")]
        let output = output.record_vector_norm(self, None, 2., "norm")?;
        Ok(output)
    }

    /// Multiply matrices or vectors without batch dimensions. A left vector
    /// contributes a row, a right vector a column. Remove those axes afterward.
    /// Use broadcast_matmul for inputs with leading batch dimensions.
    ///
    /// Supports F32/F64 inputs including transposed and strided views, with
    /// native kernels for supported layouts. The output is always a fresh
    /// row-major contiguous tensor.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        match (self.rank(), rhs.rank()) {
            (1, 1) => return self.dot(rhs),
            (2, 1) => return self.mv(rhs),
            (1, 2) => return self.unsqueeze(0)?.matmul(rhs)?.squeeze(0),
            _ => {}
        }
        #[cfg(feature = "autograd")]
        if let Some(policy) = precision::pair(self, rhs) {
            return policy.product(self, rhs, precision::Product::Matrix);
        }
        if self.dtype() != rhs.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: rhs.dtype(),
            });
        }
        if !self.device().same_device(rhs.device()) {
            return Err(Error::DeviceMismatch);
        }
        if self.rank() != 2 || rhs.rank() != 2 || self.dims()[1] != rhs.dims()[0] {
            return Err(Error::MatmulShapeMismatch {
                lhs: self.dims().to_vec(),
                rhs: rhs.dims().to_vec(),
            });
        }

        if self.matmul_requires_f32(self.dims()[1]) {
            if self.dims()[0] == 0 || rhs.dims()[1] == 0 || self.dims()[1] == 0 {
                return Self::zeros([self.dims()[0], rhs.dims()[1]], self.dtype(), self.device());
            }
            return self
                .to_dtype(DType::F32)?
                .matmul(&rhs.to_dtype(DType::F32)?)?
                .to_dtype(self.dtype());
        }
        let output_shape = Shape::from([self.dims()[0], rhs.dims()[1]]);
        let storage = Self::with_two_storage(self, rhs, |lhs_storage, rhs_storage| {
            Storage::matmul(lhs_storage, self.layout(), rhs_storage, rhs.layout())
        })?;
        let output = Self::from_exact_owned_storage(storage, output_shape)?;
        #[cfg(feature = "autograd")]
        let output = output.record_product(self, rhs, ProductOp::Matmul)?;
        Ok(output)
    }

    /// Performs strict matrix-vector multiplication: `[m, n] * [n] = [m]`.
    pub fn mv(&self, rhs: &Self) -> Result<Self> {
        if self.rank() != 2 || rhs.rank() != 1 || self.dims()[1] != rhs.dims()[0] {
            return Err(Error::MatmulShapeMismatch {
                lhs: self.dims().to_vec(),
                rhs: rhs.dims().to_vec(),
            });
        }
        self.matmul(&rhs.unsqueeze(1)?)?.squeeze(1)
    }

    /// Performs matrix multiplication after broadcasting leading batch
    /// dimensions. Matrix dimensions remain strict: `[... , m, k]` times
    /// `[... , k, n]` produces `[broadcast(...), m, n]`.
    pub fn broadcast_matmul(&self, rhs: &Self) -> Result<Self> {
        if self.rank() <= 2 && rhs.rank() <= 2 {
            return self.matmul(rhs);
        }
        if self.rank() == 1 {
            let y = self.unsqueeze(0)?.broadcast_matmul(rhs)?;
            return y.squeeze(y.rank() - 2);
        }
        if rhs.rank() == 1 {
            let y = self.broadcast_matmul(&rhs.unsqueeze(1)?)?;
            return y.squeeze(y.rank() - 1);
        }
        #[cfg(feature = "autograd")]
        if let Some(policy) = precision::pair(self, rhs) {
            return policy.product(self, rhs, precision::Product::Batched);
        }
        if self.dtype() != rhs.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: rhs.dtype(),
            });
        }
        if !self.device().same_device(rhs.device()) {
            return Err(Error::DeviceMismatch);
        }
        if self.rank() < 2 || rhs.rank() < 2 {
            return Err(Error::MatmulShapeMismatch {
                lhs: self.dims().to_vec(),
                rhs: rhs.dims().to_vec(),
            });
        }

        let lhs_dims = self.dims();
        let rhs_dims = rhs.dims();
        let lhs_matrix = [lhs_dims[lhs_dims.len() - 2], lhs_dims[lhs_dims.len() - 1]];
        let rhs_matrix = [rhs_dims[rhs_dims.len() - 2], rhs_dims[rhs_dims.len() - 1]];
        if lhs_matrix[1] != rhs_matrix[0] {
            return Err(Error::MatmulShapeMismatch {
                lhs: self.dims().to_vec(),
                rhs: rhs.dims().to_vec(),
            });
        }
        let lhs_batch = Shape::from(lhs_dims[..lhs_dims.len() - 2].to_vec());
        let rhs_batch = Shape::from(rhs_dims[..rhs_dims.len() - 2].to_vec());
        let batch = lhs_batch.broadcast_shape_binary_op(&rhs_batch)?;
        if self.matmul_requires_f32(lhs_matrix[1]) {
            if batch.dims().contains(&0) || lhs_matrix.contains(&0) || rhs_matrix[1] == 0 {
                let mut dims = batch.dims().to_vec();
                dims.extend_from_slice(&[lhs_matrix[0], rhs_matrix[1]]);
                return Self::zeros(dims, self.dtype(), self.device());
            }
            return self
                .to_dtype(DType::F32)?
                .broadcast_matmul(&rhs.to_dtype(DType::F32)?)?
                .to_dtype(self.dtype());
        }
        // CPU kernels accept strided inputs, including partially broadcast
        // batches. Only construct views for operands that actually expand.
        let expand = |input: &Self, matrix: [usize; 2]| {
            if input.dims()[..input.rank() - 2] == *batch.dims() {
                return Ok(input.clone());
            }
            let mut dims = Vec::with_capacity(batch.rank() + 2);
            dims.extend_from_slice(batch.dims());
            dims.extend_from_slice(&matrix);
            input.broadcast_as(dims)
        };
        let lhs = expand(self, lhs_matrix)?;
        let rhs = expand(rhs, rhs_matrix)?;
        let empty = batch.dims().contains(&0);
        let mut output_dims = batch.into_dims();
        output_dims.extend_from_slice(&[lhs_matrix[0], rhs_matrix[1]]);
        let output = if empty {
            Self::zeros(output_dims, self.dtype(), self.device())?
        } else if self.device().is_cuda() {
            Self::from_exact_owned_storage(
                Storage::matmul(lhs.storage(), lhs.layout(), rhs.storage(), rhs.layout())?,
                output_dims.into(),
            )?
        } else {
            lhs.cpu_broadcast_matmul(&rhs, Shape::from(output_dims))?
        };
        #[cfg(feature = "autograd")]
        let output = output.record_product(&lhs, &rhs, ProductOp::Matmul)?;
        Ok(output)
    }

    fn matmul_requires_f32(&self, depth: usize) -> bool {
        self.dtype() == DType::BF16
            || (self.dtype() == DType::F16
                && depth > crate::cpu_backend::matmul::F16_FULL_ACCUMULATION_DEPTH)
    }

    fn reduce_dim(&self, dim: usize, keepdim: bool, op: ReduceOp) -> Result<Self> {
        self.dim(dim)?;
        let storage = self.storage();
        let storage = Storage::reduce_dim(storage, self.layout(), dim, keepdim, op)?;
        let mut dims = self.dims().to_vec();
        if keepdim {
            dims[dim] = 1;
        } else {
            dims.remove(dim);
        }
        let output = Self::from_exact_owned_storage(storage, Shape::from(dims))?;
        #[cfg(feature = "autograd")]
        if matches!(op, ReduceOp::Min | ReduceOp::Max) {
            return output.record_extreme(self, &[dim]);
        }
        Ok(output)
    }

    fn reduce_all(&self, op: ReduceOp) -> Result<Self> {
        let storage = self.storage();
        let storage = Storage::reduce_all(storage, self.layout(), op)?;
        let output = Self::from_exact_owned_storage(storage, Shape::from(()))?;
        #[cfg(feature = "autograd")]
        if self.requires_grad()
            && crate::autograd::is_grad_enabled()
            && matches!(op, ReduceOp::Min | ReduceOp::Max)
        {
            return output.record_extreme(self, &(0..self.rank()).collect::<Vec<_>>());
        }
        Ok(output)
    }

    fn sum_axis(&self, dim: usize, keepdim: bool) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if precision::promote(self) {
            return precision::full(self)?.sum_axis(dim, keepdim);
        }
        let output = self.reduce_dim(dim, keepdim, ReduceOp::Sum)?;
        #[cfg(feature = "autograd")]
        let output = output.record_reduction(self, &[dim], None)?;
        Ok(output)
    }

    pub fn sum_keepdim(&self, dim: usize) -> Result<Self> {
        self.sum_axis(dim, true)
    }

    pub fn sum(&self, dim: usize) -> Result<Self> {
        self.sum_axis(dim, false)
    }

    pub fn sum_all(&self) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if precision::promote(self) {
            return precision::full(self)?.sum_all();
        }
        #[cfg(feature = "autograd")]
        if self.requires_grad() {
            // Match Python's sum over all axes, including the identity on a
            // scalar (preserve -0.0) and the single-axis vector fast path.
            let output = match self.rank() {
                0 => self.untracked_alias(),
                1 => self.reduce_dim(0, false, ReduceOp::Sum)?,
                _ => self.reduce_all(ReduceOp::Sum)?,
            };
            return output.record_sum_all(self);
        }
        self.reduce_all(ReduceOp::Sum)
    }

    fn mean_axis(&self, dim: usize, keepdim: bool) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if precision::promote(self) {
            return precision::full(self)?.mean_axis(dim, keepdim);
        }
        self.dim(dim)?;
        if self.dtype() == DType::I64 {
            return self.mean_dims(&[dim as isize], keepdim);
        }
        let storage = Storage::mean_dim(self.storage(), self.layout(), dim, keepdim)?;
        let mut dims = self.dims().to_vec();
        if keepdim {
            dims[dim] = 1;
        } else {
            dims.remove(dim);
        }
        let output = Self::from_exact_owned_storage(storage, Shape::from(dims))?;
        #[cfg(feature = "autograd")]
        let output = output.record_reduction(self, &[dim], Some(self.dims()[dim]))?;
        Ok(output)
    }

    pub fn mean_keepdim(&self, dim: usize) -> Result<Self> {
        self.mean_axis(dim, true)
    }

    pub fn mean(&self, dim: usize) -> Result<Self> {
        self.mean_axis(dim, false)
    }

    pub fn mean_all(&self) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if precision::promote(self) {
            return precision::full(self)?.mean_all();
        }
        if self.dtype() == DType::I64 {
            return self.mean_dims(&(0..self.rank() as isize).collect::<Vec<_>>(), false);
        }
        let storage = Storage::mean_all(self.storage(), self.layout())?;
        let output = Self::from_exact_owned_storage(storage, Shape::from(()))?;
        #[cfg(feature = "autograd")]
        let output = output.record_reduction(self, &[], Some(self.elem_count()))?;
        Ok(output)
    }

    /// Computes cumulative sums along one dimension.
    pub fn cumsum(&self, dim: usize) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if precision::promote(self) {
            return precision::full(self)?.cumsum(dim);
        }
        if self.rank() == 0 {
            return Ok(self.untracked_alias());
        }
        self.dim(dim)?;
        if self.device().is_cuda() {
            return self.cuda_prefix(dim, false);
        }
        let storage = self.storage();
        let storage = Storage::cumsum(storage, self.layout(), dim)?;
        let output = Self::from_exact_owned_storage(storage, self.shape().clone())?;
        #[cfg(feature = "autograd")]
        let output = output.record_shape(self, || crate::autograd::ShapeRule::Cumsum(dim))?;
        Ok(output)
    }

    fn log_sum_exp_dim(&self, dim: usize) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if precision::promote(self) {
            return precision::full(self)?.log_sum_exp_dim(dim);
        }
        self.dim(dim)?;
        let output = if self.device().is_cuda() {
            let run = || self.cuda_log_sum_exp_dim(dim);
            #[cfg(feature = "autograd")]
            let value = crate::autograd::no_grad(run)?;
            #[cfg(not(feature = "autograd"))]
            let value = run()?;
            value
        } else {
            let storage = Storage::log_sum_exp(self.storage(), self.layout(), dim)?;
            let mut dims = self.dims().to_vec();
            dims.remove(dim);
            Self::from_exact_owned_storage(storage, Shape::from(dims))?
        };
        #[cfg(feature = "autograd")]
        let output = output.record([self], || {
            Ok(VjpRule::Activation(ActivationRule::LogSumExp {
                input: self.save_value("log_sum_exp")?,
                dim,
            }))
        })?;
        Ok(output)
    }

    fn cuda_log_sum_exp_dim(&self, dim: usize) -> Result<Self> {
        if !self.dtype().is_float() {
            return Err(Error::UnsupportedDTypeForOp {
                op: "log_sum_exp",
                dtype: self.dtype(),
            });
        }
        if self.dims()[dim] == 0 {
            return Err(Error::EmptyReduction {
                op: "log_sum_exp",
                dim,
            });
        }
        let input = self.to_dtype(DType::F64)?;
        let max = input.max_keepdim(dim)?;
        let result = input
            .broadcast_sub(&max)?
            .exp()?
            .sum_keepdim(dim)?
            .log()?
            .add(&max)?;
        max.abs()?
            .eq_scalar(f64::INFINITY)?
            .where_cond(&max, &result)?
            .squeeze(dim)?
            .to_dtype(self.dtype())
    }

    /// Computes a numerically stable log-sum-exp over the listed dimensions.
    /// Dimensions are reduced in descending order and the result removes them.
    pub fn log_sum_exp(&self, dims: &[usize]) -> Result<Self> {
        if dims.is_empty() {
            return Ok(self.untracked_alias());
        }
        let mut dims = dims.to_vec();
        dims.sort_unstable();
        dims.dedup();
        for &dim in &dims {
            self.dim(dim)?;
        }
        let mut result = self.untracked_alias();
        for dim in dims.into_iter().rev() {
            result = result.log_sum_exp_dim(dim)?;
        }
        Ok(result)
    }

    pub fn min_keepdim(&self, dim: usize) -> Result<Self> {
        self.reduce_dim(dim, true, ReduceOp::Min)
    }

    pub fn min(&self, dim: usize) -> Result<Self> {
        self.reduce_dim(dim, false, ReduceOp::Min)
    }

    pub fn min_all(&self) -> Result<Self> {
        self.reduce_all(ReduceOp::Min)
    }

    pub fn max_keepdim(&self, dim: usize) -> Result<Self> {
        self.reduce_dim(dim, true, ReduceOp::Max)
    }

    pub fn max(&self, dim: usize) -> Result<Self> {
        self.reduce_dim(dim, false, ReduceOp::Max)
    }

    pub fn max_all(&self) -> Result<Self> {
        self.reduce_all(ReduceOp::Max)
    }

    pub fn argmin_keepdim(&self, dim: usize) -> Result<Self> {
        self.reduce_dim(dim, true, ReduceOp::ArgMin)
    }

    pub fn argmin(&self, dim: usize) -> Result<Self> {
        self.reduce_dim(dim, false, ReduceOp::ArgMin)
    }

    pub fn argmax_keepdim(&self, dim: usize) -> Result<Self> {
        self.reduce_dim(dim, true, ReduceOp::ArgMax)
    }

    pub fn argmax(&self, dim: usize) -> Result<Self> {
        self.reduce_dim(dim, false, ReduceOp::ArgMax)
    }

    /// Returns I64 indices that sort each row along the last dimension.
    /// Equal elements keep their input order. NaNs sort last in either direction.
    pub fn arg_sort_last_dim(&self, descending: bool) -> Result<Self> {
        if self.rank() == 0 {
            return Err(Error::InvalidDim { dim: 0, rank: 0 });
        }
        let storage = self.storage();
        #[cfg(feature = "nvidia-cuda")]
        if let Storage::Cuda(x) = storage {
            return Self::from_exact_owned_storage(
                Storage::Cuda(x.sorted_indices(self.layout(), self.rank() - 1, descending)?),
                self.shape().clone(),
            );
        }
        let storage = Storage::arg_sort_last_dim(storage, self.layout(), descending)?;
        Self::from_exact_owned_storage(storage, self.shape().clone())
    }

    /// Alias for [`Tensor::arg_sort_last_dim`].
    pub fn argsort_last_dim(&self, descending: bool) -> Result<Self> {
        self.arg_sort_last_dim(descending)
    }

    fn variance_axis(&self, dim: usize, keepdim: bool) -> Result<Self> {
        self.dim(dim)?;
        if self.dtype() == DType::I64 || self.device().is_cuda() {
            return self.var_dims(&[dim as isize], keepdim, 1);
        }
        let storage = Storage::var_dim(self.storage(), self.layout(), dim, keepdim)?;
        let mut dims = self.dims().to_vec();
        if keepdim {
            dims[dim] = 1;
        } else {
            dims.remove(dim);
        }
        let value = Self::from_exact_owned_storage(storage, Shape::from(dims))?;
        #[cfg(feature = "autograd")]
        let value = value.record_statistic(
            self,
            &[dim],
            crate::cpu_backend::reductions::Aggregate::Variance,
            self.dims()[dim],
            1,
        )?;
        Ok(value)
    }

    pub fn var_keepdim(&self, dim: usize) -> Result<Self> {
        self.variance_axis(dim, true)
    }

    pub fn var(&self, dim: usize) -> Result<Self> {
        self.variance_axis(dim, false)
    }

    fn cmp_tensor(&self, rhs: &Self, op: CmpOp) -> Result<Self> {
        #[cfg(feature = "autograd")]
        for t in [self, rhs] {
            if let Some(node) = t.history() {
                node.layer.mark_opaque();
            }
        }
        if self.dtype() != rhs.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: rhs.dtype(),
            });
        }
        if !self.device().same_device(rhs.device()) {
            return Err(Error::DeviceMismatch);
        }
        let shape = self.shape().broadcast_shape_binary_op(rhs.shape())?;
        let lhs = self.broadcast_for_discrete(shape.clone())?;
        let rhs = rhs.broadcast_for_discrete(shape.clone())?;
        let lhs_storage = lhs.storage();
        let rhs_storage = rhs.storage();
        let storage = Storage::cmp(lhs_storage, lhs.layout(), rhs_storage, rhs.layout(), op)?;
        Self::from_exact_owned_storage(storage, shape)
    }

    fn cmp_scalar_tensor<T: WithDType>(&self, scalar: T, op: CmpOp) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if let Some(node) = self.history() {
            node.layer.mark_opaque();
        }
        if self.dtype() != T::DTYPE {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: T::DTYPE,
            });
        }
        let storage = self.storage();
        let storage = Storage::cmp_scalar(storage, self.layout(), scalar, op)?;
        Self::from_exact_owned_storage(storage, self.shape().clone())
    }

    pub fn cmp(&self, rhs: &Self, op: CmpOp) -> Result<Self> {
        self.cmp_tensor(rhs, op)
    }

    pub fn cmp_scalar<T: WithDType>(&self, scalar: T, op: CmpOp) -> Result<Self> {
        self.cmp_scalar_tensor(scalar, op)
    }

    pub fn eq(&self, rhs: &Self) -> Result<Self> {
        self.cmp_tensor(rhs, CmpOp::Eq)
    }

    pub fn eq_scalar<T: WithDType>(&self, scalar: T) -> Result<Self> {
        self.cmp_scalar_tensor(scalar, CmpOp::Eq)
    }

    pub fn ne(&self, rhs: &Self) -> Result<Self> {
        self.cmp_tensor(rhs, CmpOp::Ne)
    }

    pub fn ne_scalar<T: WithDType>(&self, scalar: T) -> Result<Self> {
        self.cmp_scalar_tensor(scalar, CmpOp::Ne)
    }

    pub fn lt(&self, rhs: &Self) -> Result<Self> {
        self.cmp_tensor(rhs, CmpOp::Lt)
    }

    pub fn lt_scalar<T: WithDType>(&self, scalar: T) -> Result<Self> {
        self.cmp_scalar_tensor(scalar, CmpOp::Lt)
    }

    pub fn le(&self, rhs: &Self) -> Result<Self> {
        self.cmp_tensor(rhs, CmpOp::Le)
    }

    pub fn le_scalar<T: WithDType>(&self, scalar: T) -> Result<Self> {
        self.cmp_scalar_tensor(scalar, CmpOp::Le)
    }

    pub fn gt(&self, rhs: &Self) -> Result<Self> {
        self.cmp_tensor(rhs, CmpOp::Gt)
    }

    pub fn gt_scalar<T: WithDType>(&self, scalar: T) -> Result<Self> {
        self.cmp_scalar_tensor(scalar, CmpOp::Gt)
    }

    pub fn ge(&self, rhs: &Self) -> Result<Self> {
        self.cmp_tensor(rhs, CmpOp::Ge)
    }

    pub fn ge_scalar<T: WithDType>(&self, scalar: T) -> Result<Self> {
        self.cmp_scalar_tensor(scalar, CmpOp::Ge)
    }

    fn elementwise(&self, op: ElementwiseOp) -> Result<Self> {
        check_untracked!(op.name(), self);
        self.elementwise_value(op)
    }

    fn elementwise_value(&self, op: ElementwiseOp) -> Result<Self> {
        let storage = self.storage().elementwise(self.layout(), op)?;
        Self::from_exact_owned_storage(storage, self.shape().clone())
    }

    pub fn exp(&self) -> Result<Self> {
        let output = self.elementwise_value(ElementwiseOp::Exp)?;
        #[cfg(feature = "autograd")]
        let output =
            output.record_with_output([self], |out| crate::autograd::UnaryRule::exp(self, out))?;
        Ok(output)
    }

    pub fn log(&self) -> Result<Self> {
        let output = self.elementwise_value(ElementwiseOp::Log)?;
        #[cfg(feature = "autograd")]
        let output = output.record([self], || {
            Ok(VjpRule::Activation(ActivationRule::Log(
                self.save_value("log")?,
            )))
        })?;
        Ok(output)
    }

    pub fn log1p(&self) -> Result<Self> {
        let output = self.elementwise_value(ElementwiseOp::Log1p)?;
        #[cfg(feature = "autograd")]
        let output = output.record_unary(self, LocalOp::Log1p, "log1p")?;
        Ok(output)
    }

    pub fn expm1(&self) -> Result<Self> {
        let output = self.elementwise_value(ElementwiseOp::Expm1)?;
        #[cfg(feature = "autograd")]
        let output = output.record_unary(self, LocalOp::Expm1, "expm1")?;
        Ok(output)
    }

    pub fn sqrt(&self) -> Result<Self> {
        let output = self.elementwise_value(ElementwiseOp::Sqrt)?;
        #[cfg(feature = "autograd")]
        let output = output.record_unary(self, LocalOp::Sqrt, "sqrt")?;
        Ok(output)
    }

    pub fn recip(&self) -> Result<Self> {
        let output = self.elementwise_value(ElementwiseOp::Recip)?;
        #[cfg(feature = "autograd")]
        let output = output.record_unary(self, LocalOp::Reciprocal, "recip")?;
        Ok(output)
    }

    pub fn rsqrt(&self) -> Result<Self> {
        let output = self.elementwise_value(ElementwiseOp::Rsqrt)?;
        #[cfg(feature = "autograd")]
        let output = output.record_unary(self, LocalOp::Rsqrt, "rsqrt")?;
        Ok(output)
    }

    pub fn floor(&self) -> Result<Self> {
        self.elementwise(ElementwiseOp::Floor)
    }

    pub fn ceil(&self) -> Result<Self> {
        self.elementwise(ElementwiseOp::Ceil)
    }

    pub fn trunc(&self) -> Result<Self> {
        self.elementwise(ElementwiseOp::Trunc)
    }

    pub fn sign(&self) -> Result<Self> {
        self.elementwise(ElementwiseOp::Sign)
    }

    /// Elementwise square with the same wrapping semantics as multiplication.
    pub fn square(&self) -> Result<Self> {
        self.mul(self)
    }

    /// Round halfway values to the nearest even integer.
    pub fn round(&self) -> Result<Self> {
        self.round_to(0)
    }

    /// Round to a signed number of decimal places using ties-to-even.
    pub fn round_to(&self, decimals: i32) -> Result<Self> {
        self.elementwise(ElementwiseOp::RoundTo(decimals))
    }

    fn extreme_scalar<T: WithDType>(&self, value: T, op: BinaryOp, _split: bool) -> Result<Self> {
        let output = self.binary_scalar(value, op)?;
        #[cfg(feature = "autograd")]
        if self.requires_grad() && crate::autograd::is_grad_enabled() {
            let bound = Self::full(value, (), self.device())?;
            return output.record_pair(self, &bound, _split);
        }
        Ok(output)
    }

    /// Clip to broadcastable tensor bounds. Equalities pass through to
    /// the input. Apply the lower bound first, then the upper bound.
    pub fn clamp_tensor(&self, min: Option<&Self>, max: Option<&Self>) -> Result<Self> {
        if min.is_none() && max.is_none() {
            return Err(Error::InvalidArgument {
                op: "clamp",
                reason: "expected at least one bound",
            });
        }
        let mut x = self.clone();
        for (bound, op) in [(min, BinaryOp::Maximum), (max, BinaryOp::Minimum)] {
            if let Some(bound) = bound {
                let shape = x.shape().broadcast_shape_binary_op(bound.shape())?;
                let lhs = x.broadcast_as(&shape)?;
                let rhs = bound.broadcast_as(&shape)?;
                x = lhs.binary_with_ties(&rhs, op, false)?;
            }
        }
        Ok(x)
    }

    pub fn minimum(&self, rhs: &Self) -> Result<Self> {
        self.binary(rhs, BinaryOp::Minimum)
    }

    pub fn broadcast_minimum(&self, rhs: &Self) -> Result<Self> {
        self.broadcast_binary(rhs, BinaryOp::Minimum)
    }

    pub fn minimum_scalar<T: WithDType>(&self, value: T) -> Result<Self> {
        self.extreme_scalar(value, BinaryOp::Minimum, true)
    }

    pub fn clamp_max<T: WithDType>(&self, value: T) -> Result<Self> {
        self.extreme_scalar(value, BinaryOp::Minimum, false)
    }

    pub fn maximum(&self, rhs: &Self) -> Result<Self> {
        self.binary(rhs, BinaryOp::Maximum)
    }

    pub fn broadcast_maximum(&self, rhs: &Self) -> Result<Self> {
        self.broadcast_binary(rhs, BinaryOp::Maximum)
    }

    pub fn maximum_scalar<T: WithDType>(&self, value: T) -> Result<Self> {
        self.extreme_scalar(value, BinaryOp::Maximum, true)
    }

    pub fn clamp_min<T: WithDType>(&self, value: T) -> Result<Self> {
        self.extreme_scalar(value, BinaryOp::Maximum, false)
    }

    pub fn clamp<T: WithDType>(&self, min: T, max: T) -> Result<Self> {
        self.clamp_min(min)?.clamp_max(max)
    }

    pub fn where_cond(&self, on_true: &Self, on_false: &Self) -> Result<Self> {
        if self.dtype() != DType::U8 {
            return Err(Error::UnexpectedDType {
                expected: DType::U8,
                actual: self.dtype(),
            });
        }
        if on_true.dtype() != on_false.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: on_true.dtype(),
                rhs: on_false.dtype(),
            });
        }
        if !self.device().same_device(on_true.device())
            || !self.device().same_device(on_false.device())
        {
            return Err(Error::DeviceMismatch);
        }
        let shape = self
            .shape()
            .broadcast_shape_binary_op(on_true.shape())?
            .broadcast_shape_binary_op(on_false.shape())?;
        let expand = |x: &Self| {
            if x.shape() == &shape {
                Ok(x.clone())
            } else {
                x.broadcast_as(&shape)
            }
        };
        let condition = expand(self)?;
        let on_true = expand(on_true)?;
        let on_false = expand(on_false)?;
        let condition_storage = condition.storage();
        let true_storage = on_true.storage();
        let false_storage = on_false.storage();
        let storage = Storage::where_cond(
            condition_storage,
            condition.layout(),
            true_storage,
            on_true.layout(),
            false_storage,
            on_false.layout(),
        )?;
        let output = Self::from_exact_owned_storage(storage, shape)?;
        #[cfg(feature = "autograd")]
        let output = output.record([&on_true, &on_false], || {
            Ok(VjpRule::Activation(ActivationRule::Where(
                condition.save_value("where_cond")?,
            )))
        })?;
        Ok(output)
    }

    pub fn cat(tensors: &[&Self], dim: usize) -> Result<Self> {
        let first = tensors.first().ok_or(Error::EmptyTensorList)?;
        let rank = first.rank();
        if dim >= rank {
            return Err(Error::InvalidConcatDim { dim, rank });
        }

        let mut output_dims = first.dims().to_vec();
        output_dims[dim] = 0;
        for tensor in tensors {
            if tensor.rank() != rank {
                return Err(Error::ShapeMismatchBinary {
                    lhs: first.dims().to_vec(),
                    rhs: tensor.dims().to_vec(),
                });
            }
            if tensor.dtype() != first.dtype() {
                return Err(Error::DTypeMismatch {
                    lhs: first.dtype(),
                    rhs: tensor.dtype(),
                });
            }
            if !tensor.device().same_device(first.device()) {
                return Err(Error::DeviceMismatch);
            }
            for axis in 0..rank {
                if axis != dim && tensor.dims()[axis] != first.dims()[axis] {
                    return Err(Error::ShapeMismatchBinary {
                        lhs: first.dims().to_vec(),
                        rhs: tensor.dims().to_vec(),
                    });
                }
            }
            output_dims[dim] = output_dims[dim]
                .checked_add(tensor.dims()[dim])
                .ok_or(Error::StorageOutOfBounds)?;
        }

        Self::join(tensors, output_dims, dim)
    }

    // Both operations concatenate whole runs after each shared prefix.
    // For stack the inserted axis is implicit, including at the end.
    fn join(tensors: &[&Self], output_dims: Vec<usize>, dim: usize) -> Result<Self> {
        let inputs: Vec<_> = tensors.iter().map(|t| (t.storage(), t.layout())).collect();
        let output_shape = Shape::from(output_dims);
        let storage = if dim == 0 {
            Storage::stack_dim0(&inputs, &output_shape)?
        } else {
            Storage::cat(&inputs, &output_shape, dim)?
        };
        let output = Self::from_exact_owned_storage(storage, output_shape)?;
        #[cfg(feature = "autograd")]
        let output = output.record_inputs(tensors.iter().copied().map(Some), |out| {
            use crate::autograd::ShapeRule;
            if out.rank() != tensors[0].rank() {
                return Ok(VjpRule::Shape(ShapeRule::Stack(dim)));
            }
            let mut start = 0;
            let ranges = tensors
                .iter()
                .map(|t| {
                    let n = t.dims()[dim];
                    let range = (start, n);
                    start += n;
                    range
                })
                .collect();
            Ok(VjpRule::Shape(ShapeRule::Cat(dim, ranges)))
        })?;
        Ok(output)
    }

    pub fn stack(tensors: &[&Self], dim: usize) -> Result<Self> {
        let first = tensors.first().ok_or(Error::EmptyTensorList)?;
        if dim > first.rank() {
            return Err(Error::InvalidConcatDim {
                dim,
                rank: first.rank() + 1,
            });
        }

        for tensor in &tensors[1..] {
            if tensor.shape() != first.shape() {
                return Err(Error::ShapeMismatchBinary {
                    lhs: first.dims().to_vec(),
                    rhs: tensor.dims().to_vec(),
                });
            }
            if tensor.dtype() != first.dtype() {
                return Err(Error::DTypeMismatch {
                    lhs: first.dtype(),
                    rhs: tensor.dtype(),
                });
            }
            if !tensor.device().same_device(first.device()) {
                return Err(Error::DeviceMismatch);
            }
        }
        let mut output_dims = Vec::with_capacity(first.rank() + 1);
        output_dims.extend_from_slice(&first.dims()[..dim]);
        output_dims.push(tensors.len());
        output_dims.extend_from_slice(&first.dims()[dim..]);
        Self::join(tensors, output_dims, dim)
    }
}
