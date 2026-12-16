use crate::Storage;
use crate::tensor::Tensor;
use crate::{DType, Error, Result, TensorElement};

crate::tensor::ops::define_ops! { Elementwise;
    Exp => Tensor::exp, Float, Kernel, Fixed(1) -> Tensor [] => preserve;
    Log => Tensor::log, Float, Kernel, Fixed(1) -> Tensor [] => preserve;
    Log1p => Tensor::log1p, Float, Kernel, Fixed(1) -> Tensor [] => preserve;
    Expm1 => Tensor::expm1, Float, Kernel, Fixed(1) -> Tensor [] => preserve;
    Sqrt => Tensor::sqrt, Float, Kernel, Fixed(1) -> Tensor [] => preserve;
    Recip => Tensor::recip, Float, Kernel, Fixed(1) -> Tensor [] => preserve;
    Rsqrt => Tensor::rsqrt, Float, Kernel, Fixed(1) -> Tensor [] => preserve;
    Pow => Tensor::pow, Float, Kernel, Fixed(2) -> Tensor [] => strict;
    Powf => Tensor::powf, Float, Kernel, Fixed(1) -> Tensor [exponent] => preserve;
    Elu => Tensor::elu, Float, Kernel, Fixed(1) -> Tensor [alpha] => preserve;
    WhereCond => Tensor::where_cond, Any, Kernel, Fixed(3) -> Tensor [] => special;
    Minimum => Tensor::minimum, Any, Kernel, Fixed(2) -> Tensor [] => strict;
    Maximum => Tensor::maximum, Any, Kernel, Fixed(2) -> Tensor [] => strict;
    Clamp => Tensor::clamp, Any, Composite, Fixed(1) -> Tensor [min, max] => preserve;
    ClampMin => Tensor::clamp_min, Any, Composite, Fixed(1) -> Tensor [value] => preserve;
    ClampMax => Tensor::clamp_max, Any, Composite, Fixed(1) -> Tensor [value] => preserve;
    Square => Tensor::square, Any, Composite, Fixed(1) -> Tensor [] => preserve;
    Floor => Tensor::floor, Any, Kernel, Fixed(1) -> Tensor [] => preserve;
    Ceil => Tensor::ceil, Any, Kernel, Fixed(1) -> Tensor [] => preserve;
    Round => Tensor::round, Any, Composite, Fixed(1) -> Tensor [] => preserve;
    RoundTo => Tensor::round_to, Any, Kernel, Fixed(1) -> Tensor [decimals] => preserve;
    Trunc => Tensor::trunc, Any, Kernel, Fixed(1) -> Tensor [] => preserve;
    Sign => Tensor::sign, Any, Kernel, Fixed(1) -> Tensor [] => preserve;
    Add => Tensor::add, Any, Kernel, Fixed(2) -> Tensor [] => strict;
    Sub => Tensor::sub, Any, Kernel, Fixed(2) -> Tensor [] => strict;
    Mul => Tensor::mul, Any, Kernel, Fixed(2) -> Tensor [] => strict;
    Div => Tensor::div, Any, Kernel, Fixed(2) -> Tensor [] => strict;
    Neg => Tensor::neg, Any, Kernel, Fixed(1) -> Tensor [] => preserve;
    Abs => Tensor::abs, Any, Kernel, Fixed(1) -> Tensor [] => preserve;
    Affine => Tensor::affine, Any, Kernel, Fixed(1) -> Tensor [mul, add] => preserve;
    Eq => Tensor::eq, Any, Kernel, Fixed(2) -> Tensor [] => predicate;
    Ne => Tensor::ne, Any, Kernel, Fixed(2) -> Tensor [] => predicate;
    Lt => Tensor::lt, Any, Kernel, Fixed(2) -> Tensor [] => predicate;
    Le => Tensor::le, Any, Kernel, Fixed(2) -> Tensor [] => predicate;
    Gt => Tensor::gt, Any, Kernel, Fixed(2) -> Tensor [] => predicate;
    Ge => Tensor::ge, Any, Kernel, Fixed(2) -> Tensor [] => predicate;
    AddScalar => Tensor::add_scalar, Any, Kernel, Fixed(1) -> Tensor [rhs] => preserve;
    SubScalar => Tensor::sub_scalar, Any, Kernel, Fixed(1) -> Tensor [rhs] => preserve;
    MulScalar => Tensor::mul_scalar, Any, Kernel, Fixed(1) -> Tensor [rhs] => preserve;
    DivScalar => Tensor::div_scalar, Any, Kernel, Fixed(1) -> Tensor [rhs] => preserve;
    MinimumScalar => Tensor::minimum_scalar, Any, Kernel, Fixed(1) -> Tensor [value] => preserve;
    MaximumScalar => Tensor::maximum_scalar, Any, Kernel, Fixed(1) -> Tensor [value] => preserve;
    EqScalar => Tensor::eq_scalar, Any, Kernel, Fixed(1) -> Tensor [scalar] => predicate;
    NeScalar => Tensor::ne_scalar, Any, Kernel, Fixed(1) -> Tensor [scalar] => predicate;
    LtScalar => Tensor::lt_scalar, Any, Kernel, Fixed(1) -> Tensor [scalar] => predicate;
    LeScalar => Tensor::le_scalar, Any, Kernel, Fixed(1) -> Tensor [scalar] => predicate;
    GtScalar => Tensor::gt_scalar, Any, Kernel, Fixed(1) -> Tensor [scalar] => predicate;
    GeScalar => Tensor::ge_scalar, Any, Kernel, Fixed(1) -> Tensor [scalar] => predicate;
    BroadcastAdd => Tensor::broadcast_add, Any, Composite, Fixed(2) -> Tensor [] => broadcast;
    BroadcastSub => Tensor::broadcast_sub, Any, Composite, Fixed(2) -> Tensor [] => broadcast;
    BroadcastMul => Tensor::broadcast_mul, Any, Composite, Fixed(2) -> Tensor [] => broadcast;
    BroadcastDiv => Tensor::broadcast_div, Any, Composite, Fixed(2) -> Tensor [] => broadcast;
    BroadcastMinimum => Tensor::broadcast_minimum, Any, Composite, Fixed(2) -> Tensor [] => broadcast;
    BroadcastMaximum => Tensor::broadcast_maximum, Any, Composite, Fixed(2) -> Tensor [] => broadcast;
    BroadcastPow => Tensor::broadcast_pow, Float, Composite, Fixed(2) -> Tensor [] => broadcast;
}

/// Element-wise binary operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Minimum,
    Maximum,
}

/// Element-wise comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// Element-wise unary operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Abs,
}

#[derive(Clone, Copy)]
pub(crate) enum ElementwiseOp {
    Exp,
    Log,
    Log1p,
    Expm1,
    Sqrt,
    Recip,
    Rsqrt,
    Floor,
    Ceil,
    Trunc,
    Sign,
    RoundTo(i32),
}

impl ElementwiseOp {
    pub(crate) fn name(self) -> &'static str {
        super::OpId::from(self).name()
    }
}

impl Tensor {
    fn binary(&self, rhs: &Self, op: BinaryOp) -> Result<Self> {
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
        Self::from_exact_owned_storage(storage, self.shape().clone())
    }

    fn broadcast_binary(&self, rhs: &Self, op: BinaryOp) -> Result<Self> {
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
        let rhs = rhs.broadcast_as(shape)?;
        lhs.binary(&rhs, op)
    }

    fn unary(&self, op: UnaryOp) -> Result<Self> {
        let storage = self.storage();
        let storage = Storage::unary(storage, self.layout(), op)?;
        Self::from_exact_owned_storage(storage, self.shape().clone())
    }

    fn binary_scalar<T: TensorElement>(&self, scalar: T, op: BinaryOp) -> Result<Self> {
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
        self.binary(rhs, BinaryOp::Add)
    }

    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        self.binary(rhs, BinaryOp::Sub)
    }

    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        self.binary(rhs, BinaryOp::Mul)
    }

    pub fn div(&self, rhs: &Self) -> Result<Self> {
        self.binary(rhs, BinaryOp::Div)
    }

    pub fn broadcast_add(&self, rhs: &Self) -> Result<Self> {
        self.broadcast_binary(rhs, BinaryOp::Add)
    }

    pub fn broadcast_sub(&self, rhs: &Self) -> Result<Self> {
        self.broadcast_binary(rhs, BinaryOp::Sub)
    }

    pub fn broadcast_mul(&self, rhs: &Self) -> Result<Self> {
        self.broadcast_binary(rhs, BinaryOp::Mul)
    }

    pub fn broadcast_div(&self, rhs: &Self) -> Result<Self> {
        self.broadcast_binary(rhs, BinaryOp::Div)
    }

    pub fn add_scalar<T: TensorElement>(&self, rhs: T) -> Result<Self> {
        self.binary_scalar(rhs, BinaryOp::Add)
    }

    pub fn sub_scalar<T: TensorElement>(&self, rhs: T) -> Result<Self> {
        self.binary_scalar(rhs, BinaryOp::Sub)
    }

    pub fn mul_scalar<T: TensorElement>(&self, rhs: T) -> Result<Self> {
        self.binary_scalar(rhs, BinaryOp::Mul)
    }

    pub fn div_scalar<T: TensorElement>(&self, rhs: T) -> Result<Self> {
        self.binary_scalar(rhs, BinaryOp::Div)
    }

    pub fn neg(&self) -> Result<Self> {
        self.unary(UnaryOp::Neg)
    }

    pub fn abs(&self) -> Result<Self> {
        self.unary(UnaryOp::Abs)
    }

    /// Applies `value * mul + add` element-wise in the tensor's dtype.
    pub fn affine(&self, mul: f64, add: f64) -> Result<Self> {
        if self.elem_count() == 0 {
            return Ok(self.clone());
        }
        let storage = self.storage();
        let storage = Storage::affine(storage, self.layout(), mul, add)?;
        Self::from_exact_owned_storage(storage, self.shape().clone())
    }

    /// Applies the Exponential Linear Unit function element-wise.
    pub fn elu(&self, alpha: f64) -> Result<Self> {
        if self.elem_count() == 0 {
            return Ok(self.clone());
        }
        let storage = self.storage();
        let storage = Storage::elu(storage, self.layout(), alpha)?;
        Self::from_exact_owned_storage(storage, self.shape().clone())
    }

    /// Raises every element to a scalar floating-point exponent.
    pub fn powf(&self, exponent: f64) -> Result<Self> {
        if self.elem_count() == 0 {
            return Ok(self.clone());
        }
        let storage = self.storage();
        let storage = Storage::powf(storage, self.layout(), exponent)?;
        Self::from_exact_owned_storage(storage, self.shape().clone())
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
        let storage = Storage::pow(self.storage(), self.layout(), rhs.storage(), rhs.layout())?;
        Self::from_exact_owned_storage(storage, self.shape().clone())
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

    fn cmp_tensor(&self, rhs: &Self, op: CmpOp) -> Result<Self> {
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
        let lhs_storage = lhs.storage();
        let rhs_storage = rhs.storage();
        let storage = Storage::cmp(lhs_storage, lhs.layout(), rhs_storage, rhs.layout(), op)?;
        Self::from_exact_owned_storage(storage, shape)
    }

    fn cmp_scalar_tensor<T: TensorElement>(&self, scalar: T, op: CmpOp) -> Result<Self> {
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

    pub fn cmp_scalar<T: TensorElement>(&self, scalar: T, op: CmpOp) -> Result<Self> {
        self.cmp_scalar_tensor(scalar, op)
    }

    pub fn eq(&self, rhs: &Self) -> Result<Self> {
        self.cmp_tensor(rhs, CmpOp::Eq)
    }

    pub fn eq_scalar<T: TensorElement>(&self, scalar: T) -> Result<Self> {
        self.cmp_scalar_tensor(scalar, CmpOp::Eq)
    }

    pub fn ne(&self, rhs: &Self) -> Result<Self> {
        self.cmp_tensor(rhs, CmpOp::Ne)
    }

    pub fn ne_scalar<T: TensorElement>(&self, scalar: T) -> Result<Self> {
        self.cmp_scalar_tensor(scalar, CmpOp::Ne)
    }

    pub fn lt(&self, rhs: &Self) -> Result<Self> {
        self.cmp_tensor(rhs, CmpOp::Lt)
    }

    pub fn lt_scalar<T: TensorElement>(&self, scalar: T) -> Result<Self> {
        self.cmp_scalar_tensor(scalar, CmpOp::Lt)
    }

    pub fn le(&self, rhs: &Self) -> Result<Self> {
        self.cmp_tensor(rhs, CmpOp::Le)
    }

    pub fn le_scalar<T: TensorElement>(&self, scalar: T) -> Result<Self> {
        self.cmp_scalar_tensor(scalar, CmpOp::Le)
    }

    pub fn gt(&self, rhs: &Self) -> Result<Self> {
        self.cmp_tensor(rhs, CmpOp::Gt)
    }

    pub fn gt_scalar<T: TensorElement>(&self, scalar: T) -> Result<Self> {
        self.cmp_scalar_tensor(scalar, CmpOp::Gt)
    }

    pub fn ge(&self, rhs: &Self) -> Result<Self> {
        self.cmp_tensor(rhs, CmpOp::Ge)
    }

    pub fn ge_scalar<T: TensorElement>(&self, scalar: T) -> Result<Self> {
        self.cmp_scalar_tensor(scalar, CmpOp::Ge)
    }

    fn elementwise(&self, op: ElementwiseOp) -> Result<Self> {
        let storage = self.storage().elementwise(self.layout(), op)?;
        Self::from_exact_owned_storage(storage, self.shape().clone())
    }

    pub fn exp(&self) -> Result<Self> {
        self.elementwise(ElementwiseOp::Exp)
    }

    pub fn log(&self) -> Result<Self> {
        self.elementwise(ElementwiseOp::Log)
    }

    pub fn log1p(&self) -> Result<Self> {
        self.elementwise(ElementwiseOp::Log1p)
    }

    pub fn expm1(&self) -> Result<Self> {
        self.elementwise(ElementwiseOp::Expm1)
    }

    pub fn sqrt(&self) -> Result<Self> {
        self.elementwise(ElementwiseOp::Sqrt)
    }

    pub fn recip(&self) -> Result<Self> {
        self.elementwise(ElementwiseOp::Recip)
    }

    pub fn rsqrt(&self) -> Result<Self> {
        self.elementwise(ElementwiseOp::Rsqrt)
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

    pub fn minimum(&self, rhs: &Self) -> Result<Self> {
        self.binary(rhs, BinaryOp::Minimum)
    }

    pub fn broadcast_minimum(&self, rhs: &Self) -> Result<Self> {
        self.broadcast_binary(rhs, BinaryOp::Minimum)
    }

    pub fn minimum_scalar<T: TensorElement>(&self, value: T) -> Result<Self> {
        self.binary_scalar(value, BinaryOp::Minimum)
    }

    pub fn clamp_max<T: TensorElement>(&self, value: T) -> Result<Self> {
        self.minimum_scalar(value)
    }

    pub fn maximum(&self, rhs: &Self) -> Result<Self> {
        self.binary(rhs, BinaryOp::Maximum)
    }

    pub fn broadcast_maximum(&self, rhs: &Self) -> Result<Self> {
        self.broadcast_binary(rhs, BinaryOp::Maximum)
    }

    pub fn maximum_scalar<T: TensorElement>(&self, value: T) -> Result<Self> {
        self.binary_scalar(value, BinaryOp::Maximum)
    }

    pub fn clamp_min<T: TensorElement>(&self, value: T) -> Result<Self> {
        self.maximum_scalar(value)
    }

    pub fn clamp<T: TensorElement>(&self, min: T, max: T) -> Result<Self> {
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
        let condition = self.broadcast_as(shape.clone())?;
        let on_true = on_true.broadcast_as(shape.clone())?;
        let on_false = on_false.broadcast_as(shape.clone())?;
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
        Self::from_exact_owned_storage(storage, shape)
    }
}
