use super::{OpId, OpParams, OpScalar};
use crate::tensor::Tensor;
use crate::{Error, Result, TensorElement};

crate::tensor::ops::define_ops! { Elementwise;
    Exp => Tensor::exp, Kernel, Fixed(1) -> Tensor [] => preserve, Native;
    Log => Tensor::log, Kernel, Fixed(1) -> Tensor [] => preserve, Native;
    Log1p => Tensor::log1p, Kernel, Fixed(1) -> Tensor [] => preserve, Native;
    Expm1 => Tensor::expm1, Kernel, Fixed(1) -> Tensor [] => preserve, Native;
    Sqrt => Tensor::sqrt, Kernel, Fixed(1) -> Tensor [] => preserve, Native;
    Recip => Tensor::recip, Kernel, Fixed(1) -> Tensor [] => preserve, Native;
    Rsqrt => Tensor::rsqrt, Kernel, Fixed(1) -> Tensor [] => preserve, Native;
    Pow => Tensor::pow, Kernel, Fixed(2) -> Tensor [] => strict, Native;
    Powf => Tensor::powf, Kernel, Fixed(1) -> Tensor [exponent] => preserve, Native(reuse_empty);
    Elu => Tensor::elu, Kernel, Fixed(1) -> Tensor [alpha] => preserve, Native(reuse_empty);
    WhereCond => Tensor::where_cond, Kernel, Fixed(3) -> Tensor [] => special, Planned;
    Minimum => Tensor::minimum, Kernel, Fixed(2) -> Tensor [] => strict, Native;
    Maximum => Tensor::maximum, Kernel, Fixed(2) -> Tensor [] => strict, Native;
    Clamp => Tensor::clamp, Composite, Fixed(1) -> Tensor [min, max] => preserve, clamp;
    ClampMin => Tensor::clamp_min, Composite, Fixed(1) -> Tensor [value] => preserve, scalar;
    ClampMax => Tensor::clamp_max, Composite, Fixed(1) -> Tensor [value] => preserve, scalar;
    Square => Tensor::square, Composite, Fixed(1) -> Tensor [] => preserve, unary;
    Floor => Tensor::floor, Kernel, Fixed(1) -> Tensor [] => preserve, Native;
    Ceil => Tensor::ceil, Kernel, Fixed(1) -> Tensor [] => preserve, Native;
    Round => Tensor::round, Composite, Fixed(1) -> Tensor [] => preserve, unary;
    RoundTo => Tensor::round_to, Kernel, Fixed(1) -> Tensor [decimals] => preserve, Native;
    Trunc => Tensor::trunc, Kernel, Fixed(1) -> Tensor [] => preserve, Native;
    Sign => Tensor::sign, Kernel, Fixed(1) -> Tensor [] => preserve, Native;
    Add => Tensor::add, Kernel, Fixed(2) -> Tensor [] => strict, Native;
    Sub => Tensor::sub, Kernel, Fixed(2) -> Tensor [] => strict, Native;
    Mul => Tensor::mul, Kernel, Fixed(2) -> Tensor [] => strict, Native;
    Div => Tensor::div, Kernel, Fixed(2) -> Tensor [] => strict, Native;
    Neg => Tensor::neg, Kernel, Fixed(1) -> Tensor [] => preserve, Native;
    Abs => Tensor::abs, Kernel, Fixed(1) -> Tensor [] => preserve, Native;
    Affine => Tensor::affine, Kernel, Fixed(1) -> Tensor [mul, add] => preserve, Native(reuse_empty);
    Eq => Tensor::eq, Kernel, Fixed(2) -> Tensor [] => predicate, Native;
    Ne => Tensor::ne, Kernel, Fixed(2) -> Tensor [] => predicate, Native;
    Lt => Tensor::lt, Kernel, Fixed(2) -> Tensor [] => predicate, Native;
    Le => Tensor::le, Kernel, Fixed(2) -> Tensor [] => predicate, Native;
    Gt => Tensor::gt, Kernel, Fixed(2) -> Tensor [] => predicate, Native;
    Ge => Tensor::ge, Kernel, Fixed(2) -> Tensor [] => predicate, Native;
    AddScalar => Tensor::add_scalar, Kernel, Fixed(1) -> Tensor [rhs] => preserve, Native;
    SubScalar => Tensor::sub_scalar, Kernel, Fixed(1) -> Tensor [rhs] => preserve, Native;
    MulScalar => Tensor::mul_scalar, Kernel, Fixed(1) -> Tensor [rhs] => preserve, Native;
    DivScalar => Tensor::div_scalar, Kernel, Fixed(1) -> Tensor [rhs] => preserve, Native;
    MinimumScalar => Tensor::minimum_scalar, Kernel, Fixed(1) -> Tensor [value] => preserve, Native;
    MaximumScalar => Tensor::maximum_scalar, Kernel, Fixed(1) -> Tensor [value] => preserve, Native;
    EqScalar => Tensor::eq_scalar, Kernel, Fixed(1) -> Tensor [scalar] => predicate, Native;
    NeScalar => Tensor::ne_scalar, Kernel, Fixed(1) -> Tensor [scalar] => predicate, Native;
    LtScalar => Tensor::lt_scalar, Kernel, Fixed(1) -> Tensor [scalar] => predicate, Native;
    LeScalar => Tensor::le_scalar, Kernel, Fixed(1) -> Tensor [scalar] => predicate, Native;
    GtScalar => Tensor::gt_scalar, Kernel, Fixed(1) -> Tensor [scalar] => predicate, Native;
    GeScalar => Tensor::ge_scalar, Kernel, Fixed(1) -> Tensor [scalar] => predicate, Native;
    BroadcastAdd => Tensor::broadcast_add, Composite, Fixed(2) -> Tensor [] => broadcast, binary;
    BroadcastSub => Tensor::broadcast_sub, Composite, Fixed(2) -> Tensor [] => broadcast, binary;
    BroadcastMul => Tensor::broadcast_mul, Composite, Fixed(2) -> Tensor [] => broadcast, binary;
    BroadcastDiv => Tensor::broadcast_div, Composite, Fixed(2) -> Tensor [] => broadcast, binary;
    BroadcastMinimum => Tensor::broadcast_minimum, Composite, Fixed(2) -> Tensor [] => broadcast, binary;
    BroadcastMaximum => Tensor::broadcast_maximum, Composite, Fixed(2) -> Tensor [] => broadcast, binary;
    BroadcastPow => Tensor::broadcast_pow, Composite, Fixed(2) -> Tensor [] => broadcast, binary;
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
        Self::apply_tensor(op.into(), &[self, rhs])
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
        Self::apply_tensor(op.into(), &[self])
    }

    fn binary_scalar<T: TensorElement>(&self, scalar: T, op: BinaryOp) -> Result<Self> {
        let id = match op {
            BinaryOp::Add => OpId::AddScalar,
            BinaryOp::Sub => OpId::SubScalar,
            BinaryOp::Mul => OpId::MulScalar,
            BinaryOp::Div => OpId::DivScalar,
            BinaryOp::Minimum => OpId::MinimumScalar,
            BinaryOp::Maximum => OpId::MaximumScalar,
        };
        Self::apply_one(id, &[self], &OpParams::Scalar(OpScalar::new(scalar)?))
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
        Self::apply_one(OpId::Affine, &[self], &OpParams::Affine { mul, add })
    }

    /// Applies the Exponential Linear Unit function element-wise.
    pub fn elu(&self, alpha: f64) -> Result<Self> {
        Self::apply_one(OpId::Elu, &[self], &OpParams::Alpha(alpha))
    }

    /// Raises every element to a scalar floating-point exponent.
    pub fn powf(&self, exponent: f64) -> Result<Self> {
        Self::apply_one(OpId::Powf, &[self], &OpParams::Exponent(exponent))
    }

    /// Raises each element of `self` to the matching element of `rhs`.
    pub fn pow(&self, rhs: &Self) -> Result<Self> {
        Self::apply_tensor(OpId::Pow, &[self, rhs])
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
        Self::apply_tensor(op.into(), &[self, rhs])
    }

    fn cmp_scalar_tensor<T: TensorElement>(&self, scalar: T, op: CmpOp) -> Result<Self> {
        let id = match op {
            CmpOp::Eq => OpId::EqScalar,
            CmpOp::Ne => OpId::NeScalar,
            CmpOp::Lt => OpId::LtScalar,
            CmpOp::Le => OpId::LeScalar,
            CmpOp::Gt => OpId::GtScalar,
            CmpOp::Ge => OpId::GeScalar,
        };
        Self::apply_one(id, &[self], &OpParams::Scalar(OpScalar::new(scalar)?))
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
        Self::apply_tensor(op.into(), &[self])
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
        Self::apply_one(OpId::RoundTo, &[self], &OpParams::Decimals(decimals))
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
        Self::apply_tensor(OpId::WhereCond, &[self, on_true, on_false])
    }
}
