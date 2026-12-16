use super::{OpId, OpParams, OpScalar};
use crate::tensor::Tensor;
use crate::{Error, Result, TensorElement};

crate::tensor::ops::define_ops! { Elementwise;
    2: Exp => Tensor::exp, Kernel, Fixed(1) -> Tensor [] => preserve, Native, auto;
    3: Log => Tensor::log, Kernel, Fixed(1) -> Tensor [] => preserve, Native, auto;
    4: Log1p => Tensor::log1p, Kernel, Fixed(1) -> Tensor [] => preserve, Native, auto;
    5: Expm1 => Tensor::expm1, Kernel, Fixed(1) -> Tensor [] => preserve, Native, auto;
    6: Sqrt => Tensor::sqrt, Kernel, Fixed(1) -> Tensor [] => preserve, Native, auto;
    7: Recip => Tensor::recip, Kernel, Fixed(1) -> Tensor [] => preserve, Native, auto;
    8: Rsqrt => Tensor::rsqrt, Kernel, Fixed(1) -> Tensor [] => preserve, Native, auto;
    /// Raises each element of `self` to the matching element of `rhs`.
    12: Pow => Tensor::pow, Kernel, Fixed(2) -> Tensor [] => strict, Native, auto;
    13: Powf => Tensor::powf, Kernel, Fixed(1) -> Tensor [exponent] => preserve, Native(reuse_empty);
    14: Elu => Tensor::elu, Kernel, Fixed(1) -> Tensor [alpha] => preserve, Native(reuse_empty);
    39: WhereCond => Tensor::where_cond, Kernel, Fixed(3) -> Tensor [] => special, Planned;
    40: Minimum => Tensor::minimum, Kernel, Fixed(2) -> Tensor [] => strict, Native, auto;
    41: Maximum => Tensor::maximum, Kernel, Fixed(2) -> Tensor [] => strict, Native, auto;
    42: Clamp => Tensor::clamp, Composite, Fixed(1) -> Tensor [min, max] => preserve, clamp;
    43: ClampMin => Tensor::clamp_min, Composite, Fixed(1) -> Tensor [value] => preserve, scalar;
    44: ClampMax => Tensor::clamp_max, Composite, Fixed(1) -> Tensor [value] => preserve, scalar;
    45: Square => Tensor::square, Composite, Fixed(1) -> Tensor [] => preserve, unary;
    46: Floor => Tensor::floor, Kernel, Fixed(1) -> Tensor [] => preserve, Native, auto;
    47: Ceil => Tensor::ceil, Kernel, Fixed(1) -> Tensor [] => preserve, Native, auto;
    48: Round => Tensor::round, Composite, Fixed(1) -> Tensor [] => preserve, unary;
    49: RoundTo => Tensor::round_to, Kernel, Fixed(1) -> Tensor [decimals] => preserve, Native;
    50: Trunc => Tensor::trunc, Kernel, Fixed(1) -> Tensor [] => preserve, Native, auto;
    51: Sign => Tensor::sign, Kernel, Fixed(1) -> Tensor [] => preserve, Native, auto;
    210: Add => Tensor::add, Kernel, Fixed(2) -> Tensor [] => strict, Native, auto;
    211: Sub => Tensor::sub, Kernel, Fixed(2) -> Tensor [] => strict, Native, auto;
    212: Mul => Tensor::mul, Kernel, Fixed(2) -> Tensor [] => strict, Native, auto;
    213: Div => Tensor::div, Kernel, Fixed(2) -> Tensor [] => strict, Native, auto;
    214: Neg => Tensor::neg, Kernel, Fixed(1) -> Tensor [] => preserve, Native, auto;
    215: Abs => Tensor::abs, Kernel, Fixed(1) -> Tensor [] => preserve, Native, auto;
    216: Affine => Tensor::affine, Kernel, Fixed(1) -> Tensor [mul, add] => preserve, Native(reuse_empty);
    217: Eq => Tensor::eq, Kernel, Fixed(2) -> Tensor [] => predicate, Native, auto;
    218: Ne => Tensor::ne, Kernel, Fixed(2) -> Tensor [] => predicate, Native, auto;
    219: Lt => Tensor::lt, Kernel, Fixed(2) -> Tensor [] => predicate, Native, auto;
    220: Le => Tensor::le, Kernel, Fixed(2) -> Tensor [] => predicate, Native, auto;
    221: Gt => Tensor::gt, Kernel, Fixed(2) -> Tensor [] => predicate, Native, auto;
    222: Ge => Tensor::ge, Kernel, Fixed(2) -> Tensor [] => predicate, Native, auto;
    225: AddScalar => Tensor::add_scalar, Kernel, Fixed(1) -> Tensor [rhs] => preserve, Native, auto;
    226: SubScalar => Tensor::sub_scalar, Kernel, Fixed(1) -> Tensor [rhs] => preserve, Native, auto;
    227: MulScalar => Tensor::mul_scalar, Kernel, Fixed(1) -> Tensor [rhs] => preserve, Native, auto;
    228: DivScalar => Tensor::div_scalar, Kernel, Fixed(1) -> Tensor [rhs] => preserve, Native, auto;
    231: MinimumScalar => Tensor::minimum_scalar, Kernel, Fixed(1) -> Tensor [value] => preserve, Native, auto;
    232: MaximumScalar => Tensor::maximum_scalar, Kernel, Fixed(1) -> Tensor [value] => preserve, Native, auto;
    233: EqScalar => Tensor::eq_scalar, Kernel, Fixed(1) -> Tensor [scalar] => predicate, Native, auto;
    234: NeScalar => Tensor::ne_scalar, Kernel, Fixed(1) -> Tensor [scalar] => predicate, Native, auto;
    235: LtScalar => Tensor::lt_scalar, Kernel, Fixed(1) -> Tensor [scalar] => predicate, Native, auto;
    236: LeScalar => Tensor::le_scalar, Kernel, Fixed(1) -> Tensor [scalar] => predicate, Native, auto;
    237: GtScalar => Tensor::gt_scalar, Kernel, Fixed(1) -> Tensor [scalar] => predicate, Native, auto;
    238: GeScalar => Tensor::ge_scalar, Kernel, Fixed(1) -> Tensor [scalar] => predicate, Native, auto;
    243: BroadcastAdd => Tensor::broadcast_add, Composite, Fixed(2) -> Tensor [] => broadcast, binary;
    244: BroadcastSub => Tensor::broadcast_sub, Composite, Fixed(2) -> Tensor [] => broadcast, binary;
    245: BroadcastMul => Tensor::broadcast_mul, Composite, Fixed(2) -> Tensor [] => broadcast, binary;
    246: BroadcastDiv => Tensor::broadcast_div, Composite, Fixed(2) -> Tensor [] => broadcast, binary;
    247: BroadcastMinimum => Tensor::broadcast_minimum, Composite, Fixed(2) -> Tensor [] => broadcast, binary;
    248: BroadcastMaximum => Tensor::broadcast_maximum, Composite, Fixed(2) -> Tensor [] => broadcast, binary;
    315: BroadcastPow => Tensor::broadcast_pow, Composite, Fixed(2) -> Tensor [] => broadcast, binary;
}

super::definition::op_enum! {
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
}

super::definition::op_enum! {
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
}

super::definition::op_enum! {
    /// Element-wise unary operation.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum UnaryOp {
        Neg,
        Abs,
    }
}

impl Tensor {
    fn broadcast_binary(&self, rhs: &Self, op: OpId) -> Result<Self> {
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
        Self::apply_tensor(op, &[&lhs, &rhs])
    }

    pub fn broadcast_add(&self, rhs: &Self) -> Result<Self> {
        self.broadcast_binary(rhs, OpId::Add)
    }

    pub fn broadcast_sub(&self, rhs: &Self) -> Result<Self> {
        self.broadcast_binary(rhs, OpId::Sub)
    }

    pub fn broadcast_mul(&self, rhs: &Self) -> Result<Self> {
        self.broadcast_binary(rhs, OpId::Mul)
    }

    pub fn broadcast_div(&self, rhs: &Self) -> Result<Self> {
        self.broadcast_binary(rhs, OpId::Div)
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

    /// Broadcasting version of [`Tensor::pow`].
    pub fn broadcast_pow(&self, rhs: &Self) -> Result<Self> {
        self.broadcast_binary(rhs, OpId::Pow)
    }

    pub fn cmp_scalar<T: TensorElement>(&self, scalar: T, op: CmpOp) -> Result<Self> {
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
        Self::apply_tensor(op.into(), &[self, rhs])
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

    pub fn broadcast_minimum(&self, rhs: &Self) -> Result<Self> {
        self.broadcast_binary(rhs, OpId::Minimum)
    }

    pub fn clamp_max<T: TensorElement>(&self, value: T) -> Result<Self> {
        self.minimum_scalar(value)
    }

    pub fn broadcast_maximum(&self, rhs: &Self) -> Result<Self> {
        self.broadcast_binary(rhs, OpId::Maximum)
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
