use crate::tensor::Tensor;
use crate::tensor::ops::Eager;
use crate::{Error, Result, TensorElement};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Elementwise;
    2: Exp => Tensor::exp, Kernel, Fixed(1) -> Tensor [] => preserve, auto jvp(Custom) jet(Recurrence) batch(Elementwise) ir(Plain "rivet.exp") lowering(StableHlo shared(float));
    3: Log => Tensor::log, Kernel, Fixed(1) -> Tensor [] => preserve, auto jvp(Custom) jet(Recurrence) batch(Elementwise) ir(Plain "rivet.log") lowering(StableHlo shared(float));
    4: Log1p => Tensor::log1p, Kernel, Fixed(1) -> Tensor [] => preserve, auto jvp(Custom) jet(Recurrence) batch(Elementwise) ir(Plain "rivet.log1p") lowering(StableHlo shared(float));
    5: Expm1 => Tensor::expm1, Kernel, Fixed(1) -> Tensor [] => preserve, auto jvp(Custom) jet(Recurrence) batch(Elementwise) ir(Plain "rivet.expm1") lowering(StableHlo shared(float));
    6: Sqrt => Tensor::sqrt, Kernel, Fixed(1) -> Tensor [] => preserve, auto jvp(Custom) jet(Recurrence) batch(Elementwise) ir(Plain "rivet.sqrt") lowering(StableHlo shared(float));
    7: Recip => Tensor::recip, Kernel, Fixed(1) -> Tensor [] => preserve, auto jvp(Custom) jet(Recurrence) batch(Elementwise) ir(Plain "rivet.recip") lowering(Decomposition shared(float));
    8: Rsqrt => Tensor::rsqrt, Kernel, Fixed(1) -> Tensor [] => preserve, auto jvp(Custom) jet(Recurrence) batch(Elementwise) ir(Plain "rivet.rsqrt") lowering(StableHlo shared(float));
    /// Raises each element of `self` to the matching element of `rhs`.
    12: Pow => Tensor::pow, Kernel, Fixed(2) -> Tensor [] => strict, auto jvp(Custom) jet(Recurrence) batch(Elementwise) ir(Plain "rivet.pow") lowering(StableHlo shared(float));
    13: Powf => Tensor::powf, Kernel, Fixed(1) -> Tensor [exponent] => preserve jvp(Custom) jet(Recurrence) batch(Elementwise, f64) param(Right BroadcastPow) ir(Float "rivet.powf") lowering(StableHlo shared(float));
    14: Elu => Tensor::elu, Kernel, Fixed(1) -> Tensor [alpha] => preserve jvp(Custom) jet(Recurrence) batch(Elementwise, f64) param(Dynamic) ir(Float "rivet.elu") lowering(Decomposition shared(float));
    39: WhereCond => Tensor::where_cond, Kernel, Fixed(3) -> Tensor [] => special jvp(Custom) jet(Linear) batch(Broadcasting) ir(Plain "rivet.where_cond") lowering(StableHlo, cpu_all shared(mask));
    40: Minimum => Tensor::minimum, Kernel, Fixed(2) -> Tensor [] => strict, auto jvp(Custom) jet(Linear) batch(Elementwise) ir(Plain "rivet.minimum") lowering(Decomposition shared(all));
    41: Maximum => Tensor::maximum, Kernel, Fixed(2) -> Tensor [] => strict, auto jvp(Custom) jet(Linear) batch(Elementwise) ir(Plain "rivet.maximum") lowering(Decomposition shared(all));
    42: Clamp => Tensor::clamp, Composite, Fixed(1) -> Tensor [min, max] => preserve jvp(Custom) jet(Linear) batch(Elementwise, scalars) param(Dynamic) ir(Clamp "rivet.clamp") lowering(Decomposition, cpu_all);
    43: ClampMin => Tensor::clamp_min, Composite, Fixed(1) -> Tensor [value] => preserve jvp(Custom) jet(Linear) batch(Elementwise, scalar) param(Right BroadcastMaximum) ir(Scalar "rivet.clamp_min") lowering(Decomposition, cpu_all);
    44: ClampMax => Tensor::clamp_max, Composite, Fixed(1) -> Tensor [value] => preserve jvp(Custom) jet(Linear) batch(Elementwise, scalar) param(Right BroadcastMinimum) ir(Scalar "rivet.clamp_max") lowering(Decomposition, cpu_all);
    45: Square => Tensor::square, Composite, Fixed(1) -> Tensor [] => preserve jvp(Composite) batch(Elementwise) ir(Plain "rivet.square") lowering(StableHlo shared(all));
    46: Floor => Tensor::floor, Kernel, Fixed(1) -> Tensor [] => preserve, auto jvp(Zero) batch(Elementwise) ir(Plain "rivet.floor") lowering(StableHlo, cpu_all shared(float));
    47: Ceil => Tensor::ceil, Kernel, Fixed(1) -> Tensor [] => preserve, auto jvp(Zero) batch(Elementwise) ir(Plain "rivet.ceil") lowering(StableHlo, cpu_all shared(float));
    48: Round => Tensor::round, Composite, Fixed(1) -> Tensor [] => preserve jvp(Zero) batch(Elementwise) ir(Plain "rivet.round") lowering(StableHlo, cpu_all shared(float));
    49: RoundTo => Tensor::round_to, Kernel, Fixed(1) -> Tensor [decimals] => preserve jvp(Zero) batch(Elementwise, i32) ir(Decimals "rivet.round_to") lowering(Decomposition shared(all));
    50: Trunc => Tensor::trunc, Kernel, Fixed(1) -> Tensor [] => preserve, auto jvp(Zero) batch(Elementwise) ir(Plain "rivet.trunc") lowering(Decomposition, cpu_all shared(float));
    51: Sign => Tensor::sign, Kernel, Fixed(1) -> Tensor [] => preserve, auto jvp(Zero) batch(Elementwise) ir(Plain "rivet.sign") lowering(StableHlo, cpu_all shared(float));
    210: Add => Tensor::add, Kernel, Fixed(2) -> Tensor [] => strict, auto jvp(Linear) batch(Elementwise) ir(Plain "rivet.add") lowering(StableHlo shared(all));
    211: Sub => Tensor::sub, Kernel, Fixed(2) -> Tensor [] => strict, auto jvp(Linear) batch(Elementwise) ir(Plain "rivet.sub") lowering(StableHlo shared(all));
    212: Mul => Tensor::mul, Kernel, Fixed(2) -> Tensor [] => strict, auto jvp(Bilinear) batch(Elementwise) ir(Plain "rivet.mul") lowering(StableHlo shared(all));
    213: Div => Tensor::div, Kernel, Fixed(2) -> Tensor [] => strict, auto jvp(Custom) jet(Recurrence) batch(Elementwise) ir(Plain "rivet.div") lowering(StableHlo shared(all));
    214: Neg => Tensor::neg, Kernel, Fixed(1) -> Tensor [] => preserve, auto jvp(Linear) batch(Elementwise) ir(Plain "rivet.neg") lowering(StableHlo, cpu_all shared(signed));
    215: Abs => Tensor::abs, Kernel, Fixed(1) -> Tensor [] => preserve, auto jvp(Custom) jet(Linear) batch(Elementwise) ir(Plain "rivet.abs") lowering(StableHlo, cpu_all shared(all));
    216: Affine => Tensor::affine, Kernel, Fixed(1) -> Tensor [mul, add] => preserve jvp(Linear) batch(Elementwise, (f64,f64)) param(Dynamic) ir(Affine "rivet.affine") lowering(Decomposition shared(all));
    217: Eq => Tensor::eq, Kernel, Fixed(2) -> Tensor [] => predicate, auto jvp(Zero) batch(Broadcasting) ir(Plain "rivet.eq") lowering(StableHlo shared(all));
    218: Ne => Tensor::ne, Kernel, Fixed(2) -> Tensor [] => predicate, auto jvp(Zero) batch(Broadcasting) ir(Plain "rivet.ne") lowering(StableHlo shared(all));
    219: Lt => Tensor::lt, Kernel, Fixed(2) -> Tensor [] => predicate, auto jvp(Zero) batch(Broadcasting) ir(Plain "rivet.lt") lowering(StableHlo shared(all));
    220: Le => Tensor::le, Kernel, Fixed(2) -> Tensor [] => predicate, auto jvp(Zero) batch(Broadcasting) ir(Plain "rivet.le") lowering(StableHlo shared(all));
    221: Gt => Tensor::gt, Kernel, Fixed(2) -> Tensor [] => predicate, auto jvp(Zero) batch(Broadcasting) ir(Plain "rivet.gt") lowering(StableHlo shared(all));
    222: Ge => Tensor::ge, Kernel, Fixed(2) -> Tensor [] => predicate, auto jvp(Zero) batch(Broadcasting) ir(Plain "rivet.ge") lowering(StableHlo shared(all));
    225: AddScalar => Tensor::add_scalar, Kernel, Fixed(1) -> Tensor [rhs] => preserve, auto jvp(Linear) batch(Elementwise, scalar) param(Right BroadcastAdd) ir(Scalar "rivet.add_scalar") lowering(StableHlo shared(all));
    226: SubScalar => Tensor::sub_scalar, Kernel, Fixed(1) -> Tensor [rhs] => preserve, auto jvp(Linear) batch(Elementwise, scalar) param(Right BroadcastSub) ir(Scalar "rivet.sub_scalar") lowering(StableHlo shared(all));
    227: MulScalar => Tensor::mul_scalar, Kernel, Fixed(1) -> Tensor [rhs] => preserve, auto jvp(Linear) batch(Elementwise, scalar) param(Right BroadcastMul) ir(Scalar "rivet.mul_scalar") lowering(StableHlo shared(all));
    228: DivScalar => Tensor::div_scalar, Kernel, Fixed(1) -> Tensor [rhs] => preserve, auto jvp(Linear) batch(Elementwise, scalar) param(Right BroadcastDiv) ir(Scalar "rivet.div_scalar") lowering(StableHlo shared(all));
    231: MinimumScalar => Tensor::minimum_scalar, Kernel, Fixed(1) -> Tensor [value] => preserve, auto jvp(Custom) jet(Linear) batch(Elementwise, scalar) param(Right BroadcastMinimum) ir(Scalar "rivet.minimum_scalar") lowering(Decomposition shared(all));
    232: MaximumScalar => Tensor::maximum_scalar, Kernel, Fixed(1) -> Tensor [value] => preserve, auto jvp(Custom) jet(Linear) batch(Elementwise, scalar) param(Right BroadcastMaximum) ir(Scalar "rivet.maximum_scalar") lowering(Decomposition shared(all));
    233: EqScalar => Tensor::eq_scalar, Kernel, Fixed(1) -> Tensor [scalar] => predicate, auto jvp(Zero) batch(Elementwise, scalar) param(Right Eq) ir(Scalar "rivet.eq_scalar") lowering(StableHlo shared(all));
    234: NeScalar => Tensor::ne_scalar, Kernel, Fixed(1) -> Tensor [scalar] => predicate, auto jvp(Zero) batch(Elementwise, scalar) param(Right Ne) ir(Scalar "rivet.ne_scalar") lowering(StableHlo shared(all));
    235: LtScalar => Tensor::lt_scalar, Kernel, Fixed(1) -> Tensor [scalar] => predicate, auto jvp(Zero) batch(Elementwise, scalar) param(Right Lt) ir(Scalar "rivet.lt_scalar") lowering(StableHlo shared(all));
    236: LeScalar => Tensor::le_scalar, Kernel, Fixed(1) -> Tensor [scalar] => predicate, auto jvp(Zero) batch(Elementwise, scalar) param(Right Le) ir(Scalar "rivet.le_scalar") lowering(StableHlo shared(all));
    237: GtScalar => Tensor::gt_scalar, Kernel, Fixed(1) -> Tensor [scalar] => predicate, auto jvp(Zero) batch(Elementwise, scalar) param(Right Gt) ir(Scalar "rivet.gt_scalar") lowering(StableHlo shared(all));
    238: GeScalar => Tensor::ge_scalar, Kernel, Fixed(1) -> Tensor [scalar] => predicate, auto jvp(Zero) batch(Elementwise, scalar) param(Right Ge) ir(Scalar "rivet.ge_scalar") lowering(StableHlo shared(all));
    243: BroadcastAdd => Tensor::broadcast_add, Composite, Fixed(2) -> Tensor [] => broadcast jvp(Composite) batch(Broadcasting) ir(Plain "rivet.broadcast_add") lowering(StableHlo shared(all));
    244: BroadcastSub => Tensor::broadcast_sub, Composite, Fixed(2) -> Tensor [] => broadcast jvp(Composite) batch(Broadcasting) ir(Plain "rivet.broadcast_sub") lowering(StableHlo shared(all));
    245: BroadcastMul => Tensor::broadcast_mul, Composite, Fixed(2) -> Tensor [] => broadcast jvp(Composite) batch(Broadcasting) ir(Plain "rivet.broadcast_mul") lowering(StableHlo shared(all));
    246: BroadcastDiv => Tensor::broadcast_div, Composite, Fixed(2) -> Tensor [] => broadcast jvp(Composite) batch(Broadcasting) ir(Plain "rivet.broadcast_div") lowering(StableHlo shared(all));
    247: BroadcastMinimum => Tensor::broadcast_minimum, Composite, Fixed(2) -> Tensor [] => broadcast jvp(Composite) batch(Broadcasting) ir(Plain "rivet.broadcast_minimum") lowering(Decomposition shared(all));
    248: BroadcastMaximum => Tensor::broadcast_maximum, Composite, Fixed(2) -> Tensor [] => broadcast jvp(Composite) batch(Broadcasting) ir(Plain "rivet.broadcast_maximum") lowering(Decomposition shared(all));
    315: BroadcastPow => Tensor::broadcast_pow, Composite, Fixed(2) -> Tensor [] => broadcast jvp(Composite) batch(Broadcasting) ir(Plain "rivet.broadcast_pow") lowering(StableHlo shared(float));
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
    fn broadcast_binary(
        &self,
        rhs: &Self,
        op: impl FnOnce(&Self, &Self) -> Result<Self>,
    ) -> Result<Self> {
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
        op(&lhs, &rhs)
    }

    pub fn broadcast_add(&self, rhs: &Self) -> Result<Self> {
        self.weak_binary(rhs, |a, b| bind(primitives::BroadcastAdd, [a, b], ()))
    }

    pub fn broadcast_sub(&self, rhs: &Self) -> Result<Self> {
        self.weak_binary(rhs, |a, b| bind(primitives::BroadcastSub, [a, b], ()))
    }

    pub fn broadcast_mul(&self, rhs: &Self) -> Result<Self> {
        self.weak_binary(rhs, |a, b| bind(primitives::BroadcastMul, [a, b], ()))
    }

    pub fn broadcast_div(&self, rhs: &Self) -> Result<Self> {
        self.weak_binary(rhs, |a, b| bind(primitives::BroadcastDiv, [a, b], ()))
    }

    /// Applies `value * mul + add` element-wise in the tensor's dtype.
    pub fn affine(&self, mul: f64, add: f64) -> Result<Self> {
        bind(primitives::Affine, [self], (mul, add))
    }

    fn coefficient_tensor(&self, value: &Self) -> Result<Self> {
        if value.rank() != 0 {
            return Err(Error::InvalidArgument {
                op: "coefficient",
                reason: "expected a rank-zero tensor",
            });
        }
        if self.dtype() == value.dtype() {
            Ok(value.clone())
        } else {
            value.to_dtype(self.dtype())
        }
    }

    /// Apply an affine transform with two dynamic rank-zero coefficients.
    pub fn affine_tensor(&self, mul: &Self, add: &Self) -> Result<Self> {
        let mul = self.coefficient_tensor(mul)?;
        let add = self.coefficient_tensor(add)?;
        self.broadcast_mul(&mul)?.broadcast_add(&add)
    }

    /// Clamp using two dynamic rank-zero bounds.
    pub fn clamp_tensor(&self, min: &Self, max: &Self) -> Result<Self> {
        let min = self.coefficient_tensor(min)?;
        let max = self.coefficient_tensor(max)?;
        self.broadcast_maximum(&min)?.broadcast_minimum(&max)
    }

    fn negative_branch(&self, alpha: &Self, v: &Self) -> Result<Self> {
        let coefficient = self.coefficient_tensor(alpha)?;
        let zero = self.zeros_like()?;
        let disabled = alpha
            .eq(&alpha.zeros_like()?)?
            .broadcast_as(self.shape().clone())?;
        let branch = disabled.where_cond(&zero, &v.broadcast_mul(&coefficient)?)?;
        self.lt(&zero)?.where_cond(&branch, self)
    }

    /// ELU with a dynamic, differentiable rank-zero coefficient.
    pub fn elu_tensor(&self, alpha: &Self) -> Result<Self> {
        self.negative_branch(alpha, &self.expm1()?)
    }

    /// Leaky ReLU with a dynamic rank-zero negative slope.
    pub fn leaky_relu_tensor(&self, slope: &Self) -> Result<Self> {
        self.negative_branch(slope, self)
    }

    /// Applies the Exponential Linear Unit function element-wise.
    pub fn elu(&self, alpha: f64) -> Result<Self> {
        bind(primitives::Elu, [self], alpha)
    }

    /// Raises every element to a scalar floating-point exponent.
    pub fn powf(&self, exponent: f64) -> Result<Self> {
        bind(primitives::Powf, [self], exponent)
    }

    /// Broadcasting version of [`Tensor::pow`].
    pub fn broadcast_pow(&self, rhs: &Self) -> Result<Self> {
        self.weak_binary(rhs, |a, b| bind(primitives::BroadcastPow, [a, b], ()))
    }

    pub fn cmp_scalar<T: TensorElement>(&self, scalar: T, op: CmpOp) -> Result<Self> {
        match op {
            CmpOp::Eq => self.eq_scalar(scalar),
            CmpOp::Ne => self.ne_scalar(scalar),
            CmpOp::Lt => self.lt_scalar(scalar),
            CmpOp::Le => self.le_scalar(scalar),
            CmpOp::Gt => self.gt_scalar(scalar),
            CmpOp::Ge => self.ge_scalar(scalar),
        }
    }

    pub fn cmp(&self, rhs: &Self, op: CmpOp) -> Result<Self> {
        if self.is_weak_scalar() || rhs.is_weak_scalar() {
            return self.weak_binary(rhs, |a, b| {
                let shape = a.shape().broadcast_shape_binary_op(b.shape())?;
                a.broadcast_as(shape.clone())?
                    .strict_cmp(&b.broadcast_as(shape)?, op)
            });
        }
        self.strict_cmp(rhs, op)
    }

    fn strict_cmp(&self, rhs: &Self, op: CmpOp) -> Result<Self> {
        match op {
            CmpOp::Eq => self.eq(rhs),
            CmpOp::Ne => self.ne(rhs),
            CmpOp::Lt => self.lt(rhs),
            CmpOp::Le => self.le(rhs),
            CmpOp::Gt => self.gt(rhs),
            CmpOp::Ge => self.ge(rhs),
        }
    }

    /// Elementwise square with the same wrapping semantics as multiplication.
    pub fn square(&self) -> Result<Self> {
        bind(primitives::Square, [self], ())
    }

    /// Round halfway values to the nearest even integer.
    pub fn round(&self) -> Result<Self> {
        bind(primitives::Round, [self], ())
    }

    /// Round to a signed number of decimal places using ties-to-even.
    pub fn round_to(&self, decimals: i32) -> Result<Self> {
        bind(primitives::RoundTo, [self], decimals)
    }

    pub fn broadcast_minimum(&self, rhs: &Self) -> Result<Self> {
        self.weak_binary(rhs, |a, b| bind(primitives::BroadcastMinimum, [a, b], ()))
    }

    pub fn clamp_max<T: TensorElement>(&self, value: T) -> Result<Self> {
        bind(primitives::ClampMax, [self], value)
    }

    pub fn broadcast_maximum(&self, rhs: &Self) -> Result<Self> {
        self.weak_binary(rhs, |a, b| bind(primitives::BroadcastMaximum, [a, b], ()))
    }

    pub fn clamp_min<T: TensorElement>(&self, value: T) -> Result<Self> {
        bind(primitives::ClampMin, [self], value)
    }

    pub fn clamp<T: TensorElement>(&self, min: T, max: T) -> Result<Self> {
        bind(primitives::Clamp, [self], (min, max))
    }

    pub fn where_cond(&self, on_true: &Self, on_false: &Self) -> Result<Self> {
        bind(primitives::WhereCond, [self, on_true, on_false], ())
    }
}

impl Eager<[&Tensor; 2], ()> for primitives::BroadcastAdd {
    type Output = Tensor;

    fn eager(self, [this, rhs]: [&Tensor; 2], (): ()) -> Result<Self::Output> {
        this.broadcast_binary(rhs, Tensor::add)
    }
}

impl Eager<[&Tensor; 2], ()> for primitives::BroadcastSub {
    type Output = Tensor;

    fn eager(self, [this, rhs]: [&Tensor; 2], (): ()) -> Result<Self::Output> {
        this.broadcast_binary(rhs, Tensor::sub)
    }
}

impl Eager<[&Tensor; 2], ()> for primitives::BroadcastMul {
    type Output = Tensor;

    fn eager(self, [this, rhs]: [&Tensor; 2], (): ()) -> Result<Self::Output> {
        this.broadcast_binary(rhs, Tensor::mul)
    }
}

impl Eager<[&Tensor; 2], ()> for primitives::BroadcastDiv {
    type Output = Tensor;

    fn eager(self, [this, rhs]: [&Tensor; 2], (): ()) -> Result<Self::Output> {
        this.broadcast_binary(rhs, Tensor::div)
    }
}

impl Eager<[&Tensor; 1], (f64, f64)> for primitives::Affine {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], f64> for primitives::Elu {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], f64> for primitives::Powf {
    type Output = Tensor;
}

impl Eager<[&Tensor; 2], ()> for primitives::BroadcastPow {
    type Output = Tensor;

    fn eager(self, [this, rhs]: [&Tensor; 2], (): ()) -> Result<Self::Output> {
        this.broadcast_binary(rhs, Tensor::pow)
    }
}

impl Eager<[&Tensor; 1], ()> for primitives::Square {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (): ()) -> Result<Self::Output> {
        this.mul(this)
    }
}

impl Eager<[&Tensor; 1], ()> for primitives::Round {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (): ()) -> Result<Self::Output> {
        this.round_to(0)
    }
}

impl Eager<[&Tensor; 1], i32> for primitives::RoundTo {
    type Output = Tensor;
}

impl Eager<[&Tensor; 2], ()> for primitives::BroadcastMinimum {
    type Output = Tensor;

    fn eager(self, [this, rhs]: [&Tensor; 2], (): ()) -> Result<Self::Output> {
        this.broadcast_binary(rhs, Tensor::minimum)
    }
}

impl<T: TensorElement> Eager<[&Tensor; 1], T> for primitives::ClampMax {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], value: T) -> Result<Self::Output> {
        this.minimum_scalar(value)
    }
}

impl Eager<[&Tensor; 2], ()> for primitives::BroadcastMaximum {
    type Output = Tensor;

    fn eager(self, [this, rhs]: [&Tensor; 2], (): ()) -> Result<Self::Output> {
        this.broadcast_binary(rhs, Tensor::maximum)
    }
}

impl<T: TensorElement> Eager<[&Tensor; 1], T> for primitives::ClampMin {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], value: T) -> Result<Self::Output> {
        this.maximum_scalar(value)
    }
}

impl<T: TensorElement> Eager<[&Tensor; 1], (T, T)> for primitives::Clamp {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (min, max): (T, T)) -> Result<Self::Output> {
        this.clamp_min(min)?.clamp_max(max)
    }
}

impl Eager<[&Tensor; 3], ()> for primitives::WhereCond {
    type Output = Tensor;
}
