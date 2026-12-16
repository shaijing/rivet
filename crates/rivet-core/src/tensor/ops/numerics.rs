//! Probability transforms, elementary functions and integer operators.
use crate::tensor::Tensor;
use crate::{DType, Error, Result, TensorElement};

macro_rules! numeric_ops {
    (
        unary { $($u:ident => $name:ident;)+ }
        pair { $($p:ident, $ps:ident => $pair:ident, $scalar:ident;)+ }
    ) => {
        super::define_ops! { Numerics;
            Softmax => Tensor::softmax, Kernel, Fixed(1) -> Tensor [dim] => preserve, axis;
            LogSoftmax => Tensor::log_softmax, Kernel, Fixed(1) -> Tensor [dim] => preserve, axis;
            MaskedSoftmax => Tensor::masked_softmax, Kernel, Fixed(2) -> Tensor [dim] => special, pair_axis;
            LeakyRelu => Tensor::leaky_relu, Kernel, Fixed(1) -> Tensor [negative_slope] => preserve;
            Powi => Tensor::powi, Kernel, Fixed(2) -> Tensor [] => special, binary;
            $($u => Tensor::$name, Kernel, Fixed(1) -> Tensor [] => preserve, unary;)+
            $($p => Tensor::$pair, Kernel, Fixed(2) -> Tensor [] => broadcast, binary;
              $ps => Tensor::$scalar, Composite, Fixed(1) -> Tensor [value] => preserve;)+
        }

        #[derive(Clone, Copy)]
        pub(crate) enum Unary { LeakyRelu(f64), $($u,)+ }

        #[derive(Clone, Copy)]
        pub(crate) enum Pair { Powi, $($p,)+ }

        impl Tensor {
            $(
                /// Apply the operation elementwise, preserving the input dtype.
                pub fn $name(&self) -> Result<Self> {
                    self.numeric_unary(Unary::$u, defs::$u.name)
                }
            )+
            $(
                /// Apply the operation with a broadcastable tensor of the same dtype.
                pub fn $pair(&self, other: &Self) -> Result<Self> {
                    self.numeric_pair(other, Pair::$p, defs::$p.name)
                }

                #[doc = concat!("Apply [`Self::", stringify!($pair), "`] with a scalar in the input dtype.")]
                pub fn $scalar<T: TensorElement>(&self, value: T) -> Result<Self> {
                    self.$pair(&Self::full(value, (), self.device())?)
                }
            )+
        }
    };
}

numeric_ops! {
    unary {
        Sigmoid => sigmoid;
        Sin => sin;
        Cos => cos;
        Tan => tan;
        Asin => asin;
        Acos => acos;
        Atan => atan;
        Sinh => sinh;
        Cosh => cosh;
        Tanh => tanh;
        Asinh => asinh;
        Acosh => acosh;
        Atanh => atanh;
        Erf => erf;
        Deg2Rad => deg2rad;
        Rad2Deg => rad2deg;
        Relu => relu;
        Silu => silu;
        Gelu => gelu;
        GeluErf => gelu_erf;
        Softplus => softplus;
        BitwiseNot => bitwise_not;
    }
    pair {
        Atan2, Atan2Scalar => atan2, atan2_scalar;
        Hypot, HypotScalar => hypot, hypot_scalar;
        Remainder, RemainderScalar => remainder, remainder_scalar;
        Fmod, FmodScalar => fmod, fmod_scalar;
        FloorDivide, FloorDivideScalar => floor_divide, floor_divide_scalar;
        BitwiseAnd, BitwiseAndScalar => bitwise_and, bitwise_and_scalar;
        BitwiseOr, BitwiseOrScalar => bitwise_or, bitwise_or_scalar;
        BitwiseXor, BitwiseXorScalar => bitwise_xor, bitwise_xor_scalar;
        BitwiseLeftShift, BitwiseLeftShiftScalar => bitwise_left_shift, bitwise_left_shift_scalar;
        BitwiseRightShift, BitwiseRightShiftScalar => bitwise_right_shift, bitwise_right_shift_scalar;
    }
}

impl Tensor {
    fn numeric_unary(&self, op: Unary, name: &'static str) -> Result<Self> {
        let storage = self.storage().numeric_unary(self.layout(), op, name)?;
        Self::from_exact_owned_storage(storage, self.shape().clone())
    }

    fn numeric_pair(&self, other: &Self, op: Pair, name: &'static str) -> Result<Self> {
        if !matches!(op, Pair::Powi) && self.dtype() != other.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: other.dtype(),
            });
        }
        if !self.device().same_device(other.device()) {
            return Err(Error::DeviceMismatch);
        }
        let shape = self.shape().broadcast_shape_binary_op(other.shape())?;
        let expand = |x: &Self| {
            if x.shape() == &shape {
                Ok(x.clone())
            } else {
                x.broadcast_as(&shape)
            }
        };
        let lhs = expand(self)?;
        let rhs = expand(other)?;
        let storage =
            lhs.storage()
                .numeric_pair(lhs.layout(), rhs.storage(), rhs.layout(), op, name)?;
        Self::from_exact_owned_storage(storage, shape)
    }

    fn normalize_probabilities(&self, dim: usize, mask: Option<&Self>, log: bool) -> Result<Self> {
        self.dim(dim)?;
        let mask = if let Some(mask) = mask {
            if !self.device().same_device(mask.device()) {
                return Err(Error::DeviceMismatch);
            }
            if mask.dtype() != DType::U8 {
                return Err(Error::UnexpectedDType {
                    expected: DType::U8,
                    actual: mask.dtype(),
                });
            }
            Some(mask.broadcast_as(self.shape())?)
        } else {
            None
        };
        let storage = self
            .storage()
            .softmax(self.layout(), dim, mask.as_ref(), log)?;
        Self::from_exact_owned_storage(storage, self.shape().clone())
    }

    /// Normalize each lane along `dim`. Infinite maxima share the probability
    /// equally. Any NaN makes the full lane NaN.
    pub fn softmax(&self, dim: usize) -> Result<Self> {
        self.normalize_probabilities(dim, None, false)
    }

    /// Compute log probabilities directly from centered values, including
    /// logits for which the ordinary softmax would underflow.
    pub fn log_softmax(&self, dim: usize) -> Result<Self> {
        self.normalize_probabilities(dim, None, true)
    }

    /// U8 nonzero entries participate. Masked positions are always zero,
    /// including in lanes with no enabled positions or with an active NaN.
    pub fn masked_softmax(&self, mask: &Self, dim: usize) -> Result<Self> {
        self.normalize_probabilities(dim, Some(mask), false)
    }

    /// Scale negative values by `negative_slope`.
    pub fn leaky_relu(&self, negative_slope: f64) -> Result<Self> {
        self.numeric_unary(Unary::LeakyRelu(negative_slope), defs::LeakyRelu.name)
    }

    /// Raise bases to broadcastable integer exponents. Floating bases accept
    /// signed 32-bit powers. Integer products wrap and require nonnegative powers.
    pub fn powi(&self, exponents: &Self) -> Result<Self> {
        self.numeric_pair(exponents, Pair::Powi, defs::Powi.name)
    }
}
