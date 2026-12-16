//! Probability transforms, elementary functions and integer operators.
use crate::tensor::Tensor;
use crate::{OpId, OpParams, Result, TensorElement};

macro_rules! numeric_ops {
    (
        unary { $($u:ident => $name:ident;)+ }
        pair { $($p:ident, $ps:ident => $pair:ident, $scalar:ident;)+ }
    ) => {
        super::define_ops! { Numerics;
            Softmax => Tensor::softmax, Kernel, Fixed(1) -> Tensor [dim] => preserve, Planned;
            LogSoftmax => Tensor::log_softmax, Kernel, Fixed(1) -> Tensor [dim] => preserve, Planned;
            MaskedSoftmax => Tensor::masked_softmax, Kernel, Fixed(2) -> Tensor [dim] => special, Planned;
            LeakyRelu => Tensor::leaky_relu, Kernel, Fixed(1) -> Tensor [negative_slope] => preserve, Native;
            Powi => Tensor::powi, Kernel, Fixed(2) -> Tensor [] => special, Planned;
            $($u => Tensor::$name, Kernel, Fixed(1) -> Tensor [] => preserve, Native;)+
            $($p => Tensor::$pair, Kernel, Fixed(2) -> Tensor [] => broadcast, Native;
              $ps => Tensor::$scalar, Composite, Fixed(1) -> Tensor [value] => preserve, scalar;)+
        }

        #[derive(Clone, Copy)]
        pub(crate) enum Unary { LeakyRelu(f64), $($u,)+ }
        impl Unary {
            pub(crate) fn from_id(id:OpId)->Option<Self>{
                match id { $(OpId::$u=>Some(Self::$u),)+ _=>None }
            }
        }

        #[derive(Clone, Copy,Debug,PartialEq,Eq)]
        pub(crate) enum Pair { Powi, $($p,)+ }

        impl Tensor {
            $(
                /// Apply the operation elementwise, preserving the input dtype.
                pub fn $name(&self) -> Result<Self> {
                    Self::apply_tensor(OpId::$u,&[self])
                }
            )+
            $(
                /// Apply the operation with a broadcastable tensor of the same dtype.
                pub fn $pair(&self, other: &Self) -> Result<Self> {
                    Self::apply_tensor(OpId::$p,&[self,other])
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
    /// Normalize each lane along `dim`. Infinite maxima share the probability
    /// equally. Any NaN makes the full lane NaN.
    pub fn softmax(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(OpId::Softmax, &[self], &OpParams::Dim(dim as isize))
    }

    /// Compute log probabilities directly from centered values, including
    /// logits for which the ordinary softmax would underflow.
    pub fn log_softmax(&self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(OpId::LogSoftmax, &[self], &OpParams::Dim(dim as isize))
    }

    /// U8 nonzero entries participate. Masked positions are always zero,
    /// including in lanes with no enabled positions or with an active NaN.
    pub fn masked_softmax(&self, mask: &Self, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        Self::apply_one(
            OpId::MaskedSoftmax,
            &[self, mask],
            &OpParams::Dim(dim as isize),
        )
    }

    /// Scale negative values by `negative_slope`.
    pub fn leaky_relu(&self, negative_slope: f64) -> Result<Self> {
        Self::apply_one(
            OpId::LeakyRelu,
            &[self],
            &OpParams::NegativeSlope(negative_slope),
        )
    }

    /// Raise bases to broadcastable integer exponents. Floating bases accept
    /// signed 32-bit powers. Integer products wrap and require nonnegative powers.
    pub fn powi(&self, exponents: &Self) -> Result<Self> {
        Self::apply_one(OpId::Powi, &[self, exponents], &OpParams::None)
    }
}
