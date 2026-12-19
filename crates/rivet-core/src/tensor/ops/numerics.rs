//! Probability transforms, elementary functions and integer operators.
use crate::tensor::Tensor;
use crate::{Result, TensorElement};

macro_rules! numeric_ops {
    (
        unary { $($u_id:literal: $u:ident => $name:ident $uw:literal jvp($strategy:ident) $(jet($jet:ident))? lowering($ul:ident $(, $ucpu:ident)? $(shared($utypes:ident))?);)+ }
        pair { $($p_id:literal: $p:ident, $ps_id:literal: $ps:ident => $pair:ident, $scalar:ident $pw:literal $sw:literal jvp($pair_rule:ident) $(jet($pair_jet:ident))? lowering($pl:ident $(kernel($adapter:ident))? $(, $pcpu:ident)? $(shared($ptypes:ident))?);)+ }
    ) => {
        super::define_ops! { Numerics;
            /// Normalize each lane along `dim`. Infinite maxima share the probability
            /// equally. Any NaN makes the full lane NaN.
            141: Softmax => Tensor::softmax, Kernel, Fixed(1) -> Tensor [dim] => preserve, Typed(Axis), auto jvp(Custom) jet(Recurrence) ir(Axis "rivet.softmax") lowering(Decomposition shared(float));
            /// Compute log probabilities directly from centered values, including
            /// logits for which the ordinary softmax would underflow.
            142: LogSoftmax => Tensor::log_softmax, Kernel, Fixed(1) -> Tensor [dim] => preserve, Typed(Axis), auto jvp(Custom) jet(Recurrence) ir(Axis "rivet.log_softmax") lowering(Decomposition shared(float));
            /// U8 nonzero entries participate. Masked positions are always zero,
            /// including in lanes with no enabled positions or with an active NaN.
            143: MaskedSoftmax => Tensor::masked_softmax, Kernel, Fixed(2) -> Tensor [dim] => special, Typed(Axis), auto jvp(Custom) jet(Recurrence) ir(Axis "rivet.masked_softmax") lowering(Decomposition shared(float));
            165: LeakyRelu => Tensor::leaky_relu, Kernel, Fixed(1) -> Tensor [negative_slope] => preserve, Typed(Point) jvp(Custom) jet(Linear) ir(Float "rivet.leaky_relu") lowering(Decomposition shared(float));
            /// Raise bases to broadcastable integer exponents. Floating bases accept
            /// signed 32-bit powers. Integer products wrap and require nonnegative powers.
            126: Powi => Tensor::powi, Kernel, Fixed(2) -> Tensor [] => special, Typed(Point), auto jvp(Custom) jet(Recurrence) ir(Plain "rivet.powi") lowering(Precise kernel(Power) shared(float));
            $(
                /// Apply the operation elementwise, preserving the input dtype.
                $u_id: $u => Tensor::$name, Kernel, Fixed(1) -> Tensor [] => preserve, Typed(Point), auto jvp($strategy) $(jet($jet))? ir(Plain $uw) lowering($ul $(, $ucpu)? $(shared($utypes))?);
            )+
            $(
              /// Apply the operation with a broadcastable tensor of the same dtype.
              $p_id: $p => Tensor::$pair, Kernel, Fixed(2) -> Tensor [] => broadcast, Typed(Point), auto jvp($pair_rule) $(jet($pair_jet))? ir(Plain $pw) lowering($pl $(kernel($adapter))? $(, $pcpu)? $(shared($ptypes))?);
              $ps_id: $ps => Tensor::$scalar, Composite, Fixed(1) -> Tensor [value] => preserve, NoKernel jvp(Composite) ir(Scalar $sw) lowering($pl $(kernel($adapter))? $(, $pcpu)? $(shared($ptypes))?);)+
        }

        #[derive(Clone, Copy)]
        pub(crate) enum Unary { LeakyRelu(f64), $($u,)+ }
        #[derive(Clone, Copy,Debug,PartialEq,Eq)]
        pub(crate) enum Pair { Powi, $($p,)+ }

        impl Tensor {
            $(
                #[doc = concat!("Apply [`Self::", stringify!($pair), "`] with a scalar in the input dtype.")]
                pub fn $scalar<T: TensorElement>(&self, value: T) -> Result<Self> {
                    $crate::bind($crate::primitives::$ps, [self], value)
                }
            )+
        }
        $(
            impl<T: TensorElement> $crate::tensor::ops::Eager<[&Tensor; 1], T> for $crate::primitives::$ps {
                type Output = Tensor;

                #[inline]
                fn eager(self, [x]: [&Tensor; 1], value: T) -> Result<Self::Output> {
                    x.$pair(&Tensor::full(value, (), x.device())?)
                }
            }
        )+
    };
}

numeric_ops! {
    unary {
        144: Sigmoid => sigmoid "rivet.sigmoid" jvp(Custom) jet(Recurrence) lowering(StableHlo shared(float));
        145: Sin => sin "rivet.sin" jvp(Custom) jet(Recurrence) lowering(StableHlo shared(float));
        146: Cos => cos "rivet.cos" jvp(Custom) jet(Recurrence) lowering(StableHlo shared(float));
        147: Tan => tan "rivet.tan" jvp(Custom) jet(Recurrence) lowering(StableHlo shared(float));
        148: Asin => asin "rivet.asin" jvp(Custom) jet(Recurrence) lowering(Decomposition shared(float));
        149: Acos => acos "rivet.acos" jvp(Custom) jet(Recurrence) lowering(Decomposition shared(float));
        150: Atan => atan "rivet.atan" jvp(Custom) jet(Recurrence) lowering(Decomposition shared(float));
        152: Sinh => sinh "rivet.sinh" jvp(Custom) jet(Recurrence) lowering(Decomposition shared(float));
        153: Cosh => cosh "rivet.cosh" jvp(Custom) jet(Recurrence) lowering(Decomposition shared(float));
        154: Tanh => tanh "rivet.tanh" jvp(Custom) jet(Recurrence) lowering(StableHlo shared(float));
        155: Asinh => asinh "rivet.asinh" jvp(Custom) jet(Recurrence) lowering(Decomposition shared(float));
        156: Acosh => acosh "rivet.acosh" jvp(Custom) jet(Recurrence) lowering(Decomposition shared(float));
        157: Atanh => atanh "rivet.atanh" jvp(Custom) jet(Recurrence) lowering(Decomposition shared(float));
        159: Erf => erf "rivet.erf" jvp(Custom) jet(Recurrence) lowering(Decomposition shared(float));
        160: Deg2Rad => deg2rad "rivet.deg2rad" jvp(Custom) jet(Linear) lowering(Decomposition shared(float));
        161: Rad2Deg => rad2deg "rivet.rad2deg" jvp(Custom) jet(Linear) lowering(Decomposition shared(float));
        122: Relu => relu "rivet.relu" jvp(Custom) jet(Linear) lowering(Decomposition, cpu shared(float));
        162: Silu => silu "rivet.silu" jvp(Custom) jet(Recurrence) lowering(Decomposition shared(float));
        163: Gelu => gelu "rivet.gelu" jvp(Custom) jet(Recurrence) lowering(Decomposition shared(float));
        164: GeluErf => gelu_erf "rivet.gelu_erf" jvp(Custom) jet(Recurrence) lowering(Decomposition shared(float));
        166: Softplus => softplus "rivet.softplus" jvp(Custom) jet(Recurrence) lowering(Decomposition shared(float));
        133: BitwiseNot => bitwise_not "rivet.bitwise_not" jvp(Zero) lowering(StableHlo shared(integer));
    }
    pair {
        151: Atan2, 317: Atan2Scalar => atan2, atan2_scalar "rivet.atan2" "rivet.atan2_scalar" jvp(Custom) jet(Recurrence) lowering(StableHlo shared(float));
        158: Hypot, 318: HypotScalar => hypot, hypot_scalar "rivet.hypot" "rivet.hypot_scalar" jvp(Custom) jet(Recurrence) lowering(Decomposition shared(float));
        123: Remainder, 240: RemainderScalar => remainder, remainder_scalar "rivet.remainder" "rivet.remainder_scalar" jvp(Custom) jet(Linear) lowering(IntegerHostDecomposition kernel(Division) shared(float));
        124: Fmod, 241: FmodScalar => fmod, fmod_scalar "rivet.fmod" "rivet.fmod_scalar" jvp(Custom) jet(Linear) lowering(IntegerHost kernel(Division) shared(float));
        125: FloorDivide, 242: FloorDivideScalar => floor_divide, floor_divide_scalar "rivet.floor_divide" "rivet.floor_divide_scalar" jvp(Zero) lowering(IntegerHostDecomposition kernel(Division) shared(float));
        130: BitwiseAnd, 322: BitwiseAndScalar => bitwise_and, bitwise_and_scalar "rivet.bitwise_and" "rivet.bitwise_and_scalar" jvp(Zero) lowering(StableHlo shared(integer));
        131: BitwiseOr, 323: BitwiseOrScalar => bitwise_or, bitwise_or_scalar "rivet.bitwise_or" "rivet.bitwise_or_scalar" jvp(Zero) lowering(StableHlo shared(integer));
        132: BitwiseXor, 324: BitwiseXorScalar => bitwise_xor, bitwise_xor_scalar "rivet.bitwise_xor" "rivet.bitwise_xor_scalar" jvp(Zero) lowering(StableHlo shared(integer));
        134: BitwiseLeftShift, 325: BitwiseLeftShiftScalar => bitwise_left_shift, bitwise_left_shift_scalar "rivet.bitwise_left_shift" "rivet.bitwise_left_shift_scalar" jvp(Zero) lowering(StableHlo shared(integer));
        135: BitwiseRightShift, 326: BitwiseRightShiftScalar => bitwise_right_shift, bitwise_right_shift_scalar "rivet.bitwise_right_shift" "rivet.bitwise_right_shift_scalar" jvp(Zero) lowering(StableHlo shared(integer));
    }
}

impl Tensor {
    /// Scale negative values by `negative_slope`.
    pub fn leaky_relu(&self, negative_slope: f64) -> Result<Self> {
        crate::bind(crate::primitives::LeakyRelu, [self], negative_slope)
    }
}

impl crate::tensor::ops::Eager<[&crate::Tensor; 1], f64> for crate::primitives::LeakyRelu {
    type Output = crate::Tensor;

    #[inline]
    fn eager(
        self,
        [this]: [&crate::Tensor; 1],
        negative_slope: f64,
    ) -> crate::Result<Self::Output> {
        crate::tensor::ops::typed::execute::<markers::LeakyRelu>([this], negative_slope)
    }
}
