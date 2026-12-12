//! Probability transforms, elementary functions and integer operators.
use super::Tensor;
#[cfg(feature = "autograd")]
use crate::autograd::{ActivationRule, VjpRule};
use crate::cpu_backend::numerics::{Pair, Unary};
use crate::{DType, Error, Result, Storage, WithDType};

macro_rules! unary {
    ($($name:ident => $op:ident),* $(,)?) => {$(
        #[doc = concat!("Apply `", stringify!($name), "` elementwise, preserving the input dtype.")]
        pub fn $name(&self) -> Result<Self> {
            check_untracked!(stringify!($name), self);
            self.numeric_unary(Unary::$op, stringify!($name))
        }
    )*};
}

macro_rules! pair {
    ($($name:ident, $scalar:ident => $op:ident),* $(,)?) => {$(
        #[doc = concat!("Elementwise `", stringify!($name), "` with a broadcastable tensor of the same dtype.")]
        pub fn $name(&self, other: &Self) -> Result<Self> {
            check_untracked!(stringify!($name), self, other);
            self.numeric_pair(other, Pair::$op, stringify!($name))
        }

        #[doc = concat!("Apply [`Self::", stringify!($name), "`] with a scalar in the input dtype.")]
        pub fn $scalar<T: WithDType>(&self, value: T) -> Result<Self> {
            check_untracked!(stringify!($scalar), self);
            self.$name(&Self::full(value, (), self.device())?)
        }
    )*};
}

impl Tensor {
    fn numeric_unary(&self, op: Unary, name: &'static str) -> Result<Self> {
        let storage = match self.storage() {
            Storage::Cpu(values) => Storage::Cpu(values.numeric_unary(self.layout(), op, name)?),
        };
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
        let storage = match (lhs.storage(), rhs.storage()) {
            (Storage::Cpu(x), Storage::Cpu(y)) => {
                Storage::Cpu(x.numeric_pair(lhs.layout(), y, rhs.layout(), op, name)?)
            }
        };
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
        let mask = mask
            .as_ref()
            .map(|m| match m.storage() {
                Storage::Cpu(values) => u8::cpu_storage_as_slice(values).map(|v| (v, m.layout())),
            })
            .transpose()?;
        let storage = match self.storage() {
            Storage::Cpu(x) => Storage::Cpu(x.softmax(self.layout(), dim, mask, log)?),
        };
        Self::from_exact_owned_storage(storage, self.shape().clone())
    }

    /// Normalize each lane along `dim`. Infinite maxima share the probability
    /// equally. Any NaN makes the full lane NaN.
    pub fn softmax(&self, dim: usize) -> Result<Self> {
        let output = self.normalize_probabilities(dim, None, false)?;
        #[cfg(feature = "autograd")]
        let output = output.record_with_output([self], |out| {
            Ok(VjpRule::Activation(ActivationRule::Softmax {
                output: out.save_value("softmax")?,
                dim,
            }))
        })?;
        Ok(output)
    }

    /// Compute log probabilities directly from centered values, including
    /// logits for which the ordinary softmax would underflow.
    pub fn log_softmax(&self, dim: usize) -> Result<Self> {
        check_untracked!("log_softmax", self);
        self.normalize_probabilities(dim, None, true)
    }

    /// U8 nonzero entries participate. Masked positions are always zero,
    /// including in lanes with no enabled positions or with an active NaN.
    pub fn masked_softmax(&self, mask: &Self, dim: usize) -> Result<Self> {
        check_untracked!("masked_softmax", self, mask);
        self.normalize_probabilities(dim, Some(mask), false)
    }

    /// Rectify negative values. The derivative at zero is zero.
    pub fn relu(&self) -> Result<Self> {
        let output = self.numeric_unary(Unary::Relu, "relu")?;
        #[cfg(feature = "autograd")]
        let output = output.record_with_output([self], |out| {
            Ok(VjpRule::Activation(ActivationRule::Relu(
                out.save_value("relu")?,
            )))
        })?;
        Ok(output)
    }

    /// Scale negative values by `negative_slope`.
    pub fn leaky_relu(&self, negative_slope: f64) -> Result<Self> {
        check_untracked!("leaky_relu", self);
        self.numeric_unary(Unary::LeakyRelu(negative_slope), "leaky_relu")
    }

    /// Raise bases to broadcastable integer exponents. Floating bases accept
    /// signed 32-bit powers. Integer products wrap and require nonnegative powers.
    pub fn powi(&self, exponents: &Self) -> Result<Self> {
        check_untracked!("powi", self, exponents);
        self.numeric_pair(exponents, Pair::Powi, "powi")
    }

    unary! {
        sigmoid => Sigmoid,
        sin => Sin, cos => Cos, tan => Tan,
        asin => Asin, acos => Acos, atan => Atan,
        sinh => Sinh, cosh => Cosh, tanh => Tanh,
        asinh => Asinh, acosh => Acosh, atanh => Atanh,
        erf => Erf, deg2rad => Deg2Rad, rad2deg => Rad2Deg,
        silu => Silu, gelu => Gelu, gelu_erf => GeluErf,
        softplus => Softplus, bitwise_not => BitwiseNot,
    }

    pair! {
        atan2, atan2_scalar => Atan2,
        hypot, hypot_scalar => Hypot,
        remainder, remainder_scalar => Remainder,
        fmod, fmod_scalar => Fmod,
        floor_divide, floor_divide_scalar => FloorDivide,
        bitwise_and, bitwise_and_scalar => And,
        bitwise_or, bitwise_or_scalar => Or,
        bitwise_xor, bitwise_xor_scalar => Xor,
        bitwise_left_shift, bitwise_left_shift_scalar => LeftShift,
        bitwise_right_shift, bitwise_right_shift_scalar => RightShift,
    }
}
