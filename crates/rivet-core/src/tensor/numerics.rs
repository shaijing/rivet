//! Probability transforms, elementary functions and integer operators.
use super::Tensor;
#[cfg(feature = "autograd")]
use crate::autograd::precision;
#[cfg(feature = "autograd")]
use crate::autograd::{ActivationRule, VjpRule};
use crate::cpu_backend::numerics::{Pair, Unary};
use crate::{DType, Error, Result, Storage, WithDType};

macro_rules! unary {
    ($($name:ident => $op:ident),* $(,)?) => {$(
        #[doc = concat!("Apply `", stringify!($name), "` elementwise, preserving the input dtype.")]
        pub fn $name(&self) -> Result<Self> {
            let output = self.numeric_unary(Unary::$op, stringify!($name))?;
            #[cfg(feature="autograd")]
            let output = output.record_unary(self,crate::autograd::LocalOp::Numeric(Unary::$op),stringify!($name))?;
            Ok(output)
        }
    )*};
}

macro_rules! pair {
    ($($name:ident, $scalar:ident => $op:ident),* $(,)?) => {$(
        #[doc = concat!("Elementwise `", stringify!($name), "` with a broadcastable tensor of the same dtype.")]
        pub fn $name(&self, other: &Self) -> Result<Self> {
            if !matches!(Pair::$op, Pair::Atan2 | Pair::Hypot) {
                check_untracked!(stringify!($name), self, other);
            }
            self.numeric_pair(other, Pair::$op, stringify!($name))
        }

        #[doc = concat!("Apply [`Self::", stringify!($name), "`] with a scalar in the input dtype.")]
        pub fn $scalar<T: WithDType>(&self, value: T) -> Result<Self> {
            if !matches!(Pair::$op, Pair::Atan2 | Pair::Hypot) {
                check_untracked!(stringify!($scalar), self);
            }
            self.$name(&Self::full(value, (), self.device())?)
        }
    )*};
}

impl Tensor {
    fn numeric_unary(&self, op: Unary, name: &'static str) -> Result<Self> {
        #[cfg(feature = "nvidia-cuda")]
        if let Storage::Cuda(storage) = self.storage() {
            let alpha = match op {
                Unary::LeakyRelu(alpha) => alpha,
                Unary::Special(op) => {
                    use crate::Special;
                    let (alpha, beta) = match op {
                        Special::BesselJn(n) | Special::BesselYn(n) => (f64::from(n), 0.),
                        Special::Polygamma(n) => (f64::from(n), 0.),
                        Special::Zeta(s) => (s.value(), 0.),
                        Special::Betainc(params) | Special::BetaDensity(params) => {
                            params.parameters()
                        }
                        _ => (0., 0.),
                    };
                    let result = storage.special(self.layout(), name, alpha, beta)?;
                    return Self::from_exact_owned_storage(
                        Storage::Cuda(result),
                        self.shape().clone(),
                    );
                }
                Unary::BitwiseNot => {
                    return Err(Error::UnsupportedBackendOperation { op: name });
                }
                _ => 0.,
            };
            let output = storage.numeric_unary(self.layout(), name, alpha)?;
            return Self::from_exact_owned_storage(Storage::Cuda(output), self.shape().clone());
        }
        let storage = {
            let values = self.storage().cpu()?;
            Storage::Cpu(values.numeric_unary(self.layout(), op, name)?)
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
        if self.device().is_cuda() && matches!(op, Pair::Powi) {
            if !rhs.dtype().is_int() || !self.dtype().is_float() {
                return Err(Error::UnsupportedDTypeForOp {
                    op: name,
                    dtype: rhs.dtype(),
                });
            }
            let exponent = rhs.to_dtype(DType::F64)?;
            if exponent.elem_count() != 0 {
                for value in [exponent.min_all()?, exponent.max_all()?] {
                    let value = value.cpu()?.to_scalar::<f64>()?;
                    if value < i32::MIN as f64 || value > i32::MAX as f64 {
                        return Err(Error::InvalidIntegerOperand {
                            op: name,
                            value: value as i64,
                            reason: "floating bases require a signed 32-bit exponent",
                        });
                    }
                }
            }
            return lhs
                .to_dtype(DType::F64)?
                .pow(&exponent)?
                .to_dtype(lhs.dtype());
        }
        let storage = match (lhs.storage(), rhs.storage()) {
            (Storage::Cpu(x), Storage::Cpu(y)) => {
                Storage::Cpu(x.numeric_pair(lhs.layout(), y, rhs.layout(), op, name)?)
            }
            #[cfg(feature = "nvidia-cuda")]
            (Storage::Cuda(x), Storage::Cuda(y))
                if matches!(
                    op,
                    Pair::Atan2 | Pair::Hypot | Pair::Remainder | Pair::Fmod | Pair::FloorDivide
                ) =>
            {
                Storage::Cuda(x.numeric_pair(lhs.layout(), y, rhs.layout(), name)?)
            }
            #[cfg(feature = "nvidia-cuda")]
            _ => return Err(Error::UnsupportedBackendOperation { op: name }),
        };
        let output = Self::from_exact_owned_storage(storage, shape)?;
        #[cfg(feature = "autograd")]
        if matches!(op, Pair::Atan2 | Pair::Hypot) {
            return output.record([&lhs, &rhs], || {
                Ok(VjpRule::Arithmetic(
                    crate::autograd::ArithmeticRule::Polar {
                        angle: matches!(op, Pair::Atan2),
                        lhs: lhs.save_value(name)?,
                        rhs: rhs.save_value(name)?,
                    },
                ))
            });
        }
        #[cfg(feature = "autograd")]
        if matches!(op, Pair::Powi) {
            use crate::autograd::ArithmeticRule;
            return output.record([&lhs], || {
                Ok(VjpRule::Arithmetic(ArithmeticRule::Power {
                    base: lhs.save_value("powi")?,
                    exponent: rhs.save_value("powi")?,
                }))
            });
        }
        Ok(output)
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
        #[cfg(feature = "nvidia-cuda")]
        if self.device().is_cuda() {
            let run = || self.cuda_probabilities(dim, mask.as_ref(), log);
            #[cfg(feature = "autograd")]
            return crate::autograd::no_grad(run);
            #[cfg(not(feature = "autograd"))]
            return run();
        }
        let mask = mask
            .as_ref()
            .map(|m| {
                let values = m.storage().cpu()?;
                u8::cpu_storage_as_slice(values).map(|v| (v, m.layout()))
            })
            .transpose()?;
        let storage = {
            let x = self.storage().cpu()?;
            Storage::Cpu(x.softmax(self.layout(), dim, mask, log)?)
        };
        Self::from_exact_owned_storage(storage, self.shape().clone())
    }

    #[cfg(feature = "nvidia-cuda")]
    fn cuda_probabilities(&self, dim: usize, mask: Option<&Self>, log: bool) -> Result<Self> {
        if !self.dtype().is_float() {
            return Err(Error::UnsupportedDTypeForOp {
                op: if log {
                    "log_softmax"
                } else if mask.is_some() {
                    "masked_softmax"
                } else {
                    "softmax"
                },
                dtype: self.dtype(),
            });
        }
        if self.elem_count() == 0 {
            return Self::zeros(self.shape(), self.dtype(), self.device());
        }
        let input = self.to_dtype(DType::F64)?;
        let zero = Self::zeros((), DType::F64, self.device())?;
        let values = if let Some(mask) = mask {
            mask.where_cond(&input, &Self::full(f64::NEG_INFINITY, (), self.device())?)?
        } else {
            input
        };
        let max = values.max_keepdim(dim)?;
        // Equal infinite maxima have zero centered logit. NaNs still
        // propagate through the lane, unless masked out.
        let centered = values
            .eq(&max)?
            .where_cond(&zero, &values.broadcast_sub(&max)?)?;
        let weights = centered.exp()?;
        let weights = if let Some(mask) = mask {
            mask.where_cond(&weights, &zero)?
        } else {
            weights
        };
        let total = weights.sum_keepdim(dim)?;
        let result = if log {
            centered.broadcast_sub(&total.log()?)?
        } else {
            weights.broadcast_div(&total)?
        };
        let result = if let Some(mask) = mask {
            mask.where_cond(&result, &zero)?
        } else {
            result
        };
        result.to_dtype(self.dtype())
    }

    /// Normalize each lane along `dim`. Infinite maxima share the probability
    /// equally. Any NaN makes the full lane NaN.
    pub fn softmax(&self, dim: usize) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if precision::promote(self) {
            return precision::full(self)?.softmax(dim);
        }
        let output = self.normalize_probabilities(dim, None, false)?;
        #[cfg(feature = "autograd")]
        let output =
            output.record_with_output([self], |y| ActivationRule::softmax(self, y, dim))?;
        Ok(output)
    }

    /// Compute log probabilities directly from centered values, including
    /// logits for which the ordinary softmax would underflow.
    pub fn log_softmax(&self, dim: usize) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if precision::promote(self) {
            return precision::full(self)?.log_softmax(dim);
        }
        let output = self.normalize_probabilities(dim, None, true)?;
        #[cfg(feature = "autograd")]
        let output = output.record_with_output([self], |y| {
            Ok(VjpRule::Activation(ActivationRule::LogSoftmax {
                output: y.save_value("log_softmax")?,
                dim,
            }))
        })?;
        Ok(output)
    }

    /// U8 nonzero entries participate. Masked positions are always zero,
    /// including in lanes with no enabled positions or with an active NaN.
    pub fn masked_softmax(&self, mask: &Self, dim: usize) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if precision::promote(self) {
            return precision::full(self)?.masked_softmax(mask, dim);
        }
        check_untracked!("masked_softmax", mask);
        let output = self.normalize_probabilities(dim, Some(mask), false)?;
        #[cfg(feature = "autograd")]
        let output = output.record_with_output([self], |y| {
            Ok(VjpRule::Activation(ActivationRule::MaskedSoftmax {
                output: y.save_value("masked_softmax")?,
                mask: mask.save_value("masked_softmax")?,
                dim,
            }))
        })?;
        Ok(output)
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
        let op = Unary::LeakyRelu(negative_slope);
        let output = self.numeric_unary(op, "leaky_relu")?;
        #[cfg(feature = "autograd")]
        let output =
            output.record_unary(self, crate::autograd::LocalOp::Numeric(op), "leaky_relu")?;
        Ok(output)
    }

    /// Raise bases to broadcastable integer exponents. Floating bases accept
    /// signed 32-bit powers. Integer products wrap and require nonnegative powers.
    pub fn powi(&self, exponents: &Self) -> Result<Self> {
        check_untracked!("powi", exponents);
        self.numeric_pair(exponents, Pair::Powi, "powi")
    }

    pub(crate) fn special(&self, function: crate::Special) -> Result<Self> {
        let op = Unary::Special(function);
        let output = self.numeric_unary(op, function.name())?;
        #[cfg(feature = "autograd")]
        let output =
            output.record_unary(self, crate::autograd::LocalOp::Numeric(op), function.name())?;
        Ok(output)
    }

    unary! {
        sigmoid => Sigmoid,
        sin => Sin, cos => Cos, tan => Tan,
        asin => Asin, acos => Acos, atan => Atan,
        sinh => Sinh, cosh => Cosh, tanh => Tanh,
        asinh => Asinh, acosh => Acosh, atanh => Atanh,
        deg2rad => Deg2Rad, rad2deg => Rad2Deg,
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
