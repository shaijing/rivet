use crate::tensor::Tensor;
use crate::{DType, Error, Layout, Result, Shape, TensorElement};
use half::{bf16, f16};

crate::tensor::ops::define_ops! { Basic;
    229: RdivScalar => Tensor::rdiv_scalar, Composite, Fixed(1) -> Tensor [lhs] => preserve, scalar;
    230: RsubScalar => Tensor::rsub_scalar, Composite, Fixed(1) -> Tensor [lhs] => preserve, scalar;
    239: PowiScalar => Tensor::powi_scalar, Composite, Fixed(1) -> Tensor [exponent] => preserve, power;
    289: SqueezeAll => Tensor::squeeze_all, View, Fixed(1) -> Tensor [] => view, unary;
}

impl Tensor {
    /// Subtract each value from a scalar, with the same wrapping and
    /// broadcast semantics as tensor subtraction.
    pub fn rsub_scalar<T: TensorElement>(&self, lhs: T) -> Result<Self> {
        let _scope = defs::RsubScalar.enter();
        Self::full(lhs, (), self.device())?.broadcast_sub(self)
    }

    /// Divide a scalar by each tensor element. Integer division rounds
    /// toward zero and rejects a zero denominator.
    pub fn rdiv_scalar<T: TensorElement>(&self, lhs: T) -> Result<Self> {
        let _scope = defs::RdivScalar.enter();
        Self::full(lhs, (), self.device())?.broadcast_div(self)
    }

    /// Remove every singleton dimension, retaining the original allocation.
    pub fn squeeze_all(&self) -> Result<Self> {
        let _scope = defs::SqueezeAll.enter();
        if !self.dims().contains(&1) {
            return Ok(self.clone());
        }
        let (dims, strides): (Vec<_>, Vec<_>) = self
            .dims()
            .iter()
            .zip(self.stride())
            .filter_map(|(&length, &stride)| (length != 1).then_some((length, stride)))
            .unzip();
        self.with_shared_storage(Layout::new(
            Shape::from(dims),
            strides,
            self.layout().start_offset(),
        )?)
    }

    /// Truth of a rank-zero numeric tensor. Higher ranks require an explicit
    /// reduction, even when they happen to contain exactly one element.
    pub fn to_bool(&self) -> Result<bool> {
        if self.rank() != 0 {
            return Err(Error::InvalidRank {
                expected: 0,
                actual: self.rank(),
            });
        }
        Ok(match self.dtype() {
            DType::U8 => self.to_scalar::<u8>()? != 0,
            DType::U32 => self.to_scalar::<u32>()? != 0,
            DType::I16 => self.to_scalar::<i16>()? != 0,
            DType::I32 => self.to_scalar::<i32>()? != 0,
            DType::I64 => self.to_scalar::<i64>()? != 0,
            DType::F16 => self.to_scalar::<f16>()? != f16::ZERO,
            DType::BF16 => self.to_scalar::<bf16>()? != bf16::ZERO,
            DType::F32 => self.to_scalar::<f32>()? != 0.0,
            DType::F64 => self.to_scalar::<f64>()? != 0.0,
        })
    }

    /// Nonnegative integer powers by squaring. Multiplication uses the
    /// tensor dtype, including its integer wrapping and half rounding.
    pub fn powi_scalar(&self, exponent: u32) -> Result<Self> {
        let _scope = defs::PowiScalar.enter();
        if exponent == 0 {
            return self.ones_like();
        }
        let mut result = self.clone();
        // The leading bit already contributes the initial factor.
        for bit in (0..exponent.ilog2()).rev() {
            result = result.square()?;
            if exponent & (1 << bit) != 0 {
                result = result.mul(self)?;
            }
        }
        Ok(result)
    }
}
