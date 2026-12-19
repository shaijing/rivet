use half::{bf16, f16};

use crate::tensor::Tensor;
use crate::tensor::ops::Eager;
use crate::{DType, Error, Layout, Result, Shape, TensorElement};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Basic;
    229: RdivScalar => Tensor::rdiv_scalar, Composite, Fixed(1) -> Tensor [lhs] => preserve jvp(Custom) jet(Recurrence) batch(Elementwise, scalar) param(Left BroadcastDiv) ir(Scalar "rivet.rdiv_scalar") lowering(Decomposition shared(all));
    230: RsubScalar => Tensor::rsub_scalar, Composite, Fixed(1) -> Tensor [lhs] => preserve jvp(Linear) batch(Elementwise, scalar) param(Left BroadcastSub) ir(Scalar "rivet.rsub_scalar") lowering(StableHlo, cpu_all);
    239: PowiScalar => Tensor::powi_scalar, Composite, Fixed(1) -> Tensor [exponent] => preserve jvp(Custom) jet(Recurrence) batch(Elementwise, u32) param(Dynamic) ir(Power "rivet.powi_scalar") lowering(Decomposition, cpu_all);
    289: SqueezeAll => Tensor::squeeze_all, View, Fixed(1) -> Tensor [] => view jvp(Linear) batch(Reshape) ir(Plain "rivet.squeeze_all") lowering(StableHlo, cpu_all);
}

impl Tensor {
    /// Subtract each value from a scalar, with the same wrapping and
    /// broadcast semantics as tensor subtraction.
    pub fn rsub_scalar<T: TensorElement>(&self, lhs: T) -> Result<Self> {
        bind(primitives::RsubScalar, [self], lhs)
    }

    /// Divide a scalar by each tensor element. Integer division rounds
    /// toward zero and rejects a zero denominator.
    pub fn rdiv_scalar<T: TensorElement>(&self, lhs: T) -> Result<Self> {
        bind(primitives::RdivScalar, [self], lhs)
    }

    /// Remove every singleton dimension, retaining the original allocation.
    pub fn squeeze_all(&self) -> Result<Self> {
        bind(primitives::SqueezeAll, [self], ())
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
        bind(primitives::PowiScalar, [self], exponent)
    }
}

impl<T: TensorElement> Eager<[&Tensor; 1], T> for primitives::RsubScalar {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], lhs: T) -> Result<Self::Output> {
        Tensor::full(lhs, (), this.device())?.broadcast_sub(this)
    }
}

impl<T: TensorElement> Eager<[&Tensor; 1], T> for primitives::RdivScalar {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], lhs: T) -> Result<Self::Output> {
        Tensor::full(lhs, (), this.device())?.broadcast_div(this)
    }
}

impl Eager<[&Tensor; 1], ()> for primitives::SqueezeAll {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (): ()) -> Result<Self::Output> {
        if !this.dims().contains(&1) {
            return Ok(this.clone());
        }
        let (dims, strides): (Vec<_>, Vec<_>) = this
            .dims()
            .iter()
            .zip(this.stride()?)
            .filter_map(|(&length, &stride)| (length != 1).then_some((length, stride)))
            .unzip();
        this.with_shared_storage(Layout::new(
            Shape::from(dims),
            strides,
            this.layout()?.start_offset(),
        )?)
    }
}

impl Eager<[&Tensor; 1], u32> for primitives::PowiScalar {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], exponent: u32) -> Result<Self::Output> {
        if exponent == 0 {
            return this.ones_like();
        }
        let mut result = this.clone();
        // The leading bit already contributes the initial factor.
        for bit in (0..exponent.ilog2()).rev() {
            result = result.square()?;
            if exponent & (1 << bit) != 0 {
                result = result.mul(this)?;
            }
        }
        Ok(result)
    }
}
