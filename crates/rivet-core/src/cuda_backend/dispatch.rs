//! Select eager CUDA entry points by the same canonical names as CPU ops.
use super::CudaStorage;
use super::storage::scalar_value;
use crate::{
    BackendOp, DType, Error, Layout, Result, WithDType,
    backend::BackendStorage,
    ops::{BinaryOp, ElementwiseOp, UnaryOp},
};

impl CudaStorage {
    pub(crate) fn binary(
        &self,
        lhs: &Layout,
        rhs: &Self,
        rhs_layout: &Layout,
        op: BinaryOp,
    ) -> Result<Self> {
        self.eval(
            lhs,
            Some((rhs, rhs_layout)),
            BackendOp::from(op).name(),
            0.,
            0.,
        )
    }

    pub(crate) fn scalar<T: WithDType>(
        &self,
        layout: &Layout,
        value: T,
        op: BinaryOp,
    ) -> Result<Self> {
        let kernel = match op {
            BinaryOp::Add => BackendOp::AddScalar.name(),
            BinaryOp::Sub => BackendOp::SubScalar.name(),
            BinaryOp::Mul => BackendOp::MulScalar.name(),
            BinaryOp::Div => BackendOp::DivScalar.name(),
            BinaryOp::Minimum => "minimum_scalar",
            BinaryOp::Maximum => "maximum_scalar",
        };
        self.eval(layout, None, kernel, scalar_value(value)?, 0.)
    }

    pub(crate) fn affine(&self, layout: &Layout, mul: f64, add: f64) -> Result<Self> {
        self.eval(layout, None, BackendOp::Affine.name(), mul, add)
    }

    pub(crate) fn unary(&self, layout: &Layout, op: UnaryOp) -> Result<Self> {
        self.eval(layout, None, BackendOp::from(op).name(), 0., 0.)
    }

    pub(crate) fn special(
        &self,
        layout: &Layout,
        name: &'static str,
        alpha: f64,
        beta: f64,
    ) -> Result<Self> {
        self.eval(layout, None, name, alpha, beta)
    }

    pub(crate) fn numeric_pair(
        &self,
        layout: &Layout,
        rhs: &Self,
        other: &Layout,
        name: &'static str,
    ) -> Result<Self> {
        self.eval(layout, Some((rhs, other)), name, 0., 0.)
    }

    pub(crate) fn numeric_unary(
        &self,
        layout: &Layout,
        name: &'static str,
        alpha: f64,
    ) -> Result<Self> {
        self.eval(layout, None, name, alpha, 0.)
    }

    pub(crate) fn elementwise(&self, layout: &Layout, op: ElementwiseOp) -> Result<Self> {
        let ElementwiseOp::RoundTo(decimals) = op else {
            return self.eval(layout, None, op.name(), 0., 0.);
        };
        // Match the CPU scale's precision and reject i32::MIN before taking abs().
        let scale = match self.dtype() {
            DType::F32 if decimals.unsigned_abs() <= f32::MAX_10_EXP as u32 => {
                f64::from(10f32.powi(decimals.abs()))
            }
            DType::F64 if decimals.unsigned_abs() <= f64::MAX_10_EXP as u32 => {
                10f64.powi(decimals.abs())
            }
            dtype => return Err(Error::InvalidDecimals { decimals, dtype }),
        };
        self.eval(layout, None, op.name(), scale, f64::from(decimals))
    }
}
