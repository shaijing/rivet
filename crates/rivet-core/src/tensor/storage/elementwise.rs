use crate::{BinaryOp, CmpOp, CpuStorage, TensorElement, UnaryOp};
use crate::{Layout, Result, Storage};

impl Storage {
    pub(crate) fn binary(
        lhs: &Self,
        lhs_layout: &Layout,
        rhs: &Self,
        rhs_layout: &Layout,
        op: BinaryOp,
    ) -> Result<Self> {
        match (lhs, rhs) {
            (Self::Cpu(lhs), Self::Cpu(rhs)) => {
                Ok(Self::Cpu(lhs.binary(lhs_layout, rhs, rhs_layout, op)?))
            }
        }
    }

    pub(crate) fn binary_scalar<T: TensorElement>(
        storage: &Self,
        layout: &Layout,
        scalar: T,
        op: BinaryOp,
    ) -> Result<Self> {
        match storage {
            Self::Cpu(storage) => Ok(Self::Cpu(storage.binary_scalar(layout, scalar, op)?)),
        }
    }

    pub(crate) fn affine(storage: &Self, layout: &Layout, mul: f64, add: f64) -> Result<Self> {
        match storage {
            Self::Cpu(storage) => Ok(Self::Cpu(storage.affine(layout, mul, add)?)),
        }
    }

    pub(crate) fn elu(storage: &Self, layout: &Layout, alpha: f64) -> Result<Self> {
        match storage {
            Self::Cpu(storage) => Ok(Self::Cpu(storage.elu(layout, alpha)?)),
        }
    }

    pub(crate) fn powf(storage: &Self, layout: &Layout, exponent: f64) -> Result<Self> {
        match storage {
            Self::Cpu(storage) => Ok(Self::Cpu(storage.powf(layout, exponent)?)),
        }
    }

    pub(crate) fn pow(
        lhs: &Self,
        lhs_layout: &Layout,
        rhs: &Self,
        rhs_layout: &Layout,
    ) -> Result<Self> {
        match (lhs, rhs) {
            (Self::Cpu(lhs), Self::Cpu(rhs)) => {
                Ok(Self::Cpu(lhs.pow(lhs_layout, rhs, rhs_layout)?))
            }
        }
    }

    pub(crate) fn elementwise(
        &self,
        layout: &Layout,
        op: crate::tensor::ops::ElementwiseOp,
    ) -> Result<Self> {
        match self {
            Self::Cpu(storage) => Ok(Self::Cpu(storage.elementwise(layout, op)?)),
        }
    }

    pub(crate) fn unary(storage: &Self, layout: &Layout, op: UnaryOp) -> Result<Self> {
        match storage {
            Self::Cpu(storage) => Ok(Self::Cpu(storage.unary(layout, op)?)),
        }
    }

    pub(crate) fn cmp(
        lhs: &Self,
        lhs_layout: &Layout,
        rhs: &Self,
        rhs_layout: &Layout,
        op: CmpOp,
    ) -> Result<Self> {
        match (lhs, rhs) {
            (Self::Cpu(lhs), Self::Cpu(rhs)) => {
                Ok(Self::Cpu(lhs.cmp(lhs_layout, rhs, rhs_layout, op)?))
            }
        }
    }

    pub(crate) fn cmp_scalar<T: TensorElement>(
        storage: &Self,
        layout: &Layout,
        scalar: T,
        op: CmpOp,
    ) -> Result<Self> {
        match storage {
            Self::Cpu(storage) => Ok(Self::Cpu(storage.cmp_scalar(layout, scalar, op)?)),
        }
    }

    pub(crate) fn where_cond(
        condition: &Self,
        condition_layout: &Layout,
        on_true: &Self,
        true_layout: &Layout,
        on_false: &Self,
        false_layout: &Layout,
    ) -> Result<Self> {
        match (condition, on_true, on_false) {
            (Self::Cpu(condition), Self::Cpu(on_true), Self::Cpu(on_false)) => {
                Ok(Self::Cpu(CpuStorage::where_cond(
                    condition,
                    condition_layout,
                    on_true,
                    true_layout,
                    on_false,
                    false_layout,
                )?))
            }
        }
    }
}
