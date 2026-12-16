use crate::DType;
use crate::{Layout, Result, Storage};

impl Storage {
    pub(crate) fn matmul(
        lhs: &Self,
        lhs_layout: &Layout,
        rhs: &Self,
        rhs_layout: &Layout,
    ) -> Result<Self> {
        match (lhs, rhs) {
            (Self::Cpu(lhs), Self::Cpu(rhs)) => {
                Ok(Self::Cpu(lhs.matmul(lhs_layout, rhs, rhs_layout)?))
            }
        }
    }

    pub(crate) fn dot(
        lhs: &Self,
        lhs_layout: &Layout,
        rhs: &Self,
        rhs_layout: &Layout,
    ) -> Result<Self> {
        match (lhs, rhs) {
            (Self::Cpu(lhs), Self::Cpu(rhs)) => {
                Ok(Self::Cpu(lhs.dot(lhs_layout, rhs, rhs_layout)?))
            }
        }
    }

    pub(crate) fn norm(storage: &Self, layout: &Layout) -> Result<Self> {
        match storage {
            Self::Cpu(storage) => Ok(Self::Cpu(storage.norm(layout)?)),
        }
    }

    pub(in crate::tensor) fn matmul_requires_f32(&self, depth: usize) -> bool {
        match self {
            Self::Cpu(data) => {
                data.dtype() == DType::BF16
                    || (data.dtype() == DType::F16
                        && depth
                            > crate::backend::native::kernels::matmul::F16_FULL_ACCUMULATION_DEPTH)
            }
        }
    }
}
