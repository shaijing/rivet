use crate::ReduceOp;
use crate::ops::attributes::{Reduction, Scan};
use crate::{Layout, Result, Storage};

impl Storage {
    pub(in crate::tensor) fn aggregate(
        &self,
        layout: &Layout,
        plan: &Reduction,
    ) -> Result<(Self, Option<Self>)> {
        match self {
            Self::Cpu(data) => {
                let (values, other) = data.aggregate(layout, plan)?;
                Ok((Self::Cpu(values), other.map(Self::Cpu)))
            }
        }
    }

    pub(in crate::tensor) fn scan(
        &self,
        layout: &Layout,
        dim: usize,
        op: Scan,
    ) -> Result<(Self, Option<Self>)> {
        match self {
            Self::Cpu(data) => {
                let (values, other) = data.scan(layout, dim, op)?;
                Ok((Self::Cpu(values), other.map(Self::Cpu)))
            }
        }
    }

    pub(crate) fn cumsum(storage: &Self, layout: &Layout, dim: usize) -> Result<Self> {
        match storage {
            Self::Cpu(storage) => Ok(Self::Cpu(storage.cumsum(layout, dim)?)),
        }
    }

    pub(crate) fn log_sum_exp(storage: &Self, layout: &Layout, dim: usize) -> Result<Self> {
        match storage {
            Self::Cpu(storage) => Ok(Self::Cpu(storage.log_sum_exp(layout, dim)?)),
        }
    }

    pub(crate) fn reduce_dim(
        storage: &Self,
        layout: &Layout,
        dim: usize,
        keepdim: bool,
        op: ReduceOp,
    ) -> Result<Self> {
        match storage {
            Self::Cpu(storage) => Ok(Self::Cpu(storage.reduce_dim(layout, dim, keepdim, op)?)),
        }
    }

    pub(crate) fn reduce_all(storage: &Self, layout: &Layout, op: ReduceOp) -> Result<Self> {
        match storage {
            Self::Cpu(storage) => Ok(Self::Cpu(storage.reduce_all(layout, op)?)),
        }
    }

    pub(crate) fn mean_dim(
        storage: &Self,
        layout: &Layout,
        dim: usize,
        keepdim: bool,
    ) -> Result<Self> {
        match storage {
            Self::Cpu(storage) => Ok(Self::Cpu(storage.mean_dim(layout, dim, keepdim)?)),
        }
    }

    pub(crate) fn mean_all(storage: &Self, layout: &Layout) -> Result<Self> {
        match storage {
            Self::Cpu(storage) => Ok(Self::Cpu(storage.mean_all(layout)?)),
        }
    }

    pub(crate) fn var_dim(
        storage: &Self,
        layout: &Layout,
        dim: usize,
        keepdim: bool,
    ) -> Result<Self> {
        match storage {
            Self::Cpu(storage) => Ok(Self::Cpu(storage.var_dim(layout, dim, keepdim)?)),
        }
    }
}
