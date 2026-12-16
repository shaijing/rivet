use crate::ops::attributes::{Order, Outputs};
use crate::{Layout, Result, Storage};

impl Storage {
    pub(in crate::tensor) fn order(
        &self,
        layout: &Layout,
        dim: usize,
        op: Order,
        outputs: Outputs,
        count: usize,
    ) -> Result<(Self, Option<Self>)> {
        match self {
            Self::Cpu(data) => {
                let (values, other) = data.order(layout, dim, op, outputs, count)?;
                Ok((Self::Cpu(values), other.map(Self::Cpu)))
            }
        }
    }

    pub(crate) fn arg_sort_last_dim(
        storage: &Self,
        layout: &Layout,
        descending: bool,
    ) -> Result<Self> {
        match storage {
            Self::Cpu(storage) => Ok(Self::Cpu(storage.arg_sort_last_dim(layout, descending)?)),
        }
    }
}
