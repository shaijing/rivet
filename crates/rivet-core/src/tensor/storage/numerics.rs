use crate::ops::attributes::{Pair, Unary};
use crate::{Layout, Result, Storage, Tensor};

impl Storage {
    pub(in crate::tensor) fn numeric_unary(
        &self,
        layout: &Layout,
        op: Unary,
        name: &'static str,
    ) -> Result<Self> {
        match self {
            Self::Cpu(data) => data.numeric_unary(layout, op, name).map(Self::Cpu),
        }
    }

    pub(in crate::tensor) fn numeric_pair(
        &self,
        layout: &Layout,
        rhs: &Self,
        right: &Layout,
        op: Pair,
        name: &'static str,
    ) -> Result<Self> {
        match (self, rhs) {
            (Self::Cpu(x), Self::Cpu(y)) => {
                x.numeric_pair(layout, y, right, op, name).map(Self::Cpu)
            }
        }
    }

    pub(in crate::tensor) fn softmax(
        &self,
        layout: &Layout,
        dim: usize,
        mask: Option<&Tensor>,
        log: bool,
    ) -> Result<Self> {
        let mask = mask
            .map(|m| m.storage().as_slice::<u8>().map(|v| (v, m.layout())))
            .transpose()?;
        match self {
            Self::Cpu(data) => data.softmax(layout, dim, mask, log).map(Self::Cpu),
        }
    }
}
