use crate::backend::native::kernels::padding::pad_constant;
use crate::{Layout, Result, Storage};
use crate::{Shape, TensorElement};

impl Storage {
    pub(crate) fn pad(
        &self,
        layout: &Layout,
        shape: &Shape,
        widths: &[(usize, usize)],
        mode: crate::PadMode,
    ) -> Result<Self> {
        match self {
            Self::Cpu(storage) => Ok(Self::Cpu(
                storage.pad_boundary(layout, shape, widths, mode)?,
            )),
        }
    }

    pub(crate) fn pad_constant<T: TensorElement>(
        &self,
        layout: &Layout,
        shape: &Shape,
        widths: &[(usize, usize)],
        value: T,
    ) -> Result<Self> {
        match self {
            Self::Cpu(storage) => Ok(Self::Cpu(pad_constant(
                T::cpu_storage_as_slice(storage)?,
                layout,
                shape,
                widths,
                value,
            )?)),
        }
    }
}
