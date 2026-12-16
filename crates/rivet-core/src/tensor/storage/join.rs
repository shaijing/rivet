use crate::{CpuStorage, Error, Shape};
use crate::{Layout, Result, Storage};

impl Storage {
    pub(crate) fn cat(
        inputs: &[(&Self, &Layout)],
        output_shape: &Shape,
        dim: usize,
    ) -> Result<Self> {
        if inputs.is_empty() {
            return Err(Error::EmptyTensorList);
        }
        let cpu_inputs = inputs
            .iter()
            .map(|(storage, layout)| match storage {
                Self::Cpu(storage) => Ok((storage, *layout)),
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self::Cpu(CpuStorage::cat(&cpu_inputs, output_shape, dim)?))
    }

    pub(crate) fn stack_dim0(inputs: &[(&Self, &Layout)], output_shape: &Shape) -> Result<Self> {
        if inputs.is_empty() {
            return Err(Error::EmptyTensorList);
        }
        let cpu_inputs = inputs
            .iter()
            .map(|(storage, layout)| match storage {
                Self::Cpu(storage) => Ok((storage, *layout)),
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self::Cpu(CpuStorage::stack_dim0(
            &cpu_inputs,
            output_shape,
        )?))
    }
}
