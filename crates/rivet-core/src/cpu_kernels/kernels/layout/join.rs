//! Cat and stack share the same copy plan after output shape inference.
use crate::cpu_kernels::AlignedBufferBuilder;
use crate::cpu_kernels::AppendLayout;
use crate::cpu_kernels::adapter::{native_input, native_output};
use crate::tensor::ValidatedValues;
use crate::{Error, HostStorage, LayoutRef, Result, Shape, Tensor};

cpu_kernels! { KERNELS;
    ALL => [Cat: Join(join), Stack: Join(join)],
}

fn join(inputs: &[&Tensor], shape: Shape, axis: usize) -> Result<Tensor> {
    let first = native_input(inputs[0])?;
    let operands = inputs.iter().map(|x| native_input(x));
    let output = first.storage.join(operands, &shape, axis)?;
    native_output((output, shape))
}

trait JoinOps: Sized {
    fn join<'a>(
        &self,
        inputs: impl ExactSizeIterator<Item = Result<crate::cpu_kernels::CpuInput<'a>>>,
        output_shape: &Shape,
        dim: usize,
    ) -> Result<Self>;
}

impl JoinOps for HostStorage {
    // Both joins append whole logical runs at axis zero. Only interleaved
    // runs need a temporary list of typed inputs for the repeated passes.
    fn join<'a>(
        &self,
        inputs: impl ExactSizeIterator<Item = Result<crate::cpu_kernels::CpuInput<'a>>>,
        output_shape: &Shape,
        dim: usize,
    ) -> Result<Self> {
        macro_rules! dispatch {
            ($variant:ident,$ty:ty) => {{
                let mut builder = AlignedBufferBuilder::new(output_shape.checked_elem_count()?)?;
                let mut typed = inputs.map(|input| {
                    let input = input?;
                    let Self::$variant(values) = input.storage else {
                        return Err(Error::DTypeMismatch {
                            lhs: self.dtype(),
                            rhs: input.storage.dtype(),
                        });
                    };
                    Ok((values.as_slice(), input.layout))
                });
                if dim == 0 {
                    typed.try_for_each(|pair| {
                        let (values, layout) = pair?;
                        builder.append_layout(values, layout)
                    })?;
                } else {
                    let typed = typed.collect::<Result<Vec<_>>>()?;
                    cat_map(&typed, output_shape.dims(), dim, &mut builder)?;
                }
                Ok(Self::$variant(builder.finish()?))
            }};
        }
        match self {
            Self::U8(_) => dispatch!(U8, u8),
            Self::U32(_) => dispatch!(U32, u32),
            Self::I16(_) => dispatch!(I16, i16),
            Self::I32(_) => dispatch!(I32, i32),
            Self::I64(_) => dispatch!(I64, i64),
            Self::BF16(_) => dispatch!(BF16, bf16),
            Self::F16(_) => dispatch!(F16, f16),
            Self::F32(_) => dispatch!(F32, f32),
            Self::F64(_) => dispatch!(F64, f64),
        }
    }
}

fn cat_map<T: Copy>(
    inputs: &[(&[T], LayoutRef<'_>)],
    output_shape: &[usize],
    dim: usize,
    output: &mut AlignedBufferBuilder<T>,
) -> Result<()> {
    if dim >= output_shape.len() {
        return Err(Error::InvalidConcatDim {
            dim,
            rank: output_shape.len(),
        });
    }
    if output_shape.contains(&0) {
        return Ok(());
    }
    let outer = crate::tensor::checked_element_count(&output_shape[..dim])?;
    let mut runs = Vec::with_capacity(inputs.len());
    for &(values, layout) in inputs {
        let values = ValidatedValues::new(values, layout)?;
        if layout.dims().get(dim) == Some(&0) {
            continue;
        }
        // Even a dense input must stop at each prefix of the concat axis.
        let (split, len, step) = layout.strided_suffix(dim);
        let offsets = layout.block_offsets(split);
        let per_prefix = offsets.len() / outer;
        runs.push((values, offsets, len, step, per_prefix));
    }
    for _ in 0..outer {
        for (values, offsets, len, step, per_prefix) in &mut runs {
            values.append_blocks(output, offsets.by_ref().take(*per_prefix), *len, *step)?;
        }
    }
    Ok(())
}
