use super::Tensor;
use crate::{Error, ExactOutput, Result, Shape, WithDType};

impl Tensor {
    /// Stack tensors along a new leading axis, padding the end of each input
    /// axis to `sample_shape`. Writes directly into one aligned allocation.
    pub fn stack_padded<T: WithDType>(
        tensors: &[&Self],
        sample_shape: &[usize],
        fill: T,
    ) -> Result<Self> {
        let first = tensors.first().ok_or(Error::EmptyTensorList)?;
        for tensor in tensors {
            if tensor.dtype() != T::DTYPE {
                return Err(Error::UnexpectedDType {
                    expected: T::DTYPE,
                    actual: tensor.dtype(),
                });
            }
            if !tensor.device().same_device(first.device()) {
                return Err(Error::DeviceMismatch);
            }
            if tensor.rank() != sample_shape.len()
                || tensor
                    .dims()
                    .iter()
                    .zip(sample_shape)
                    .any(|(src, dst)| src > dst)
            {
                return Err(Error::ShapeMismatchBinary {
                    lhs: tensor.dims().to_vec(),
                    rhs: sample_shape.to_vec(),
                });
            }
        }
        let shape = Shape::from(sample_shape.to_vec());
        let sample_elements = shape.checked_elem_count()?;
        let output_strides = shape.stride_contiguous();
        let mut output_shape = Vec::with_capacity(sample_shape.len() + 1);
        output_shape.push(tensors.len());
        output_shape.extend_from_slice(sample_shape);
        Self::from_exact_writer(output_shape, first.device(), |out| {
            if sample_elements == 0 {
                return Ok(());
            }
            for tensor in tensors {
                if tensor.elem_count() == 0 {
                    out.extend_repeated(fill, sample_elements)?;
                    continue;
                }
                tensor.with_cpu_storage(|storage, layout| {
                    let values = T::cpu_storage_ref_as_slice(storage)?;
                    if layout.dims() == sample_shape
                        && let Some((start, end)) = layout.contiguous_offsets()
                    {
                        return out.extend_from_slice(
                            values.get(start..end).ok_or(Error::StorageOutOfBounds)?,
                        );
                    }
                    PadCopy {
                        values,
                        source_dims: layout.dims(),
                        source_strides: layout.stride(),
                        output_dims: sample_shape,
                        output_strides: &output_strides,
                        fill,
                    }
                    .append(out, 0, layout.start_offset())
                })?;
            }
            Ok(())
        })
    }
}

struct PadCopy<'a, T> {
    values: &'a [T],
    source_dims: &'a [usize],
    source_strides: &'a [usize],
    output_dims: &'a [usize],
    output_strides: &'a [usize],
    fill: T,
}

impl<T: Copy> PadCopy<'_, T> {
    fn append(&self, out: &mut ExactOutput<T>, axis: usize, offset: usize) -> Result<()> {
        if axis == self.source_dims.len() {
            return out.write_next(*self.values.get(offset).ok_or(Error::StorageOutOfBounds)?);
        }
        let length = self.source_dims[axis];
        let stride = self.source_strides[axis];
        if axis + 1 == self.source_dims.len() && stride == 1 {
            out.extend_from_slice(
                self.values
                    .get(offset..offset + length)
                    .ok_or(Error::StorageOutOfBounds)?,
            )?;
        } else {
            for index in 0..length {
                self.append(out, axis + 1, offset + index * stride)?;
            }
        }
        out.extend_repeated(
            self.fill,
            (self.output_dims[axis] - length) * self.output_strides[axis],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;

    #[test]
    fn stacks_strided_and_empty_inputs_with_padding() {
        let input = Tensor::from_slice(&[1i32, 2, 3, 4, 5, 6], [2, 3], &Device::Cpu)
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        let empty = Tensor::from_slice::<i32, _>(&[], [0, 2], &Device::Cpu).unwrap();
        let output = Tensor::stack_padded(&[&input, &empty], &[3, 3], -1).unwrap();
        assert_eq!(output.dims(), [2, 3, 3]);
        assert_eq!(
            output.to_vec::<i32>().unwrap(),
            [
                1, 4, -1, 2, 5, -1, 3, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
            ]
        );
        assert!(Tensor::stack_padded(&[&input], &[2, 3], 0).is_err());
    }
}
