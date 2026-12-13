use super::Tensor;
#[cfg(feature = "autograd")]
use crate::autograd::{PaddingRule, VjpRule};
use crate::{Error, ExactOutput, Result, Shape, WithDType};

/// Boundary rules for [`Tensor::pad`]. For a typed nonzero fill use
/// [`Tensor::pad_constant`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PadMode {
    Zero,
    /// Repeat the nearest boundary element.
    Edge,
    /// Mirror the interior without repeating the boundary element.
    Reflect,
    /// Repeat a nonempty axis periodically, including multiple full periods.
    Circular,
}

impl Tensor {
    /// Pad trailing dimensions in axis order. Each pair is (before, after).
    /// Reflect widths must be strictly smaller than the padded dimension.
    pub fn pad(&self, padding: &[(usize, usize)], mode: PadMode) -> Result<Self> {
        self.pad_impl(padding, mode, |shape, widths| {
            self.storage().pad(self.layout(), shape, widths, mode)
        })
    }

    /// Pad trailing dimensions with a scalar of the same dtype as the input.
    pub fn pad_constant<T: WithDType>(&self, padding: &[(usize, usize)], value: T) -> Result<Self> {
        if T::DTYPE != self.dtype() {
            return Err(Error::UnexpectedDType {
                expected: self.dtype(),
                actual: T::DTYPE,
            });
        }
        self.pad_impl(padding, PadMode::Zero, |shape, widths| {
            self.storage()
                .pad_constant(self.layout(), shape, widths, value)
        })
    }

    fn pad_impl(
        &self,
        padding: &[(usize, usize)],
        mode: PadMode,
        write: impl FnOnce(&Shape, &[(usize, usize)]) -> Result<crate::Storage>,
    ) -> Result<Self> {
        let leading = self
            .rank()
            .checked_sub(padding.len())
            .ok_or(Error::InvalidPaddingRank {
                pairs: padding.len(),
                rank: self.rank(),
            })?;
        if padding.iter().all(|&p| p == (0, 0)) {
            return Ok(self.untracked_alias());
        }
        let mut dims = self.dims().to_vec();
        for (axis, &(left, right)) in padding.iter().enumerate() {
            let dim = leading + axis;
            let size = dims[dim];
            if left == 0 && right == 0 {
                continue;
            }
            if mode == PadMode::Reflect && (left >= size || right >= size) {
                return Err(Error::InvalidPadding {
                    mode: "reflect",
                    dim,
                    size,
                    left,
                    right,
                });
            }
            if matches!(mode, PadMode::Edge | PadMode::Circular) && size == 0 {
                return Err(Error::InvalidPadding {
                    mode: if mode == PadMode::Edge {
                        "edge"
                    } else {
                        "circular"
                    },
                    dim,
                    size,
                    left,
                    right,
                });
            }
            dims[dim] = size
                .checked_add(left)
                .and_then(|n| n.checked_add(right))
                .ok_or(Error::ShapeElementCountOverflow)?;
        }
        let mut widths = vec![(0, 0); leading];
        widths.extend_from_slice(padding);
        let shape = Shape::from(dims);
        if self.device().is_cuda() && mode != PadMode::Zero {
            let mut result = self.clone();
            for (dim, &(left, right)) in widths.iter().enumerate() {
                if left == 0 && right == 0 {
                    continue;
                }
                let size = self.dims()[dim];
                let ids = Self::from_exact_try_iter(
                    (0..shape.dims()[dim]).map(|i| {
                        let pos = mode
                            .source(i, left, size)
                            .ok_or(Error::StorageOutOfBounds)?;
                        i64::try_from(pos).map_err(|_| Error::ShapeElementCountOverflow)
                    }),
                    shape.dims()[dim],
                    self.device(),
                )?;
                result = result.index_select(&ids, dim)?;
            }
            return Ok(result);
        }
        let storage = write(&shape, &widths)?;
        let value = Self::from_exact_owned_storage(storage, shape)?;
        #[cfg(feature = "autograd")]
        let value = value.record([self], || {
            Ok(VjpRule::Padding(PaddingRule::Boundary {
                mode,
                widths: widths.into(),
            }))
        })?;
        Ok(value)
    }

    fn pad_axis(&self, dim: usize, left: usize, right: usize, mode: PadMode) -> Result<Self> {
        self.dim(dim)?;
        if left == 0 && right == 0 {
            return Ok(self.untracked_alias());
        }
        if mode == PadMode::Edge && self.elem_count() == 0 {
            return Err(Error::EmptyTensorForOp {
                op: "pad_with_same",
            });
        }
        let mut widths = vec![(0, 0); self.rank() - dim];
        widths[0] = (left, right);
        self.pad(&widths, mode)
    }

    pub fn pad_with_zeros(&self, dim: usize, left: usize, right: usize) -> Result<Self> {
        self.pad_axis(dim, left, right, PadMode::Zero)
    }

    pub fn pad_with_same(&self, dim: usize, left: usize, right: usize) -> Result<Self> {
        self.pad_axis(dim, left, right, PadMode::Edge)
    }

    /// Replace nonzero U8 mask positions. Both operands broadcast to the
    /// common shape. Only a scalar fill tensor is needed.
    pub fn mask_fill<T: WithDType>(&self, mask: &Self, value: T) -> Result<Self> {
        check_untracked!("mask_fill", mask);
        if self.dtype() != T::DTYPE {
            return Err(Error::UnexpectedDType {
                expected: self.dtype(),
                actual: T::DTYPE,
            });
        }
        mask.where_cond(&Self::full(value, (), self.device())?, self)
    }

    /// Stack tensors along a new leading axis, padding the end of each input
    /// axis to `sample_shape`. Writes directly into one aligned allocation.
    pub fn stack_padded<T: WithDType>(
        tensors: &[&Self],
        sample_shape: &[usize],
        fill: T,
    ) -> Result<Self> {
        Self::stack_padded_impl(tensors, sample_shape, fill, false)
    }

    pub(super) fn stack_padded_impl<T: WithDType>(
        tensors: &[&Self],
        sample_shape: &[usize],
        fill: T,
        left_sequence: bool,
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
        if first.device().is_cuda() {
            let padded = tensors
                .iter()
                .map(|x| {
                    let widths = x
                        .dims()
                        .iter()
                        .zip(sample_shape)
                        .enumerate()
                        .map(|(axis, (&n, &target))| {
                            if left_sequence && axis == 0 {
                                (target - n, 0)
                            } else {
                                (0, target - n)
                            }
                        })
                        .collect::<Vec<_>>();
                    x.pad_constant(&widths, fill)
                })
                .collect::<Result<Vec<_>>>()?;
            return Self::stack(&padded.iter().collect::<Vec<_>>(), 0);
        }
        let shape = Shape::from(sample_shape.to_vec());
        let sample_elements = shape.checked_elem_count()?;
        let output_strides = shape.stride_contiguous();
        let mut output_shape = Vec::with_capacity(sample_shape.len() + 1);
        output_shape.push(tensors.len());
        output_shape.extend_from_slice(sample_shape);
        let batch = Self::from_exact_writer(output_shape, first.device(), |out| {
            if sample_elements == 0 {
                return Ok(());
            }
            for tensor in tensors {
                if tensor.elem_count() == 0 {
                    out.extend_repeated(fill, sample_elements)?;
                    continue;
                }
                tensor.with_cpu_storage_inner(|storage, layout| {
                    let values = T::cpu_storage_ref_as_slice(storage)?;
                    // Sequence padding moves the whole sample as one logical
                    // view. Reuse the strided block writer for cropped inputs.
                    if layout.dims().get(1..) == sample_shape.get(1..) {
                        let gap = sample_elements - layout.elem_count();
                        if left_sequence {
                            out.extend_repeated(fill, gap)?;
                        }
                        crate::cpu_backend::utils::ValidatedValues::new(values, layout)?
                            .append_layout(&mut out.builder, layout)?;
                        if !left_sequence {
                            out.extend_repeated(fill, gap)?;
                        }
                        return Ok(());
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
        })?;
        #[cfg(feature = "autograd")]
        let batch = batch.record_inputs(tensors.iter().copied().map(Some), |_| {
            Ok(VjpRule::Padding(PaddingRule::batch(tensors, left_sequence)))
        })?;
        Ok(batch)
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
