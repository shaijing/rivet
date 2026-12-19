use crate::host_kernels::AppendLayout;
use crate::tensor::Tensor;
use crate::tensor::ops::Eager;
use crate::{Error, ExactOutput, Result, Shape, TensorElement};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Padding;
    29: MaskFill => Tensor::mask_fill, Kernel, Fixed(2) -> Tensor [value] => special, Structured jvp(Custom) jet(Linear) ir(Scalar "rivet.mask_fill") lowering(Decomposition, cpu);
    30: Pad => Tensor::pad, Kernel, Fixed(1) -> Tensor [padding, mode] => view, Structured jvp(Linear) ir(Pad "rivet.pad") lowering(Decomposition, cpu);
    278: StackPadded => Tensor::stack_padded, Kernel, Variadic(1) -> Tensor [sample_shape, fill] => join, Output jvp(Custom) jet(Recurrence) ir(StackPadded "rivet.stack_padded") lowering(Decomposition shared(all) => padded_join);
    307: PadConstant => Tensor::pad_constant, Kernel, Fixed(1) -> Tensor [padding, value] => view, Structured jvp(Linear) ir(PadConstant "rivet.pad_constant") lowering(StableHlo, cpu);
    308: PadWithSame => Tensor::pad_with_same, Kernel, Fixed(1) -> Tensor [dim, left, right] => view, Structured jvp(Linear) ir(PadAxis "rivet.pad_with_same") lowering(Decomposition, cpu);
    309: PadWithZeros => Tensor::pad_with_zeros, Kernel, Fixed(1) -> Tensor [dim, left, right] => view, Structured jvp(Linear) ir(PadAxis "rivet.pad_with_zeros") lowering(StableHlo shared(all));
}

/// Boundary rules for [`crate::Tensor::pad`]. For a typed nonzero fill use
/// [`crate::Tensor::pad_constant`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PadMode {
    Zero,
    /// Repeat the nearest boundary element.
    Edge,
    /// Mirror the interior without repeating the boundary element.
    Reflect,
}

impl Tensor {
    /// Pad trailing dimensions in axis order. Each pair is (before, after).
    /// Reflect widths must be strictly smaller than the padded dimension.
    pub fn pad(&self, padding: &[(usize, usize)], mode: PadMode) -> Result<Self> {
        bind(primitives::Pad, [self], (padding, mode))
    }

    /// Pad trailing dimensions with a scalar of the same dtype as the input.
    pub fn pad_constant<T: TensorElement>(
        &self,
        padding: &[(usize, usize)],
        value: T,
    ) -> Result<Self> {
        bind(primitives::PadConstant, [self], (padding, value))
    }

    pub(crate) fn pad_impl(
        &self,
        padding: &[(usize, usize)],
        mode: PadMode,
        write: impl FnOnce(Shape, &[(usize, usize)]) -> Result<Self>,
    ) -> Result<Self> {
        let leading = self
            .rank()
            .checked_sub(padding.len())
            .ok_or(Error::InvalidPaddingRank {
                pairs: padding.len(),
                rank: self.rank(),
            })?;
        if padding.iter().all(|&p| p == (0, 0)) {
            return Ok(self.clone());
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
            if mode == PadMode::Edge && size == 0 {
                return Err(Error::InvalidPadding {
                    mode: "edge",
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
        write(shape, &widths)
    }

    fn pad_axis(&self, dim: usize, left: usize, right: usize, mode: PadMode) -> Result<Self> {
        self.dim(dim)?;
        if left == 0 && right == 0 {
            return Ok(self.clone());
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
        bind(primitives::PadWithZeros, [self], (dim, left, right))
    }

    pub fn pad_with_same(&self, dim: usize, left: usize, right: usize) -> Result<Self> {
        bind(primitives::PadWithSame, [self], (dim, left, right))
    }

    /// Replace nonzero U8 mask positions. Both operands broadcast to the
    /// common shape. Only a scalar fill tensor is needed.
    pub fn mask_fill<T: TensorElement>(&self, mask: &Self, value: T) -> Result<Self> {
        bind(primitives::MaskFill, [self, mask], value)
    }

    /// Stack tensors along a new leading axis, padding the end of each input
    /// axis to `sample_shape`. Writes directly into one aligned allocation.
    pub fn stack_padded<T: TensorElement>(
        tensors: &[&Self],
        sample_shape: &[usize],
        fill: T,
    ) -> Result<Self> {
        bind(primitives::StackPadded, tensors, (sample_shape, fill))
    }

    pub(super) fn stack_padded_impl<T: TensorElement>(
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
                tensor.with_storage(|storage, layout| {
                    let values = storage.as_slice::<T>()?;
                    // Sequence padding moves the whole sample as one logical
                    // view. Reuse the strided block writer for cropped inputs.
                    if layout.dims().get(1..) == sample_shape.get(1..) {
                        let gap = sample_elements - layout.elem_count();
                        if left_sequence {
                            out.extend_repeated(fill, gap)?;
                        }
                        out.builder.append_layout(values, layout)?;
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

impl Eager<[&Tensor; 1], (&[(usize, usize)], PadMode)> for primitives::Pad {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (padding, mode): (&[(usize, usize)], PadMode),
    ) -> Result<Self::Output> {
        this.pad_impl(padding, mode, |shape, widths| {
            crate::tensor::ops::internal_kernel::pad(this, shape, widths, mode)
        })
    }
}

impl<T: TensorElement> Eager<[&Tensor; 1], (&[(usize, usize)], T)> for primitives::PadConstant {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (padding, value): (&[(usize, usize)], T),
    ) -> Result<Self::Output> {
        if T::DTYPE != this.dtype() {
            return Err(Error::UnexpectedDType {
                expected: this.dtype(),
                actual: T::DTYPE,
            });
        }
        this.pad_impl(padding, PadMode::Zero, |shape, widths| {
            crate::tensor::ops::internal_kernel::pad_constant(this, shape, widths, value)
        })
    }
}

impl Eager<[&Tensor; 1], (usize, usize, usize)> for primitives::PadWithZeros {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (dim, left, right): (usize, usize, usize),
    ) -> Result<Self::Output> {
        this.pad_axis(dim, left, right, PadMode::Zero)
    }
}

impl Eager<[&Tensor; 1], (usize, usize, usize)> for primitives::PadWithSame {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (dim, left, right): (usize, usize, usize),
    ) -> Result<Self::Output> {
        this.pad_axis(dim, left, right, PadMode::Edge)
    }
}

impl<T: TensorElement> Eager<[&Tensor; 2], T> for primitives::MaskFill {
    type Output = Tensor;

    fn eager(self, [this, mask]: [&Tensor; 2], value: T) -> Result<Self::Output> {
        if this.dtype() != T::DTYPE {
            return Err(Error::UnexpectedDType {
                expected: this.dtype(),
                actual: T::DTYPE,
            });
        }
        mask.where_cond(&Tensor::full(value, (), this.device())?, this)
    }
}

impl<T: TensorElement> Eager<&[&Tensor], (&[usize], T)> for primitives::StackPadded {
    type Output = Tensor;

    fn eager(
        self,
        tensors: &[&Tensor],
        (sample_shape, fill): (&[usize], T),
    ) -> Result<Self::Output> {
        Tensor::stack_padded_impl(tensors, sample_shape, fill, false)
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
