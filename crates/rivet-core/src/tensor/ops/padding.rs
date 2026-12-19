use crate::tensor::Tensor;
use crate::tensor::ops::Eager;
use crate::{Error, Result, Shape, TensorElement};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Padding;
    29: MaskFill => Tensor::mask_fill, Kernel, Fixed(2) -> Tensor [value] => special jvp(Custom) jet(Linear) batch(Broadcasting, scalar) param(Dynamic) ir(Scalar "rivet.mask_fill") lowering(Decomposition, cpu_all);
    30: Pad => Tensor::pad, Kernel, Fixed(1) -> Tensor [padding, mode] => view jvp(Linear) batch(Pad) ir(Pad "rivet.pad") lowering(Decomposition shared(all));
    278: StackPadded => Tensor::stack_padded, Kernel, Variadic(1) -> Tensor [sample_shape, fill] => join jvp(Custom) jet(Recurrence) param(Mixed) ir(StackPadded "rivet.stack_padded") lowering(Decomposition shared(all) => padded_join);
    307: PadConstant => Tensor::pad_constant, Kernel, Fixed(1) -> Tensor [padding, value] => view jvp(Linear) batch(Pad) param(Mixed) ir(PadConstant "rivet.pad_constant") lowering(StableHlo shared(all));
    308: PadWithSame => Tensor::pad_with_same, Kernel, Fixed(1) -> Tensor [dim, left, right] => view jvp(Linear) batch(Pad) ir(PadAxis "rivet.pad_with_same") lowering(Decomposition shared(all));
    309: PadWithZeros => Tensor::pad_with_zeros, Kernel, Fixed(1) -> Tensor [dim, left, right] => view jvp(Linear) batch(Pad) ir(PadAxis "rivet.pad_with_zeros") lowering(StableHlo shared(all));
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
    /// axis to `sample_shape`.
    pub fn stack_padded<T: TensorElement>(
        tensors: &[&Self],
        sample_shape: &[usize],
        fill: T,
    ) -> Result<Self> {
        bind(primitives::StackPadded, tensors, (sample_shape, fill))
    }
}
impl Eager<[&Tensor; 1], (&[(usize, usize)], PadMode)> for primitives::Pad {
    type Output = Tensor;
}

impl<T: TensorElement> Eager<[&Tensor; 1], (&[(usize, usize)], T)> for primitives::PadConstant {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], (usize, usize, usize)> for primitives::PadWithZeros {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], (usize, usize, usize)> for primitives::PadWithSame {
    type Output = Tensor;
}

impl<T: TensorElement> Eager<[&Tensor; 2], T> for primitives::MaskFill {
    type Output = Tensor;
}

impl<T: TensorElement> Eager<&[&Tensor], (&[usize], T)> for primitives::StackPadded {
    type Output = Tensor;
}

#[cfg(test)]
mod tests {
    use crate::Device;
    use crate::tensor::ops::padding::*;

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
