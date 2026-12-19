use super::element::Number;
use crate::tensor::Tensor;
use crate::tensor::ops::Eager;
use crate::tensor::ops::internal_kernel::coordinate;
use crate::{DType, Error, Result, Shape, TensorElement};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Sequence;
    115: PadSequence => Tensor::pad_sequence, Kernel, Variadic(1) -> Pair [fill, side] => join, Output jvp(Custom) jet(Recurrence) ir(PadSequence "rivet.pad_sequence") lowering(HostFfi);
    116: MaskedSum => Tensor::masked_sum, Kernel, Fixed(2) -> Tensor [dims, keepdim] => reduce, Structured jvp(Custom) jet(Linear) ir(MaskedReduction "rivet.masked_sum") lowering(Decomposition, cpu);
    117: MaskedMean => Tensor::masked_mean, Kernel, Fixed(2) -> Tensor [dims, keepdim] => reduce, Structured jvp(Custom) jet(Linear) ir(MaskedReduction "rivet.masked_mean") lowering(IntegerHostDecomposition);
    128: LengthsToMask => Tensor::lengths_to_mask, Kernel, Fixed(1) -> Tensor [max_len, side] => special, Structured jvp(Zero) ir(LengthsToMask "rivet.lengths_to_mask") lowering(HostFfi);
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PaddingSide {
    Left,
    #[default]
    Right,
}

impl Tensor {
    /// Stack [length, ...] samples as [batch, longest, ...] and return their
    /// original I64 lengths. All trailing dimensions must match.
    pub fn pad_sequence<T: TensorElement>(
        tensors: &[&Self],
        fill: T,
        side: PaddingSide,
    ) -> Result<(Self, Self)> {
        bind(primitives::PadSequence, tensors, (fill, side))
    }

    /// A U8 validity mask, independent of the actual padding value.
    pub fn lengths_to_mask(&self, max_len: Option<usize>, side: PaddingSide) -> Result<Self> {
        bind(primitives::LengthsToMask, [self], (max_len, side))
    }

    /// Sum selected values after broadcasting. None reduces every axis.
    pub fn masked_sum(&self, mask: &Self, dims: Option<&[isize]>, keepdim: bool) -> Result<Self> {
        bind(primitives::MaskedSum, [self, mask], (dims, keepdim))
    }

    /// Mean of selected values. Fully masked groups yield zero. Integers
    /// accumulate in I128 and divide once, truncating toward zero.
    pub fn masked_mean(&self, mask: &Self, dims: Option<&[isize]>, keepdim: bool) -> Result<Self> {
        bind(primitives::MaskedMean, [self, mask], (dims, keepdim))
    }

    fn masked_reduce(
        &self,
        mask: &Self,
        dims: Option<&[isize]>,
        keepdim: bool,
        mean: bool,
    ) -> Result<Self> {
        if mask.dtype() != DType::U8 {
            return Err(Error::UnexpectedDType {
                expected: DType::U8,
                actual: mask.dtype(),
            });
        }
        if !self.device().same_device(mask.device()) {
            return Err(Error::DeviceMismatch);
        }
        let common = self.shape().broadcast_shape_binary_op(mask.shape())?;
        let input = self.broadcast_as(&common)?;
        let mask = mask.broadcast_as(&common)?;
        let mut axes = match dims {
            Some(ds) => input.normalize_axes(ds)?,
            None => (0..common.rank()).collect(),
        };
        axes.sort_unstable();
        let mut order = Vec::with_capacity(common.rank());
        let mut shape = Vec::new();
        for (dim, &n) in common.dims().iter().enumerate() {
            if !axes.contains(&dim) {
                order.push(dim);
                shape.push(n);
            } else if keepdim {
                shape.push(1);
            }
        }
        order.extend(axes);
        let shape = Shape::from(shape);
        let count = shape.checked_elem_count()?;
        if count == 0 || input.elem_count() == 0 {
            return Self::zeros(shape, self.dtype(), self.device());
        }
        let width = input.elem_count() / count;
        let a = input.layout()?.permute(&order)?;
        let b = mask.layout()?.permute(&order)?;
        input.with_storage(|data, _| {
            mask.with_storage(|flags, _| {
                let mask = flags.as_slice::<u8>()?;
                numeric_type!(self.dtype(), |T| {
                    let data = data.as_slice::<T>()?;
                    Self::from_exact_writer(shape, self.device(), |out| {
                        let mut pairs = a.as_ref().strided_index().zip(b.as_ref().strided_index());
                        for _ in 0..count {
                            let selected = pairs
                                .by_ref()
                                .take(width)
                                .filter(|&(_, j)| mask[j] != 0)
                                .map(|(i, _)| data[i]);
                            out.write_next(reduce(selected, mean))?;
                        }
                        Ok(())
                    })
                })
            })
        })
    }
}

fn reduce<T: Number>(values: impl Iterator<Item = T>, mean: bool) -> T {
    if !mean {
        return values.fold(T::zero(), T::add);
    }
    if T::DTYPE.is_int() {
        let (sum, n) = values.fold((0i128, 0i128), |(s, n), v| (s + v.integer(), n + 1));
        T::from_integer(sum / n.max(1))
    } else {
        let (sum, n) = values.fold((0.0, 0usize), |(s, n), v| (s + v.to_f64(), n + 1));
        T::from_f64(sum / n.max(1) as f64)
    }
}

impl<T: TensorElement> Eager<&[&Tensor], (T, PaddingSide)> for primitives::PadSequence {
    type Output = (Tensor, Tensor);

    fn eager(self, tensors: &[&Tensor], (fill, side): (T, PaddingSide)) -> Result<Self::Output> {
        let first = tensors.first().ok_or(Error::EmptyTensorList)?;
        first.dim(0)?;
        let mut shape = first.dims().to_vec();
        for x in tensors {
            if x.dims().get(1..) != Some(&shape[1..]) {
                return Err(Error::ShapeMismatchBinary {
                    lhs: first.dims().to_vec(),
                    rhs: x.dims().to_vec(),
                });
            }
            shape[0] = shape[0].max(x.dims()[0]);
        }
        let lengths = Tensor::from_exact_try_iter(
            tensors
                .iter()
                .map(|x| i64::try_from(x.dims()[0]).map_err(|_| Error::ShapeElementCountOverflow)),
            tensors.len(),
            first.device(),
        )?;
        let batch = Tensor::stack_padded_impl(tensors, &shape, fill, side == PaddingSide::Left)?;
        Ok((batch, lengths))
    }
}

impl Eager<[&Tensor; 1], (Option<usize>, PaddingSide)> for primitives::LengthsToMask {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (max_len, side): (Option<usize>, PaddingSide),
    ) -> Result<Self::Output> {
        if this.rank() != 1 {
            return Err(Error::InvalidRank {
                expected: 1,
                actual: this.rank(),
            });
        }
        if !this.dtype().is_int() {
            return Err(Error::UnsupportedDTypeForOp {
                op: "lengths_to_mask",
                dtype: this.dtype(),
            });
        }
        this.with_storage(|values, layout| {
            let length = |offset| {
                usize::try_from(coordinate(values, offset)?).map_err(|_| Error::InvalidArgument {
                    op: "lengths_to_mask",
                    reason: "length must be a nonnegative index",
                })
            };
            let mut longest = 0;
            let visits = if layout.stride()[0] == 0 {
                1
            } else {
                layout.elem_count()
            };
            for i in layout.strided_index().take(visits) {
                longest = longest.max(length(i)?);
            }
            let width = max_len.unwrap_or(longest);
            if width < longest {
                return Err(Error::InvalidArgument {
                    op: "lengths_to_mask",
                    reason: "max_len is shorter than a sequence",
                });
            }
            Tensor::from_exact_writer([this.elem_count(), width], this.device(), |out| {
                if width == 0 {
                    return Ok(());
                }
                for i in layout.strided_index() {
                    let n = length(i)?;
                    let gap = width - n;
                    if side == PaddingSide::Left {
                        out.extend_repeated(0u8, gap)?;
                    }
                    out.extend_repeated(1u8, n)?;
                    if side == PaddingSide::Right {
                        out.extend_repeated(0u8, gap)?;
                    }
                }
                Ok(())
            })
        })
    }
}

impl Eager<[&Tensor; 2], (Option<&[isize]>, bool)> for primitives::MaskedSum {
    type Output = Tensor;

    fn eager(
        self,
        [this, mask]: [&Tensor; 2],
        (dims, keepdim): (Option<&[isize]>, bool),
    ) -> Result<Self::Output> {
        this.masked_reduce(mask, dims, keepdim, false)
    }
}

impl Eager<[&Tensor; 2], (Option<&[isize]>, bool)> for primitives::MaskedMean {
    type Output = Tensor;

    fn eager(
        self,
        [this, mask]: [&Tensor; 2],
        (dims, keepdim): (Option<&[isize]>, bool),
    ) -> Result<Self::Output> {
        this.masked_reduce(mask, dims, keepdim, true)
    }
}
