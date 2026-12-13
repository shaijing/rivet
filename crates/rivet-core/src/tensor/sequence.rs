use super::Tensor;
use crate::cpu_backend::index::coordinate;
use crate::cpu_backend::reductions::Number;
use crate::{DType, Error, Result, Shape, WithDType};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PaddingSide {
    Left,
    #[default]
    Right,
}

impl Tensor {
    /// Stack [length, ...] samples as [batch, longest, ...] and return their
    /// original I64 lengths. All trailing dimensions must match.
    pub fn pad_sequence<T: WithDType>(
        tensors: &[&Self],
        fill: T,
        side: PaddingSide,
    ) -> Result<(Self, Self)> {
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
        let lengths = Self::from_exact_try_iter(
            tensors
                .iter()
                .map(|x| i64::try_from(x.dims()[0]).map_err(|_| Error::ShapeElementCountOverflow)),
            tensors.len(),
            first.device(),
        )?;
        let batch = Self::stack_padded_impl(tensors, &shape, fill, side == PaddingSide::Left)?;
        Ok((batch, lengths))
    }

    /// A U8 validity mask, independent of the actual padding value.
    pub fn lengths_to_mask(&self, max_len: Option<usize>, side: PaddingSide) -> Result<Self> {
        if self.rank() != 1 {
            return Err(Error::InvalidRank {
                expected: 1,
                actual: self.rank(),
            });
        }
        if !self.dtype().is_int() {
            return Err(Error::UnsupportedDTypeForOp {
                op: "lengths_to_mask",
                dtype: self.dtype(),
            });
        }
        self.with_cpu_storage_inner(|values, layout| {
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
            Self::from_exact_writer([self.elem_count(), width], self.device(), |out| {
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

    /// Sum selected values after broadcasting. None reduces every axis.
    pub fn masked_sum(&self, mask: &Self, dims: Option<&[isize]>, keepdim: bool) -> Result<Self> {
        check_untracked!("masked_sum", mask);
        self.masked_reduce(mask, dims, keepdim, false)
    }

    /// Mean of selected values. Fully masked groups yield zero. Integers
    /// accumulate in I128 and divide once, truncating toward zero.
    pub fn masked_mean(&self, mask: &Self, dims: Option<&[isize]>, keepdim: bool) -> Result<Self> {
        check_untracked!("masked_mean", mask);
        self.masked_reduce(mask, dims, keepdim, true)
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
        if self.device().is_cuda() && self.dtype().is_float() {
            let dims = axes.iter().map(|&d| d as isize).collect::<Vec<_>>();
            let zero = Self::zeros((), DType::F64, self.device())?;
            let values = mask.where_cond(&input.to_dtype(DType::F64)?, &zero)?;
            let sum = values.sum_dims(&dims, keepdim)?;
            if !mean {
                return sum.to_dtype(self.dtype());
            }
            let counts = mask
                .where_cond(&zero.ones_like()?, &zero)?
                .sum_dims(&dims, keepdim)?;
            return sum.div(&counts.clamp_min(1f64)?)?.to_dtype(self.dtype());
        }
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
        order.extend_from_slice(&axes);
        let shape = Shape::from(shape);
        let count = shape.checked_elem_count()?;
        let output = if count == 0 || input.elem_count() == 0 {
            Self::zeros(shape, self.dtype(), self.device())?
        } else {
            let width = input.elem_count() / count;
            let a = input.layout().permute(&order)?;
            let b = mask.layout().permute(&order)?;
            input.with_cpu_storage_inner(|data, _| {
                mask.with_cpu_storage_inner(|flags, _| {
                    let mask = u8::cpu_storage_ref_as_slice(flags)?;
                    numeric_type!(self.dtype(), |T| {
                        let data = T::cpu_storage_ref_as_slice(data)?;
                        Self::from_exact_writer(shape, self.device(), |out| {
                            let mut pairs = a.strided_index().zip(b.strided_index());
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
            })?
        };
        #[cfg(feature = "autograd")]
        let output = output.record_masked(&input, &mask, &axes, mean)?;
        Ok(output)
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
