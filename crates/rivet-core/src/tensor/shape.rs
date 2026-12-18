use crate::{Error, Result};

pub(crate) fn checked_element_count(dims: &[usize]) -> Result<usize> {
    match dims
        .iter()
        .try_fold(1usize, |count, &dim| count.checked_mul(dim))
    {
        Some(count) => Ok(count),
        // A zero axis makes the whole product zero even if a prefix overflowed.
        None if dims.contains(&0) => Ok(0),
        None => Err(Error::ShapeElementCountOverflow),
    }
}

/// The dimensions of a tensor. An empty shape represents a scalar.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Shape {
    dims: Vec<usize>,
}

impl Shape {
    /// Remove validated axes in descending order, or keep them as singleton axes.
    pub(crate) fn reduced(mut self, sorted_axes: &[usize], keepdim: bool) -> Self {
        for &dim in sorted_axes.iter().rev() {
            if keepdim {
                self.dims[dim] = 1;
            } else {
                self.dims.remove(dim);
            }
        }
        self
    }

    /// Resolve a reshape specification. Zero is a literal size, so a
    /// product containing zero cannot determine an inferred dimension.
    pub(crate) fn infer(dims: &[i128], elements: usize) -> Result<Self> {
        let mut inferred = None;
        let mut sizes = Vec::with_capacity(dims.len());
        for (axis, &dim) in dims.iter().enumerate() {
            match dim {
                -1 if inferred.is_none() => {
                    inferred = Some(axis);
                    sizes.push(1);
                }
                -1 => {
                    return Err(Error::InvalidInferredShape {
                        reason: "only one dimension can be inferred",
                    });
                }
                ..=-2 => {
                    return Err(Error::InvalidInferredShape {
                        reason: "dimensions must be nonnegative or -1",
                    });
                }
                _ => {
                    sizes.push(usize::try_from(dim).map_err(|_| Error::ShapeElementCountOverflow)?)
                }
            }
        }
        if let Some(axis) = inferred {
            let known = checked_element_count(&sizes)?;
            if known == 0 {
                return Err(Error::InvalidInferredShape {
                    reason: "cannot infer a dimension when a specified dimension is zero",
                });
            }
            if !elements.is_multiple_of(known) {
                return Err(Error::InvalidInferredShape {
                    reason: "element count is not divisible by the specified dimensions",
                });
            }
            sizes[axis] = elements / known;
        }
        Ok(Self::new(sizes))
    }

    pub fn new(dims: impl Into<Vec<usize>>) -> Self {
        Self { dims: dims.into() }
    }

    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// Logical element count, saturating at `usize::MAX` for oversized shapes.
    /// Any zero dimension makes the shape empty, regardless of axis order.
    pub fn elem_count(&self) -> usize {
        self.checked_elem_count().unwrap_or(usize::MAX)
    }

    /// Computes the number of logical elements without allowing overflow to
    /// enter an allocation or shape transformation boundary.
    pub fn checked_elem_count(&self) -> Result<usize> {
        checked_element_count(&self.dims)
    }

    /// Row-major element strides for this shape. An unrepresentable suffix
    /// product saturates at `usize::MAX`. Empty shapes never use it for access.
    pub fn stride_contiguous(&self) -> Vec<usize> {
        let mut strides = vec![1; self.rank()];
        // The leading dimension never contributes to any stride.
        let mut stride = 1usize;
        for (slot, &dim) in strides.iter_mut().zip(self.dims.iter().skip(1)).rev() {
            stride = stride.saturating_mul(dim);
            *slot = stride;
        }
        strides
    }

    pub fn is_contiguous(&self, stride: &[usize]) -> bool {
        if self.rank() != stride.len() {
            return false;
        }
        let mut expected = 1usize;
        for (&dim, &actual) in self.dims.iter().zip(stride).rev() {
            if dim > 1 && actual != expected {
                return false;
            }
            expected = expected.saturating_mul(dim);
        }
        true
    }

    pub fn is_fortran_contiguous(&self, stride: &[usize]) -> bool {
        if self.rank() != stride.len() {
            return false;
        }
        let mut expected = 1usize;
        for (&dim, &actual) in self.dims.iter().zip(stride) {
            if dim > 1 && actual != expected {
                return false;
            }
            expected = expected.saturating_mul(dim);
        }
        true
    }

    pub fn into_dims(self) -> Vec<usize> {
        self.dims
    }

    /// Computes the right-aligned broadcast shape for two tensors.
    pub fn broadcast_shape_binary_op(&self, rhs_shape: &Self) -> crate::Result<Self> {
        let rank = self.rank().max(rhs_shape.rank());
        let lhs_leading = rank - self.rank();
        let rhs_leading = rank - rhs_shape.rank();
        let mut dims = Vec::with_capacity(rank);
        for index in 0..rank {
            let lhs = if index < lhs_leading {
                1
            } else {
                self.dims[index - lhs_leading]
            };
            let rhs = if index < rhs_leading {
                1
            } else {
                rhs_shape.dims[index - rhs_leading]
            };
            if lhs == rhs {
                dims.push(lhs);
            } else if lhs == 1 {
                dims.push(rhs);
            } else if rhs == 1 {
                dims.push(lhs);
            } else {
                return Err(crate::Error::InvalidBroadcast {
                    lhs: self.dims.clone(),
                    rhs: rhs_shape.dims.clone(),
                });
            }
        }
        Ok(Self::new(dims))
    }
}

impl From<()> for Shape {
    fn from((): ()) -> Self {
        Self::new(Vec::new())
    }
}

impl From<usize> for Shape {
    fn from(dim: usize) -> Self {
        Self::new(vec![dim])
    }
}

impl From<Vec<usize>> for Shape {
    fn from(dims: Vec<usize>) -> Self {
        Self::new(dims)
    }
}

impl From<&[usize]> for Shape {
    fn from(dims: &[usize]) -> Self {
        Self::new(dims.to_vec())
    }
}

impl<const N: usize> From<[usize; N]> for Shape {
    fn from(dims: [usize; N]) -> Self {
        Self::new(dims.to_vec())
    }
}

impl<const N: usize> From<&[usize; N]> for Shape {
    fn from(dims: &[usize; N]) -> Self {
        Self::new(dims.to_vec())
    }
}

impl From<&Shape> for Shape {
    fn from(shape: &Shape) -> Self {
        shape.clone()
    }
}

macro_rules! impl_shape_tuple {
    (($($ty:ty),+), $($name:tt),+) => {
        impl From<($($ty,)+)> for Shape {
            fn from(dims: ($($ty,)+)) -> Self {
                Self::new(vec![$(dims.$name,)+])
            }
        }
    };
}

impl_shape_tuple!((usize, usize), 0, 1);
impl From<(usize,)> for Shape {
    fn from(dims: (usize,)) -> Self {
        Self::new(vec![dims.0])
    }
}
impl_shape_tuple!((usize, usize, usize), 0, 1, 2);
impl_shape_tuple!((usize, usize, usize, usize), 0, 1, 2, 3);
impl_shape_tuple!((usize, usize, usize, usize, usize), 0, 1, 2, 3, 4);
impl_shape_tuple!((usize, usize, usize, usize, usize, usize), 0, 1, 2, 3, 4, 5);
