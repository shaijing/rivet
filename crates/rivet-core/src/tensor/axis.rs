use crate::tensor::Tensor;
use crate::{Error, Result};

pub(crate) fn resolve(axis: isize, rank: usize) -> Result<usize> {
    if axis < 0 {
        rank.checked_sub(axis.unsigned_abs())
    } else {
        let dim = axis as usize;
        (dim < rank).then_some(dim)
    }
    .ok_or(Error::InvalidAxis { axis, rank })
}

impl Tensor {
    /// Resolve a signed axis against the input rank. Scalars have no axes.
    pub fn normalize_axis(&self, axis: isize) -> Result<usize> {
        resolve(axis, self.rank())
    }

    /// Resolve an insertion axis against the output rank. -1 appends an axis.
    pub fn normalize_insert_axis(&self, axis: isize) -> Result<usize> {
        resolve(axis, self.rank() + 1)
    }

    /// Preserve axis order and reject duplicates after resolving negative axes.
    /// An empty list selects no axes.
    pub fn normalize_axes(&self, axes: &[isize]) -> Result<Vec<usize>> {
        resolve_axes(axes, self.rank())
    }
}
pub(super) fn resolve_axes(axes: &[isize], rank: usize) -> Result<Vec<usize>> {
    let mut result = Vec::with_capacity(axes.len());
    let mut seen = vec![false; rank];
    for &axis in axes {
        let dim = resolve(axis, rank)?;
        if seen[dim] {
            return Err(Error::DuplicateAxis { dim });
        }
        seen[dim] = true;
        result.push(dim);
    }
    Ok(result)
}
