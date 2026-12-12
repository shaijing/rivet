//! Lower a logical reduction to rows of equal width, preserving view strides.
use super::{CudaStorage, storage::Kernel};
use crate::{BackendOp, DType, Error, Layout, ReduceOp, Result, Shape, backend::BackendStorage};

impl CudaStorage {
    pub(crate) fn reduce(
        &self,
        layout: &Layout,
        axis: Option<usize>,
        op: ReduceOp,
        mean: bool,
    ) -> Result<Self> {
        // The flattened input is [outer, width, inner]. Keeping a singleton
        // dimension changes the tensor shape, but not the output allocation.
        let (rows, width, inner) = if let Some(dim) = axis {
            let mut dims = layout.dims().to_vec();
            if dim >= dims.len() {
                return Err(Error::InvalidDim {
                    dim,
                    rank: dims.len(),
                });
            }
            let width = dims.remove(dim);
            let rows = Shape::from(dims).checked_elem_count()?;
            let inner = if rows == 0 {
                1
            } else {
                layout.dims()[dim + 1..].iter().product()
            };
            (rows, width, inner)
        } else {
            (1, layout.checked_elem_count()?, 1)
        };

        let operation = if mean {
            BackendOp::Mean
        } else {
            BackendOp::from(op)
        };
        if width == 0 && operation != BackendOp::Sum {
            let name = match (axis, operation) {
                (None, BackendOp::Min) => "min_all",
                (None, BackendOp::Max) => "max_all",
                (None, BackendOp::Mean) => "mean_all",
                _ => operation.name(),
            };
            return Err(Error::EmptyReduction {
                op: name,
                dim: axis.unwrap_or(0),
            });
        }
        self.reduce_rows(layout, operation, rows, width, inner)
    }

    pub(crate) fn reduce_groups(
        &self,
        layout: &Layout,
        operation: BackendOp,
        rows: usize,
        width: usize,
    ) -> Result<Self> {
        if rows.checked_mul(width) != Some(layout.checked_elem_count()?) {
            return Err(Error::StorageOutOfBounds);
        }
        self.reduce_rows(layout, operation, rows, width, 1)
    }

    fn reduce_rows(
        &self,
        layout: &Layout,
        operation: BackendOp,
        rows: usize,
        width: usize,
        inner: usize,
    ) -> Result<Self> {
        let input = self.dtype();
        if !matches!(input, DType::F32 | DType::F64) {
            return Err(Error::UnsupportedDTypeForOp {
                op: operation.name(),
                dtype: input,
            });
        }
        let dtype = match operation {
            BackendOp::ArgMin | BackendOp::ArgMax => DType::I64,
            BackendOp::Sum | BackendOp::Min | BackendOp::Max | BackendOp::Mean => input,
            _ => {
                return Err(Error::UnsupportedBackendOperation {
                    op: operation.name(),
                });
            }
        };
        self.launch(
            layout,
            dtype,
            rows,
            Kernel::Reduce {
                name: operation.name(),
                width: width as u64,
                inner: inner as u64,
            },
        )
    }
}
