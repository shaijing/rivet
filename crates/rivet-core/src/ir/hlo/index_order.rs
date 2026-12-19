//! Checked row-major gather/scatter and stable paired ordering.

use stablehlo::attributes::{GatherDimensionNumbersAttr, ScatterDimensionNumbersAttr};

use rivet_pjrt::RuntimeCheck;

use crate::DType::I64;
use crate::OpId::*;
use crate::ir::hlo::*;

mod offsets;
mod ordering;

pub(crate) fn diagnose(id: OpId, xs: &[&Tensor], p: &OpParams) -> Option<Error> {
    let dims = xs[0].dims();
    let op = if matches!(id, Take | Embedding) {
        "index_select"
    } else {
        id.name()
    };
    if id == AdvancedIndex {
        return Some(Error::InvalidSlice {
            reason: "tensor index out of range",
        });
    }
    if id == RepeatInterleaveCounts {
        return Some(Error::InvalidArgument {
            op,
            reason: "repeat counts must be nonnegative and match the output length",
        });
    }
    let idx = xs[1].cpu().ok()?.to_dtype(I64).ok()?.to_vec::<i64>().ok()?;
    let axis = match p {
        OpParams::Dim(dim) => crate::tensor::resolve_axis(*dim, dims.len()).ok()?,
        _ => 0,
    };
    for (i, value) in idx.into_iter().enumerate() {
        let size = if matches!(id, GatherNd | ScatterNd) {
            dims[i % xs[1].dims().last()?]
        } else {
            dims[axis]
        };
        let Ok(index) = usize::try_from(value) else {
            return Some(Error::NegativeIndex { op, value });
        };
        if index >= size {
            return Some(Error::InvalidIndex { op, index, size });
        }
    }
    None
}

impl LoweringCall<'_, '_> {
    pub(crate) fn index_order(mut self) -> Result<()> {
        let (value, other) = if matches!(
            self.step.op,
            Argsort
                | Sort
                | SortWithIndices
                | TopK
                | TopKWithIndices
                | ArgTopK
                | Median
                | MedianWithIndices
                | Quantile
                | Percentile
                | ArgsortLastDim
        ) {
            self.ordering()?
        } else {
            (self.indexing()?, None)
        };
        self.finish(value, other)
    }
}
impl Lower<'_> {
    pub(super) fn flat_gather(
        &mut self,
        x: Value,
        len: i64,
        offsets: Value,
        shape: &[i64],
        d: DType,
    ) -> Value {
        let out = tensor(self.ctx, shape, element(d));
        if len == 0 || shape.contains(&0) {
            return self.splat(out, 0);
        }
        let ty = tensor(self.ctx, &[len], element(d));
        let flat = emit!(self, ReshapeOp, x, ty);
        let dims = GatherDimensionNumbersAttr {
            offset_dims: vec![],
            collapsed_slice_dims: vec![0],
            operand_batching_dims: vec![],
            start_indices_batching_dims: vec![],
            start_index_map: vec![0],
            index_vector_dim: shape.len() as i64,
        };
        emit!(self, GatherOp, flat, offsets, out, dims, vec![1])
    }
    pub(super) fn flat_scatter(
        &mut self,
        x: Value,
        offsets: Value,
        updates: Value,
        d: DType,
        kind: OpId,
    ) -> Result<Value> {
        let dims = ScatterDimensionNumbersAttr {
            update_window_dims: vec![],
            inserted_window_dims: vec![0],
            input_batching_dims: vec![],
            scatter_indices_batching_dims: vec![],
            scatter_dims_to_operand_dims: vec![0],
            index_vector_dim: 1,
        };
        let op = ScatterOp::new(self.ctx, vec![x], offsets, vec![updates], dims);
        let scalar = tensor(self.ctx, &[], element(d));
        let block = BasicBlock::new(self.ctx, None, vec![scalar, scalar]);
        block.insert_at_back(op.update_region(self.ctx), self.ctx);
        self.reducer_body(block, scalar, d, kind)?;
        Ok(self.push(op))
    }
    pub(super) fn prefix_sum(&mut self, mut x: Value, n: i64) -> Value {
        let ty = x.get_type(self.ctx);
        let mut step = 1;
        while step < n {
            let head = self.range(x, &[n], 0, 0, step, I64);
            let a = self.range(x, &[n], 0, 0, n - step, I64);
            let b = self.range(x, &[n], 0, step, n, I64);
            let tail = emit!(self, AddOp, a, b, a.get_type(self.ctx));
            x = emit!(self, ConcatenateOp, vec![head, tail], ty, 0);
            step *= 2;
        }
        x
    }

    fn check_index(&mut self, x: Value, shape: &[i64], width: i64, signed: bool) -> Result<Value> {
        let ty = x.get_type(self.ctx);
        let zero = self.splat(ty, 0);
        let n = self.splat(ty, width as u64);
        let x = if signed {
            let neg = self.cmp(x, zero, I64, Dir::Lt)?;
            let adjusted = emit!(self, AddOp, x, n, ty);
            emit!(self, SelectOp, neg, adjusted, x, ty)
        } else {
            x
        };
        let low = self.cmp(x, zero, I64, Dir::Lt)?;
        let high = self.cmp(x, n, I64, Dir::Ge)?;
        let bad = emit!(self, OrOp, low, high, low.get_type(self.ctx));
        self.check(bad, shape, RuntimeCheck::InvalidIndex)?;
        Ok(emit!(self, SelectOp, bad, zero, x, ty))
    }
}
