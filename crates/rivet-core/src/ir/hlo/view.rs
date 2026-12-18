//! Lower a logical strided view of an opaque PJRT buffer without host indices.
use super::*;
use crate::LayoutRef;
use stablehlo::attributes::GatherDimensionNumbersAttr;

#[cfg(feature = "xla")]
fn dims(shape: &[usize]) -> Result<Vec<i64>> {
    shape
        .iter()
        .map(|&n| i64::try_from(n).map_err(|_| invalid("view dimension exceeds i64")))
        .collect()
}

#[cfg(feature = "xla")]
pub(crate) fn view_module(
    source: &[usize],
    dtype: DType,
    layout: LayoutRef<'_>,
    dest: DType,
) -> Result<String> {
    let mut ctx = Context::new();
    let module = ModuleOp::new(&mut ctx);
    let input = tensor(&ctx, &dims(source)?, element(dtype));
    let shape = dims(layout.dims())?;
    let output = tensor(&ctx, &shape, element(dest));
    let signature = function_type(&ctx, vec![input], vec![output]);
    let (func, block) = main_func(&mut ctx, &module, signature)?;
    let x = func.arguments(&ctx)[0];
    let mut b = Lower {
        ctx: &mut ctx,
        block,
    };
    let len = crate::Shape::from(source).checked_elem_count()?;
    layout.validate_for_storage(len)?;
    let mut y = b.view(x, len, layout, &shape, dtype)?;
    if dtype != dest {
        y = emit!(b, ConvertOp, y, output);
    }
    export(&mut ctx, &module, block, vec![y])
}

impl Lower<'_> {
    pub(super) fn view(
        &mut self,
        x: Value,
        len: usize,
        layout: LayoutRef<'_>,
        shape: &[i64],
        dtype: DType,
    ) -> Result<Value> {
        let out = tensor(self.ctx, shape, element(dtype));
        let count = layout.checked_elem_count()?;
        if count == 0 {
            return Ok(self.splat(out, 0));
        }
        let n = i64::try_from(len).map_err(|_| invalid("view allocation exceeds i64"))?;
        let flat_ty = tensor(self.ctx, &[n], element(dtype));
        let flat = emit!(self, ReshapeOp, x, flat_ty);
        // Contiguous ranges and permutations of them need only a slice and
        // a transpose. Singleton axes may have arbitrary strides.
        let mut axes: Vec<_> = (0..shape.len()).collect();
        axes.sort_unstable_by_key(|&i| std::cmp::Reverse(layout.stride()[i]));
        let mut expected = 1;
        let dense = axes.iter().rev().all(|&i| {
            let ok = shape[i] == 1 || layout.stride()[i] == expected;
            expected = expected.saturating_mul(shape[i] as usize);
            ok
        });
        if dense {
            let start = layout.start_offset() as u64;
            let range = if count == len {
                flat
            } else {
                let ty = tensor(self.ctx, &[count as i64], element(dtype));
                emit!(
                    self,
                    SliceOp,
                    flat,
                    ty,
                    vec![start],
                    vec![start + count as u64],
                    vec![1]
                )
            };
            if layout.is_contiguous() {
                return Ok(emit!(self, ReshapeOp, range, out));
            }
            let ordered: Vec<_> = axes.iter().map(|&i| shape[i]).collect();
            let ty = tensor(self.ctx, &ordered, element(dtype));
            let base = emit!(self, ReshapeOp, range, ty);
            let mut perm = vec![0; axes.len()];
            for (i, &axis) in axes.iter().enumerate() {
                perm[axis] = i;
            }
            return Ok(emit!(self, TransposeOp, base, out, perm));
        }
        // Generate offset + sum(index[i] * stride[i]) on the target. Zero
        // strides implement broadcast and repeated indices support unfold.
        let ty = tensor(self.ctx, shape, ElementType::I64);
        let mut offsets = self.splat(ty, layout.start_offset() as u64);
        for (i, &step) in layout.stride().iter().enumerate() {
            if step == 0 || shape[i] == 1 {
                continue;
            }
            let index = emit!(self, IotaOp, ty, i);
            let stride = self.splat(ty, step as u64);
            let term = emit!(self, MultiplyOp, index, stride, ty);
            offsets = emit!(self, AddOp, offsets, term, ty);
        }
        let dims = GatherDimensionNumbersAttr {
            offset_dims: vec![],
            collapsed_slice_dims: vec![0],
            operand_batching_dims: vec![],
            start_indices_batching_dims: vec![],
            start_index_map: vec![0],
            index_vector_dim: shape.len() as i64,
        };
        Ok(emit!(self, GatherOp, flat, offsets, out, dims, vec![1]))
    }
}
