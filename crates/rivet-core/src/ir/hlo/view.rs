//! Lower a logical strided view of an opaque PJRT buffer without host indices.

use stablehlo::attributes::GatherDimensionNumbersAttr;

use crate::LayoutRef;
use crate::ir::hlo::*;

pub(super) fn dims(shape: &[usize]) -> Result<Vec<i64>> {
    shape
        .iter()
        .map(|&n| i64::try_from(n).map_err(|_| invalid("view dimension exceeds i64")))
        .collect()
}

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
    let len = crate::Shape::from(source).checked_elem_count()?;
    layout.validate_for_storage(len)?;
    let mut args = vec![input];
    if crate::backend::xla::needs_offset(layout, len) {
        args.push(tensor(&ctx, &[], ElementType::I64));
    }
    let signature = function_type(&ctx, args, vec![output]);
    let (func, block) = main_func(&mut ctx, &module, signature)?;
    let args = func.arguments(&ctx);
    let mut b = Lower {
        status: None,
        ctx: &mut ctx,
        block,
    };
    let mut y = b.input_view(args[0], len, layout, &shape, dtype, args.get(1).copied())?;
    if dtype != dest {
        y = b.cast(y, dtype, dest, output);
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
        self.input_view(x, len, layout, shape, dtype, None)
    }

    pub(super) fn input_view(
        &mut self,
        x: Value,
        len: usize,
        layout: LayoutRef<'_>,
        shape: &[i64],
        dtype: DType,
        offset: Option<Value>,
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
            let range = if count == len {
                flat
            } else {
                let ty = tensor(self.ctx, &[count as i64], element(dtype));
                if let Some(start) = offset {
                    emit!(
                        self,
                        DynamicSliceOp,
                        flat,
                        vec![start],
                        ty,
                        vec![count as i64]
                    )
                } else {
                    let start = layout.start_offset() as u64;
                    emit!(
                        self,
                        SliceOp,
                        flat,
                        ty,
                        vec![start],
                        vec![start + count as u64],
                        vec![1]
                    )
                }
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
        let mut offsets = match offset {
            Some(start) => emit!(self, BroadcastInDimOp, start, ty, vec![]),
            None => self.splat(ty, layout.start_offset() as u64),
        };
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

impl Lower<'_> {
    pub(super) fn axis_slice(
        &mut self,
        x: Value,
        d: DType,
        axis: usize,
        start: i64,
        len: i64,
    ) -> Value {
        let dims = x
            .get_type(self.ctx)
            .deref(self.ctx)
            .downcast_ref::<TensorType>()
            .expect("ranked tensor")
            .dimensions
            .clone();
        self.range(x, &dims, axis, start, start + len, d)
    }
}

impl Lower<'_> {
    pub(super) fn diagonal(
        &mut self,
        s: &Step,
        x: Value,
        spec: &TensorSpec,
        out: TypeHandle,
    ) -> Result<Value> {
        let shape = spec.dims();
        let d = spec.dtype;
        let (offset, a, b) = match s.params {
            OpParams::Diagonal { offset, dim1, dim2 } => (
                offset,
                crate::tensor::resolve_axis(dim1, shape.len())?,
                crate::tensor::resolve_axis(dim2, shape.len())?,
            ),
            OpParams::Offset(offset) => (offset, 0, 1),
            _ => return Err(invalid("expected diagonal axes")),
        };
        let row = if offset < 0 { offset.unsigned_abs() } else { 0 };
        let col = if offset > 0 { offset as usize } else { 0 };
        if shape.len() == 1 {
            let n = shape[0];
            if n == 0 {
                return Ok(self.splat(out, 0));
            }
            let square = tensor(self.ctx, &[n as i64, n as i64], element(d));
            let values = emit!(self, BroadcastInDimOp, x, square, vec![0]);
            let indices = tensor(self.ctx, &[n as i64, n as i64], ElementType::I64);
            let i = emit!(self, IotaOp, indices, 0);
            let j = emit!(self, IotaOp, indices, 1);
            let mask = self.cmp(i, j, DType::I64, Dir::Eq)?;
            let zero = self.splat(square, 0);
            let y = emit!(self, SelectOp, mask, values, zero, square);
            return self.padding(
                y,
                &[n as i64, n as i64],
                d,
                out,
                &OpParams::Pad {
                    padding: vec![(row, col), (col, row)],
                    mode: crate::PadMode::Zero,
                },
            );
        }
        let width = shape[a]
            .saturating_sub(row)
            .min(shape[b].saturating_sub(col));
        if width == 0 || shape.contains(&0) {
            return Ok(self.splat(out, 0));
        }
        let base = crate::Layout::contiguous(shape);
        let start = row * base.stride()[a] + col * base.stride()[b];
        let mut strides = base.stride().to_vec();
        let mut dims = shape.to_vec();
        for i in [a.max(b), a.min(b)] {
            dims.remove(i);
            strides.remove(i);
        }
        dims.push(width);
        strides.push(base.stride()[a] + base.stride()[b]);
        let layout = crate::Layout::new(dims.clone().into(), strides, start)?;
        let shape = dims.iter().map(|&n| n as i64).collect::<Vec<_>>();
        let y = self.view(
            x,
            spec.shape.checked_elem_count()?,
            layout.as_ref(),
            &shape,
            d,
        )?;
        if s.op == OpId::Trace {
            self.reduce(y, &shape, d, &[shape.len() - 1], OpId::Sum)
        } else {
            Ok(y)
        }
    }
}
