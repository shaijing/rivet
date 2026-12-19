use super::*;
use crate::{MatrixSide, TriangularOptions};
use rivet_pjrt::RuntimeCheck;
use stablehlo::attributes::{ArrayOfLayoutAttr, LayoutAttr};

pub(super) fn runtime_check(s: &Step) -> Option<RuntimeCheck> {
    match (s.op, &s.params) {
        (OpId::Cholesky, _) => Some(RuntimeCheck::NotPositiveDefinite),
        (
            OpId::TriangularSolve
            | OpId::TriangularSolveWithOptions
            | OpId::BatchTriangularSolve
            | OpId::BatchTriangularSolveVector,
            OpParams::Triangular { options },
        ) if !options.unit_diagonal => Some(RuntimeCheck::ZeroDiagonal),
        _ => None,
    }
}

// Shared encoding for Pliron and serialized triangular options.
impl TriangularOptions {
    pub(crate) fn flags(self) -> u8 {
        self.upper as u8
            | (self.unit_diagonal as u8) << 1
            | (self.transpose as u8) << 2
            | ((self.side == MatrixSide::Right) as u8) << 3
    }
    pub(crate) fn from_flags(bits: u8) -> Option<Self> {
        (bits < 16).then_some(Self {
            upper: bits & 1 != 0,
            unit_diagonal: bits & 2 != 0,
            transpose: bits & 4 != 0,
            side: if bits & 8 == 0 {
                MatrixSide::Left
            } else {
                MatrixSide::Right
            },
        })
    }
}

pub(super) enum CallLayout {
    Matrix { column_major: bool },
    HostFfi(String),
}

impl Lower<'_> {
    pub(super) fn ffi_call(
        &mut self,
        target: &str,
        args: Vec<Value>,
        inputs: &[usize],
        types: &[TypeHandle],
        outputs: &[usize],
        layout: CallLayout,
    ) -> Vec<Value> {
        let column_major = matches!(layout, CallLayout::Matrix { column_major: true });
        let layouts = |ranks: &[usize]| ArrayOfLayoutAttr {
            layouts: ranks
                .iter()
                .map(|&rank| LayoutAttr {
                    minor_to_major: {
                        let mut dims: Vec<_> = (0..rank as i64).rev().collect();
                        if rank >= 2 && column_major {
                            dims.swap(0, 1);
                        }
                        dims
                    },
                })
                .collect(),
        };
        let op = CustomCallOp::new(self.ctx, target.into(), args, types.to_vec(), 4);
        use pliron::builtin::attributes::{DictAttr, StringAttr};
        let config = match layout {
            CallLayout::HostFfi(config) => DictAttr::new(vec![(
                pliron::ident!("params"),
                Box::new(StringAttr::new(config)),
            )]),
            _ => DictAttr::new(vec![]),
        };
        op.set_backend_config(self.ctx, Box::new(config));
        op.set_attr_stablehlo_custom_call_operand_layouts(self.ctx, layouts(inputs));
        op.set_attr_stablehlo_custom_call_result_layouts(self.ctx, layouts(outputs));
        let ptr = op.get_operation();
        ptr.insert_at_back(self.block, self.ctx);
        (0..types.len())
            .map(|i| ptr.deref(self.ctx).get_result(i))
            .collect()
    }

    // Flatten only the two matrix dimensions. A strided slice gathers
    // the diagonal without materializing a square mask for each batch.
    pub(super) fn check_diagonal(
        &mut self,
        x: Value,
        shape: &[i64],
        d: DType,
        kind: RuntimeCheck,
    ) -> Result<()> {
        let n = shape[shape.len() - 1];
        let diag = &shape[..shape.len() - 1];
        let t = tensor(self.ctx, diag, element(d));
        let zero = self.splat(t, 0);
        let values = if shape.contains(&0) {
            zero
        } else {
            let axis = diag.len() - 1;
            let mut strides = vec![1; diag.len()];
            strides[axis] = (n + 1) as u64;
            let mut flat_shape = diag.to_vec();
            flat_shape[axis] = n.checked_mul(n).ok_or(Error::ShapeElementCountOverflow)?;
            let flat = tensor(self.ctx, &flat_shape, element(d));
            let a = emit!(self, ReshapeOp, x, flat);
            let end = flat_shape.iter().map(|&v| v as u64).collect();
            emit!(self, SliceOp, a, t, vec![0; diag.len()], end, strides)
        };
        let bad = if kind == RuntimeCheck::ZeroDiagonal {
            self.cmp(values, zero, d, Dir::Eq)?
        } else {
            // Failed Cholesky can return NaNs, for which <= is false.
            let valid = self.cmp(values, zero, d, Dir::Gt)?;
            emit!(self, NotOp, valid, valid.get_type(self.ctx))
        };
        self.check(bad, diag, kind)
    }

    pub(super) fn triangular_solve(
        &mut self,
        s: &Step,
        args: &[Value],
        shapes: &[Vec<i64>],
        d: DType,
    ) -> Result<Value> {
        let OpParams::Triangular { options: o } = s.params else {
            return Err(invalid("expected triangular options"));
        };
        if !matches!(d, DType::F32 | DType::F64) {
            return Err(invalid("triangular solve requires f32 or f64"));
        }
        let a = &shapes[s.inputs[0]];
        let b = &shapes[s.inputs[1]];
        let out = &shapes[s.results.start];
        let vector = s.op == OpId::BatchTriangularSolveVector || b.len() == 1;
        let left = o.side == MatrixSide::Left;
        let mut rhs = out.clone();
        if vector {
            rhs.insert(rhs.len() - usize::from(!left), 1);
        }
        let rank = rhs.len();
        let matrix = [&rhs[..rank - 2], &a[a.len() - 2..]].concat();
        let x = self.broadcast(args[0], a, &matrix, d)?;
        let y = self.broadcast(args[1], b, out, d)?;
        let ty = tensor(self.ctx, &rhs, element(d));
        let y = if vector {
            emit!(self, ReshapeOp, y, ty)
        } else {
            y
        };
        if let Some(kind) = runtime_check(s) {
            self.check_diagonal(x, &matrix, d, kind)?;
        }
        if rhs.contains(&0) {
            let result = tensor(self.ctx, out, element(d));
            return Ok(emit!(self, ReshapeOp, y, result));
        }
        let z = emit!(
            self,
            TriangularSolveOp,
            x,
            y,
            ty,
            TriangularSolveOptions {
                left_side: left,
                lower: !o.upper,
                unit_diagonal: o.unit_diagonal,
                transpose: if o.transpose {
                    TransposeMode::Transpose
                } else {
                    TransposeMode::None
                }
            }
        );
        Ok(if vector {
            let result = tensor(self.ctx, out, element(d));
            emit!(self, ReshapeOp, z, result)
        } else {
            z
        })
    }
}
