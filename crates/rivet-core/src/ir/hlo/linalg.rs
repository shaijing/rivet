use super::*;
use crate::{MatrixSide, TriangularOptions};
use stablehlo::attributes::{ArrayOfLayoutAttr, LayoutAttr};

// Shared encoding for Pliron attributes and the v1 CPU call's scalar operand.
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

impl Lower<'_> {
    pub(super) fn cpu_call(
        &mut self,
        target: &str,
        args: Vec<Value>,
        inputs: &[usize],
        types: &[TypeHandle],
        outputs: &[usize],
    ) -> Vec<Value> {
        let layouts = |ranks: &[usize]| ArrayOfLayoutAttr {
            layouts: ranks
                .iter()
                .map(|&rank| LayoutAttr {
                    minor_to_major: (0..rank as i64).rev().collect(),
                })
                .collect(),
        };
        let op = CustomCallOp::new(self.ctx, target.into(), args, types.to_vec(), 4);
        op.set_backend_config(
            self.ctx,
            Box::new(pliron::builtin::attributes::DictAttr::new(vec![])),
        );
        op.set_attr_stablehlo_custom_call_operand_layouts(self.ctx, layouts(inputs));
        op.set_attr_stablehlo_custom_call_result_layouts(self.ctx, layouts(outputs));
        let ptr = op.get_operation();
        ptr.insert_at_back(self.block, self.ctx);
        (0..types.len())
            .map(|i| ptr.deref(self.ctx).get_result(i))
            .collect()
    }

    pub(super) fn triangular_solve(
        &mut self,
        s: &Step,
        args: &[Value],
        shapes: &[Vec<i64>],
        d: DType,
        lowering: LoweringContext,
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
        let z = if lowering.target == LoweringTarget::Cpu {
            let scalar = tensor(self.ctx, &[], ElementType::I32);
            let flags = self.splat(scalar, o.flags().into());
            self.cpu_call(
                TRSM_TARGET,
                vec![x, y, flags],
                &[rank, rank, 0],
                &[ty],
                &[rank],
            )[0]
        } else {
            emit!(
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
            )
        };
        Ok(if vector {
            let result = tensor(self.ctx, out, element(d));
            emit!(self, ReshapeOp, z, result)
        } else {
            z
        })
    }
}
