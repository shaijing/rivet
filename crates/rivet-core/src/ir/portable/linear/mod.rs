//! A closed Pliron dialect for homogeneous maps with read-only coefficients.
//! The only public constructor for a verified function is the scoped builder.
mod frozen;
mod shape;
pub use frozen::{FrozenLinear, LinearStep, Lowered, OpenLinear};
pub use shape::{ShapeAction, shape_adjoint};
pub use transform::Rule;
#[pliron_op(name="linear.call",format,interfaces=[OneResultInterface],verifier="succ")]
struct Call;
#[pliron_attr(name = "linear.binding", format, verifier = "succ")]
#[derive(Clone, Debug, Hash, PartialEq)]
struct Binding {
    binding: usize,
    transposed: bool,
}
mod transform;

use crate::ir::portable::{
    Builder, Function, IndexData, IrError, Op, Result, TensorType, dialect::Axes,
    function::tensor_type, plan::spec,
};
use pliron::{
    builtin::op_interfaces::{NOpdsInterface, OneResultInterface},
    context::{Context, Ptr},
    derive::{pliron_attr, pliron_op},
    ident,
    op::Op as PlironOp,
    operation::Operation,
    r#type::Typed,
    value::Value,
};
use std::sync::atomic::{AtomicU64, Ordering};

macro_rules! instruction {
    ($ty:ident, $name:literal, $n:literal) => {
        #[pliron_op(name=$name, format, interfaces=[NOpdsInterface<$n>, OneResultInterface], verifier="succ")]
        struct $ty;
    };
}
instruction!(Zero, "linear.zero", 0);
instruction!(Add, "linear.add", 2);
instruction!(Scale, "linear.scale", 2);
instruction!(Left, "linear.matmul_left", 2);
instruction!(Right, "linear.matmul_right", 2);
instruction!(Neg, "linear.neg", 1);
instruction!(Cast, "linear.cast", 1);
instruction!(Reshape, "linear.reshape", 1);
instruction!(Broadcast, "linear.broadcast", 1);
instruction!(Reduce, "linear.reduce_sum", 1);
instruction!(Permute, "linear.transpose", 1);
instruction!(Gather, "linear.gather", 1);
instruction!(Scatter, "linear.scatter_add", 1);

#[pliron_attr(name = "linear.transposed", format = "$0", verifier = "succ")]
#[derive(Clone, Debug, Hash, PartialEq)]
struct Transposed(bool);

/// Coefficients and directions inhabit disjoint argument ranges.
#[derive(Clone, Copy)]
pub struct Direction(u64, Value);
#[derive(Clone, Copy)]
pub struct Residual(u64, Value);

pub struct LinearBuilder {
    owner: u64,
    builder: Builder,
    late: bool,
    residuals: Vec<TensorType>,
    inputs: Vec<TensorType>,
    outputs: Vec<TensorType>,
}

/// Only checked operations can be appended. The backing function cannot be
/// edited or parsed into this type by callers.
pub struct VerifiedLinearFunction {
    function: Function,
    residuals: Vec<TensorType>,
    inputs: Vec<TensorType>,
    outputs: Vec<TensorType>,
}

fn invalid(message: &str) -> IrError {
    IrError(format!("linear: {message}"))
}

fn extent(shape: &[usize]) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape.iter().try_fold(1usize, |n, &d| {
        n.checked_mul(d).ok_or_else(|| invalid("shape overflow"))
    })
}

fn broadcasts(from: &[usize], to: &[usize]) -> bool {
    from.len() <= to.len()
        && from
            .iter()
            .rev()
            .zip(to.iter().rev())
            .all(|(&x, &y)| x == 1 || x == y)
}

impl LinearBuilder {
    pub fn new(
        residuals: Vec<TensorType>,
        inputs: Vec<TensorType>,
        outputs: Vec<TensorType>,
    ) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let builder = Builder::new(
            residuals.iter().chain(&inputs).cloned().collect(),
            outputs.clone(),
        );
        Self {
            late: false,
            owner: NEXT.fetch_add(1, Ordering::Relaxed),
            builder,
            residuals,
            inputs,
            outputs,
        }
    }

    pub fn direction(&self, index: usize) -> Result<Direction> {
        if index >= self.inputs.len() {
            return Err(invalid("undefined direction"));
        }
        Ok(Direction(
            self.owner,
            self.builder.values[self.residuals.len() + index],
        ))
    }

    pub fn residual(&self, index: usize) -> Result<Residual> {
        if index >= self.residuals.len() {
            return Err(invalid("undefined residual"));
        }
        let value = if self.late {
            self.builder
                .function
                .entry()
                .deref(&self.builder.function.ctx)
                .get_argument(self.inputs.len() + index)
        } else {
            self.builder.values[index]
        };
        Ok(Residual(self.owner, value))
    }

    fn ty(&self, owner: u64, value: Value) -> Result<TensorType> {
        if owner != self.owner {
            return Err(invalid("value belongs to another function"));
        }
        let ctx = &self.builder.function.ctx;
        spec(ctx, value.get_type(ctx))
    }

    pub fn residual_type(&self, r: Residual) -> Result<TensorType> {
        self.ty(r.0, r.1)
    }
    pub fn direction_type(&self, x: Direction) -> Result<TensorType> {
        self.ty(x.0, x.1)
    }

    fn emit<T: PlironOp>(
        &mut self,
        args: Vec<Value>,
        ty: TensorType,
        attr: Option<Op>,
    ) -> Result<Direction> {
        let block = self.builder.function.entry();
        let ctx = &mut self.builder.function.ctx;
        let result = tensor_type(ctx, ty);
        let ptr = Operation::new(
            ctx,
            T::get_concrete_op_info(),
            vec![result],
            args,
            vec![],
            0,
        );
        if let Some(attr) = attr {
            attr.write_attributes(&mut ptr.deref_mut(ctx).attributes);
        }
        ptr.insert_at_back(block, ctx);
        let value = ptr.deref(ctx).get_result(0);
        self.builder.values.push(value);
        Ok(Direction(self.owner, value))
    }

    pub fn zero(&mut self, ty: TensorType) -> Result<Direction> {
        extent(&ty.dims)?;
        self.emit::<Zero>(vec![], ty, None)
    }

    pub fn add(&mut self, x: Direction, y: Direction) -> Result<Direction> {
        let ty = self.direction_type(x)?;
        if ty != self.direction_type(y)? {
            return Err(invalid("addition requires identical directions"));
        }
        self.emit::<Add>(vec![x.1, y.1], ty, None)
    }

    pub fn scale(&mut self, r: Residual, x: Direction) -> Result<Direction> {
        let ty = self.direction_type(x)?;
        let factor = self.ty(r.0, r.1)?;
        if factor.element != ty.element || !broadcasts(&factor.dims, &ty.dims) {
            return Err(invalid("coefficient cannot broadcast to direction"));
        }
        self.emit::<Scale>(vec![r.1, x.1], ty, None)
    }

    /// Batch axes of the direction must already be expanded.
    pub fn matmul(
        &mut self,
        r: Residual,
        x: Direction,
        left: bool,
        transpose: bool,
    ) -> Result<Direction> {
        let mut ty = self.direction_type(x)?;
        let mut factor = self.ty(r.0, r.1)?;
        let rank = ty.dims.len();
        if factor.dims.len() == 1 {
            if left {
                factor.dims.insert(0, 1)
            } else {
                factor.dims.push(1)
            }
        }
        let n = factor.dims.len();
        if rank < 2
            || n < 2
            || ty.element != factor.element
            || !broadcasts(&factor.dims[..n - 2], &ty.dims[..rank - 2])
        {
            return Err(invalid(
                "invalid matrix types or implicit direction expansion",
            ));
        }
        if transpose {
            factor.dims.swap(n - 2, n - 1);
        }
        let (contract, width) = if left {
            (factor.dims[n - 1], factor.dims[n - 2])
        } else {
            (factor.dims[n - 2], factor.dims[n - 1])
        };
        let axis = if left { rank - 2 } else { rank - 1 };
        if ty.dims[axis] != contract {
            return Err(invalid("matrix contraction mismatch"));
        }
        ty.dims[axis] = width;
        extent(&ty.dims)?;
        let args = vec![r.1, x.1];
        let value = if left {
            self.emit::<Left>(args, ty, None)?
        } else {
            self.emit::<Right>(args, ty, None)?
        };
        let op = value.1.defining_op().expect("matrix result");
        op.deref_mut(&self.builder.function.ctx)
            .attributes
            .set(ident!("transposed"), Transposed(transpose));
        Ok(value)
    }

    /// Checked unary actions. A tensor operation with no linear rule is rejected.
    pub fn apply(&mut self, op: Op, x: Direction, to: TensorType) -> Result<Direction> {
        let from = self.direction_type(x)?;
        let dims = &from.dims;
        extent(&to.dims)?;
        if !matches!(op, Op::Cast) && from.element != to.element {
            return Err(invalid("element type mismatch"));
        }
        let args = vec![x.1];
        match op {
            Op::Neg if from == to => self.emit::<Neg>(args, to, None),
            Op::Cast if from.dims == to.dims => self.emit::<Cast>(args, to, None),
            Op::Reshape if extent(dims)? == extent(&to.dims)? => {
                self.emit::<Reshape>(args, to, None)
            }
            Op::Broadcast if broadcasts(dims, &to.dims) => self.emit::<Broadcast>(args, to, None),
            Op::Permute(axes) => {
                let mut sorted = axes.clone();
                sorted.sort_unstable();
                if !sorted.into_iter().eq(0..dims.len())
                    || !axes.iter().map(|&i| dims[i]).eq(to.dims.iter().copied())
                {
                    return Err(invalid("invalid permutation"));
                }
                self.emit::<Permute>(args, to, Some(Op::Permute(axes)))
            }
            Op::Sum(axes, keep) => {
                let mut mask = vec![false; dims.len()];
                for &axis in &axes {
                    if axis >= dims.len() || mask[axis] {
                        return Err(invalid("invalid reduction axis"));
                    }
                    mask[axis] = true;
                }
                let result = dims
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &n)| if mask[i] { keep.then_some(1) } else { Some(n) });
                if !result.eq(to.dims.iter().copied()) {
                    return Err(invalid("reduction result mismatch"));
                }
                self.emit::<Reduce>(args, to, Some(Op::Sum(axes, keep)))
            }
            Op::Index(data) => {
                verify_index(&data, dims, &to.dims)?;
                if data.map.transpose {
                    self.emit::<Scatter>(args, to, Some(Op::Index(data)))
                } else {
                    self.emit::<Gather>(args, to, Some(Op::Index(data)))
                }
            }
            _ => Err(invalid("unsupported linear operation or invalid shape")),
        }
    }

    pub fn finish(self, results: &[Direction]) -> Result<VerifiedLinearFunction> {
        if results.len() != self.outputs.len() {
            return Err(invalid("wrong output count"));
        }
        let mut ids = Vec::new();
        for (&value, ty) in results.iter().zip(&self.outputs) {
            if self.direction_type(value)? != *ty {
                return Err(invalid("wrong output signature"));
            }
            ids.push(
                self.builder
                    .values
                    .iter()
                    .position(|&v| v == value.1)
                    .ok_or_else(|| invalid("unknown result"))?,
            );
        }
        let function = self.builder.finish(&ids)?;
        Ok(VerifiedLinearFunction {
            function,
            residuals: self.residuals,
            inputs: self.inputs,
            outputs: self.outputs,
        })
    }
}

fn verify_index(data: &IndexData, from: &[usize], to: &[usize]) -> Result<()> {
    let (full, selected) = if data.map.transpose {
        (to, from)
    } else {
        (from, to)
    };
    let dim = data.map.axis;
    if full != data.full
        || dim >= full.len()
        || selected.len() != full.len()
        || extent(&data.indices)? != data.bits.len()
    {
        return Err(invalid("invalid index shape"));
    }
    if data.map.select {
        let mut expected = full.to_vec();
        expected[dim] = data.bits.len();
        if selected != expected || data.indices != [data.bits.len()] {
            return Err(invalid("invalid select shape"));
        }
    } else if data.map.placement
        || selected != data.indices
        || (0..full.len()).any(|i| i != dim && selected[i] > full[i])
    {
        return Err(invalid("invalid gather shape"));
    }
    if extent(selected)? != 0 && data.bits.iter().any(|&id| id >= full[dim] as u64) {
        return Err(invalid("index out of bounds"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ty(dims: &[usize]) -> TensorType {
        TensorType {
            element: crate::ir::portable::Element::F64,
            dims: dims.to_vec(),
        }
    }

    #[test]
    fn imported_linear_roles_are_checked_before_transpose() -> Result<()> {
        let vector = ty(&[2]);
        let mut builder = LinearBuilder::new(
            vec![vector.clone()],
            vec![vector.clone()],
            vec![vector.clone()],
        );
        let scaled = builder.scale(builder.residual(0)?, builder.direction(0)?)?;
        let map = builder.finish(&[scaled])?;
        let parsed = Function::parse(&map.text())?;
        let verified = parsed.verify_linear(std::slice::from_ref(&vector))?;
        assert!(verified.transpose()?.text().contains("linear.scale"));
        assert!(parsed.verify_linear(&[]).is_err());
        assert!(parsed.verify_linear(&[ty(&[3])]).is_err());
        let affine = map.text().replace("linear.scale", "linear.add");
        assert!(Function::parse(&affine)?.verify_linear(&[vector]).is_err());
        assert!(map.lower()?.verify_linear(&[]).is_err());
        Ok(())
    }

    #[test]
    fn rejects_foreign_values_nonlinearity_and_invalid_shapes() -> Result<()> {
        let make = || LinearBuilder::new(vec![ty(&[2])], vec![ty(&[2])], vec![ty(&[2])]);
        let mut builder = make();
        let other = make();
        let x = builder.direction(0)?;
        assert!(builder.scale(other.residual(0)?, x).is_err());
        assert!(builder.add(x, other.direction(0)?).is_err());
        assert!(builder.residual(1).is_err());
        assert!(builder.direction(1).is_err());
        for op in [
            Op::Mul,
            Op::Add,
            Op::Sin,
            Op::LoopGuard,
            Op::Sum(vec![0, 0], true),
            Op::Permute(vec![1]),
        ] {
            assert!(builder.apply(op, x, ty(&[2])).is_err());
        }
        assert!(builder.apply(Op::Reshape, x, ty(&[3])).is_err());
        assert!(builder.apply(Op::Broadcast, x, ty(&[3])).is_err());
        assert!(
            builder
                .matmul(builder.residual(0)?, x, true, false)
                .is_err()
        );
        assert!(make().finish(&[x]).is_err());
        assert!(make().finish(&[]).is_err());
        let scaled = builder.scale(builder.residual(0)?, x)?;
        let map = builder.finish(&[scaled])?;
        assert!(map.text().contains("linear.scale"));
        assert!(map.transpose()?.lower()?.text().contains("rivet.mul"));
        Ok(())
    }
}
