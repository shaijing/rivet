use super::{Builder, Definition, invalid};
use crate::{
    DiffValue, Error, OpParams, OpScalar, Result, Shape, Tensor, TensorElement, TransformFrame,
    tensor::ops::Eager,
};

pub(crate) trait IrRegistration {
    type Ir;
    const DEFINITION: Option<Definition>;
}
pub(crate) trait IrRule<Op: Eager<I, P>, I, P> {
    fn apply_ir(op: Op, inputs: I, params: P, frame: TransformFrame) -> Result<Op::Output>;
}

pub(crate) struct Unsupported;
impl<Op: Eager<I, P>, I, P> IrRule<Op, I, P> for Unsupported {
    fn apply_ir(op: Op, _: I, _: P, _: TransformFrame) -> Result<Op::Output> {
        Err(Error::Ir(format!(
            "unsupported primitive {}",
            op.id().name()
        )))
    }
}

pub(crate) trait Encode<P> {
    fn encode(p: P) -> Result<OpParams>;
}
pub(crate) struct Direct<C>(std::marker::PhantomData<C>);
impl<'a, Op, P, C, const N: usize> IrRule<Op, [&'a Tensor; N], P> for Direct<C>
where
    Op: Eager<[&'a Tensor; N], P>,
    Op::Output: DiffValue,
    C: Encode<P>,
{
    fn apply_ir(
        op: Op,
        inputs: [&'a Tensor; N],
        p: P,
        frame: TransformFrame,
    ) -> Result<Op::Output> {
        let result = Builder::emit(frame, op.id(), &inputs, C::encode(p)?)?;
        Op::Output::from_tensors(result)
    }
}

fn axis(n: usize) -> Result<isize> {
    n.try_into().map_err(|_| invalid("axis exceeds isize"))
}
macro_rules! codec {
    ($name:ident,$t:ty,|$p:ident| $body:expr) => {
        pub(crate) struct $name;
        impl Encode<$t> for $name {
            fn encode($p: $t) -> Result<OpParams> {
                Ok($body)
            }
        }
    };
}
codec!(Offset, isize, |p| OpParams::Offset(p));
codec!(Narrow, (usize, usize, usize), |p| OpParams::Narrow {
    dim: axis(p.0)?,
    start: p.1,
    len: p.2
});
codec!(PadAxis, (usize, usize, usize), |p| OpParams::PadAxis {
    dim: axis(p.0)?,
    left: p.1,
    right: p.2
});
codec!(Triangle, (bool, bool), |p| OpParams::Triangular {
    options: crate::TriangularOptions {
        upper: p.0,
        unit_diagonal: p.1,
        ..Default::default()
    }
});
codec!(Triangular, crate::TriangularOptions, |p| {
    OpParams::Triangular { options: p }
});
codec!(Plain, (), |_p| OpParams::None);
codec!(Axis, usize, |p| OpParams::Dim(axis(p)?));
codec!(Dims, &[usize], |p| OpParams::Dims(
    p.iter().copied().map(axis).collect::<Result<_>>()?
));
codec!(TwoAxes, (usize, usize), |p| OpParams::Dims(vec![
    axis(p.0)?,
    axis(p.1)?
]));
codec!(Stats, (&[isize], bool, usize), |p| OpParams::Stats {
    dims: p.0.to_vec(),
    keepdim: p.1,
    correction: p.2
});
codec!(Reduce, (&[isize], bool), |p| OpParams::DimsKeep {
    dims: p.0.to_vec(),
    keepdim: p.1
});
codec!(InferShape, &[i128], |p| OpParams::Shape(p.to_vec()));
codec!(Affine, (f64, f64), |p| OpParams::Affine {
    mul: p.0,
    add: p.1
});
codec!(Float, f64, |p| OpParams::Scalar(OpScalar::F64(p)));
codec!(Cast, crate::DType, |p| OpParams::DType(p));
pub(crate) struct ShapeArg;
impl<S: Into<Shape>> Encode<S> for ShapeArg {
    fn encode(p: S) -> Result<OpParams> {
        Ok(OpParams::Shape(
            p.into().dims().iter().map(|&n| n as i128).collect(),
        ))
    }
}
pub(crate) struct Scalar;
impl<S: TensorElement> Encode<S> for Scalar {
    fn encode(p: S) -> Result<OpParams> {
        Ok(OpParams::Scalar(OpScalar::new(p)?))
    }
}

// Emit the replay call with its original Rust types. In particular scalar
// integers never travel through f64, and replay always re-enters bind.
macro_rules! replay {
    (Plain,$op:expr,$xs:expr,$p:expr) => {
        crate::bind($op, $xs, ())
    };
    (Scalar,$op:expr,$xs:expr,$p:expr) => {{
        let crate::OpParams::Scalar(s) = $p else {
            return Err(crate::ir::invalid("expected scalar"));
        };
        crate::tensor::ops::with_op_scalar!(*s, |v| crate::bind($op, $xs, v))
    }};
    (Float,$op:expr,$xs:expr,$p:expr) => {{
        let crate::OpParams::Scalar(crate::OpScalar::F64(v)) = $p else {
            return Err(crate::ir::invalid("expected float"));
        };
        crate::bind($op, $xs, *v)
    }};
    (Affine,$op:expr,$xs:expr,$p:expr) => {{
        let crate::OpParams::Affine { mul, add } = $p else {
            return Err(crate::ir::invalid("expected affine"));
        };
        crate::bind($op, $xs, (*mul, *add))
    }};
    (Axis,$op:expr,$xs:expr,$p:expr) => {{
        let crate::OpParams::Dim(v) = $p else {
            return Err(crate::ir::invalid("expected axis"));
        };
        crate::bind($op, $xs, *v as usize)
    }};
    (Dims,$op:expr,$xs:expr,$p:expr) => {{
        let crate::OpParams::Dims(v) = $p else {
            return Err(crate::ir::invalid("expected axes"));
        };
        let dims: Vec<_> = v.iter().map(|&n| n as usize).collect();
        crate::bind($op, $xs, dims.as_slice())
    }};
    (Offset,$op:expr,$xs:expr,$p:expr) => {{
        let crate::OpParams::Offset(d) = $p else {
            return Err(crate::ir::invalid("expected offset"));
        };
        crate::bind($op, $xs, *d)
    }};
    (Narrow,$op:expr,$xs:expr,$p:expr) => {{
        let crate::OpParams::Narrow { dim, start, len } = $p else {
            return Err(crate::ir::invalid("expected narrow"));
        };
        crate::bind($op, $xs, (*dim as usize, *start, *len))
    }};
    (PadAxis,$op:expr,$xs:expr,$p:expr) => {{
        let crate::OpParams::PadAxis { dim, left, right } = $p else {
            return Err(crate::ir::invalid("expected padding"));
        };
        crate::bind($op, $xs, (*dim as usize, *left, *right))
    }};
    (Triangle,$op:expr,$xs:expr,$p:expr) => {{
        let crate::OpParams::Triangular { options } = $p else {
            return Err(crate::ir::invalid("expected triangle options"));
        };
        crate::bind($op, $xs, (options.upper, options.unit_diagonal))
    }};
    (Triangular,$op:expr,$xs:expr,$p:expr) => {{
        let crate::OpParams::Triangular { options } = $p else {
            return Err(crate::ir::invalid("expected triangular options"));
        };
        crate::bind($op, $xs, *options)
    }};
    (Stats,$op:expr,$xs:expr,$p:expr) => {{
        let crate::OpParams::Stats {
            dims,
            keepdim,
            correction,
        } = $p
        else {
            return Err(crate::ir::invalid("expected statistical reduction"));
        };
        crate::bind($op, $xs, (dims.as_slice(), *keepdim, *correction))
    }};
    (Reduce,$op:expr,$xs:expr,$p:expr) => {{
        let crate::OpParams::DimsKeep { dims, keepdim } = $p else {
            return Err(crate::ir::invalid("expected reduction"));
        };
        crate::bind($op, $xs, (dims.as_slice(), *keepdim))
    }};
    (TwoAxes,$op:expr,$xs:expr,$p:expr) => {{
        let crate::OpParams::Dims(v) = $p else {
            return Err(crate::ir::invalid("expected transpose axes"));
        };
        let [a, b] = v[..] else {
            return Err(crate::ir::invalid("expected two axes"));
        };
        crate::bind($op, $xs, (a as usize, b as usize))
    }};
    (ShapeArg,$op:expr,$xs:expr,$p:expr) => {{
        let crate::OpParams::Shape(v) = $p else {
            return Err(crate::ir::invalid("expected shape"));
        };
        crate::bind($op, $xs, v.iter().map(|&n| n as usize).collect::<Vec<_>>())
    }};
    (InferShape,$op:expr,$xs:expr,$p:expr) => {{
        let crate::OpParams::Shape(v) = $p else {
            return Err(crate::ir::invalid("expected shape"));
        };
        crate::bind($op, $xs, v.as_slice())
    }};
    (Cast,$op:expr,$xs:expr,$p:expr) => {{
        let crate::OpParams::DType(t) = $p else {
            return Err(crate::ir::invalid("expected dtype"));
        };
        crate::bind($op, $xs, *t)
    }};
}
pub(crate) use replay;

// The same declaration provides a Pliron operation, a typed tracing rule
// and a typed replay entry. Unsupported signatures still bind in eager mode.
macro_rules! declare {
    ($id:ident $arity:ident $n:tt $out:ident []) => {
        impl crate::ir::IrRegistration for crate::primitives::$id {
            type Ir = crate::ir::rules::Unsupported;
            const DEFINITION: Option<crate::ir::Definition> = None;
        }
    };
    ($id:ident Fixed($n:literal) $out:ident [$codec:ident $wire:literal]) => {
        #[pliron::derive::pliron_op(
            name = $wire, format,
            interfaces = [NOpdsInterface<$n>, NResultsInterface<{crate::ir::declare!(@count $out)}>],
            verifier = "succ"
        )]
        pub(crate) struct $id;

        impl crate::ir::IrRegistration for crate::primitives::$id {
            type Ir = crate::ir::rules::Direct<crate::ir::rules::$codec>;
            const DEFINITION: Option<crate::ir::Definition> = Some(crate::ir::Definition {
                name: $wire,
                build: |ctx, types, args| {
                    use pliron::op::Op;
                    pliron::operation::Operation::new(
                        ctx, $id::get_concrete_op_info(), types, args, vec![], 0,
                    )
                },
                replay: |args, _params| {
                    let xs: [&crate::Tensor; $n] = args.try_into()
                        .map_err(|_| crate::ir::invalid("wrong operand count"))?;
                    let out = crate::ir::rules::replay!($codec, crate::primitives::$id, xs, _params)?;
                    Ok(crate::DiffValue::tensors(&out))
                },
            });
        }
    };
    (@count Tensor) => { 1 };
    (@count Pair) => { 2 };
    (@count Triple) => { 3 };
}
pub(crate) use declare;
