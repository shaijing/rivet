//! Isolated single-block regions. Local definition numbers only exist at
//! the builder boundary and never reference an enclosing SSA scope.
use crate::{
    ExecutionPlan, IrError, Op, Result,
    dialect::{ReturnOp, SourceIndex},
    function::tensor_type,
    plan::{block_plan, spec},
};
use pliron::{
    basic_block::BasicBlock,
    builtin::op_interfaces::{
        IsolatedFromAboveInterface, OneResultInterface, RegionKind as Kind, RegionKindInterface,
    },
    context::{Context, Ptr},
    derive::{op_interface_impl, pliron_attr, pliron_op},
    ident,
    linked_list::ContainsLinkedList,
    op::Op as PlironOp,
    operation::Operation,
    r#type::{TypeHandle, Typed},
    value::Value,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RegionKind {
    Checkpoint,
    Cond(usize),
    Switch(usize),
    CustomJvp(usize),
    CustomVjp(usize, bool),
    FirstOnly,
}

#[pliron_attr(name = "rivet.region_info", format, verifier = "succ")]
#[derive(Clone, PartialEq, Debug, Hash)]
struct Info {
    index: usize,
    higher: bool,
}

macro_rules! region {
    ($op:ident,$name:literal) => {
        #[pliron_op(name=$name,format,interfaces=[OneResultInterface,IsolatedFromAboveInterface],verifier="succ")]
        struct $op;
        #[op_interface_impl]
        impl RegionKindInterface for $op {
            fn get_region_kind(&self,_:usize)->Kind {Kind::SSACFG}
        }
    }
}
region!(Checkpoint, "rivet.checkpoint");
region!(Cond, "rivet.cond");
region!(Switch, "rivet.switch");
region!(CustomJvp, "rivet.custom_jvp");
region!(CustomVjp, "rivet.custom_vjp");
region!(FirstOnly, "rivet.first_order_only");

impl RegionKind {
    fn check(self, n: usize, count: usize) -> Result<()> {
        let valid = match self {
            Self::Checkpoint => n == 1 && count == 1,
            Self::Cond(_) => n >= 2 && count == 2,
            Self::Switch(_) => n >= 2 && count > 0,
            _ => n >= 2 && count == 1,
        };
        if !valid {
            return Err(IrError(format!("invalid operands or regions for {self:?}")));
        }
        Ok(())
    }
    fn verify(
        self,
        ctx: &Context,
        args: &[Value],
        ty: TypeHandle,
        bodies: &[ExecutionPlan],
    ) -> Result<()> {
        self.check(args.len(), bodies.len())?;
        let inputs = args
            .iter()
            .map(|a| spec(ctx, a.get_type(ctx)))
            .collect::<Result<Vec<_>>>()?;
        let result = spec(ctx, ty)?;
        let expected = std::slice::from_ref(&result);
        let rest = &inputs[1..];
        for body in bodies {
            let valid = match self {
                Self::Checkpoint => body.inputs == inputs && body.outputs == expected,
                Self::Cond(rank) | Self::Switch(rank) => {
                    body.inputs == rest
                        && body.outputs == expected
                        && inputs[0].dims.len() == rank
                        && result.dims.starts_with(&inputs[0].dims)
                }
                Self::CustomJvp(i) => {
                    inputs[0] == result
                        && body.inputs.iter().eq(rest.iter().chain(rest))
                        && body.outputs.get(i) == Some(&result)
                }
                Self::CustomVjp(i, _) => {
                    inputs[0] == result
                        && body.outputs == rest
                        && body.inputs.starts_with(rest)
                        && body.inputs[rest.len()..].get(i) == Some(&result)
                }
                Self::FirstOnly => {
                    inputs[0] == result
                        && body.outputs == rest
                        && body.inputs.starts_with(rest)
                        && body.inputs.len() > rest.len()
                }
            };
            if !valid {
                return Err(IrError(format!("invalid {self:?} region signature")));
            }
        }
        Ok(())
    }

    pub(crate) fn build(
        self,
        ctx: &mut Context,
        source: usize,
        operands: Vec<Value>,
        ty: TypeHandle,
        bodies: Vec<ExecutionPlan>,
    ) -> Result<Ptr<Operation>> {
        self.verify(ctx, &operands, ty, &bodies)?;
        let (info, index, higher) = match self {
            Self::Checkpoint => (Checkpoint::get_concrete_op_info(), 0, false),
            Self::Cond(rank) => (Cond::get_concrete_op_info(), rank, false),
            Self::Switch(rank) => (Switch::get_concrete_op_info(), rank, false),
            Self::CustomJvp(i) => (CustomJvp::get_concrete_op_info(), i, false),
            Self::CustomVjp(i, h) => (CustomVjp::get_concrete_op_info(), i, h),
            Self::FirstOnly => (FirstOnly::get_concrete_op_info(), 0, false),
        };
        let ptr = Operation::new(ctx, info, vec![ty], operands, vec![], bodies.len());
        ptr.deref_mut(ctx)
            .attributes
            .set(ident!("source"), SourceIndex(source));
        ptr.deref_mut(ctx)
            .attributes
            .set(ident!("region_info"), Info { index, higher });
        for (i, body) in bodies.into_iter().enumerate() {
            let region = ptr.deref(ctx).get_region(i);
            let types = body
                .inputs
                .into_iter()
                .map(|t| tensor_type(ctx, t))
                .collect();
            let block = BasicBlock::new(ctx, None, types);
            block.insert_at_front(region, ctx);
            let mut values = block.deref(ctx).arguments().collect::<Vec<_>>();
            let resolve = |values: &[Value], ids: Vec<usize>| {
                ids.into_iter()
                    .map(|id| {
                        values
                            .get(id)
                            .copied()
                            .ok_or_else(|| IrError("undefined regional SSA value".into()))
                    })
                    .collect::<Result<Vec<_>>>()
            };
            for step in body.steps {
                if step.destination != Some(values.len()) {
                    return Err(IrError("expected regional definition order".into()));
                }
                let ty = tensor_type(ctx, step.result);
                let op = step
                    .op
                    .build(ctx, step.source, resolve(&values, step.args)?, ty)?;
                op.insert_at_back(block, ctx);
                values.push(op.deref(ctx).get_result(0));
            }
            let outputs = resolve(&values, body.returns)?;
            let expected = body
                .outputs
                .into_iter()
                .map(|t| tensor_type(ctx, t))
                .collect::<Vec<_>>();
            if !outputs.iter().map(|v| v.get_type(ctx)).eq(expected) {
                return Err(IrError("region result type mismatch".into()));
            }
            Operation::new(
                ctx,
                ReturnOp::get_concrete_op_info(),
                vec![],
                outputs,
                vec![],
                0,
            )
            .insert_at_back(block, ctx);
        }
        Ok(ptr)
    }
}

pub(crate) fn decode(ctx: &Context, ptr: Ptr<Operation>) -> Result<Option<Op>> {
    let op = ptr.deref(ctx);
    if op.num_regions() == 0 && op.attributes.get::<Info>(&ident!("region_info")).is_none() {
        return Ok(None);
    }
    let &Info { index, higher } = op
        .attributes
        .get::<Info>(&ident!("region_info"))
        .ok_or_else(|| IrError("missing region information".into()))?;
    let kind = if Operation::get_op::<Checkpoint>(ptr, ctx).is_some() {
        RegionKind::Checkpoint
    } else if Operation::get_op::<Cond>(ptr, ctx).is_some() {
        RegionKind::Cond(index)
    } else if Operation::get_op::<Switch>(ptr, ctx).is_some() {
        RegionKind::Switch(index)
    } else if Operation::get_op::<CustomJvp>(ptr, ctx).is_some() {
        RegionKind::CustomJvp(index)
    } else if Operation::get_op::<CustomVjp>(ptr, ctx).is_some() {
        RegionKind::CustomVjp(index, higher)
    } else if Operation::get_op::<FirstOnly>(ptr, ctx).is_some() {
        RegionKind::FirstOnly
    } else {
        return Err(IrError("unexpected region operation".into()));
    };
    kind.check(op.operands().count(), op.num_regions())?;
    let mut bodies = vec![];
    for i in 0..op.num_regions() {
        let region = op.get_region(i).deref(ctx);
        let mut blocks = region.iter(ctx);
        let block = blocks
            .next()
            .filter(|_| blocks.next().is_none())
            .ok_or_else(|| IrError("expected a single block".into()))?
            .deref(ctx);
        let ret = block
            .iter(ctx)
            .last()
            .filter(|&p| Operation::get_op::<ReturnOp>(p, ctx).is_some())
            .ok_or_else(|| IrError("missing region return".into()))?;
        let types = ret
            .deref(ctx)
            .operands()
            .map(|v| v.get_type(ctx))
            .collect::<Vec<_>>();
        bodies.push(block_plan(ctx, &block, &types, false)?);
    }
    kind.verify(
        ctx,
        &op.operands().collect::<Vec<_>>(),
        op.get_result(0).get_type(ctx),
        &bodies,
    )?;
    Ok(Some(Op::Region(kind, bodies)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Builder, Element, Function, TensorType};
    #[test]
    fn nested_regions_round_trip() -> Result<()> {
        let t = TensorType {
            dims: vec![],
            element: Element::F64,
        };
        let mut b = Builder::new(vec![t.clone()], vec![t.clone()]);
        b.push(0, Op::Sin, &[0], t.clone())?;
        let arm = b.finish(&[1])?.definitions()?;
        let mut b = Builder::new(vec![t.clone()], vec![t.clone()]);
        b.push(
            0,
            Op::Region(RegionKind::Cond(0), vec![arm.clone(), arm]),
            &[0, 0],
            t.clone(),
        )?;
        let region = b.finish(&[1])?.definitions()?;
        let mut invalid = Builder::new(vec![t.clone()], vec![t.clone()]);
        assert!(
            invalid
                .push(
                    0,
                    Op::Region(RegionKind::Switch(1), vec![region.clone()]),
                    &[0, 0],
                    t.clone()
                )
                .is_err()
        );
        let mut b = Builder::new(vec![t.clone()], vec![t.clone()]);
        assert!(
            b.push(
                0,
                Op::Region(RegionKind::Checkpoint, vec![]),
                &[0],
                t.clone()
            )
            .is_err()
        );
        b.push(0, Op::Region(RegionKind::Checkpoint, vec![region]), &[0], t)?;
        let text = b.finish(&[1])?.text();
        let plan = Function::parse(&text)?.freeze()?;
        let Op::Region(RegionKind::Checkpoint, bodies) = &plan.steps[0].op else {
            panic!()
        };
        let Op::Region(RegionKind::Cond(0), arms) = &bodies[0].steps[0].op else {
            panic!()
        };
        assert_eq!(arms.len(), 2);
        assert!(matches!(arms[1].steps[0].op, Op::Sin));
        Ok(())
    }
}
