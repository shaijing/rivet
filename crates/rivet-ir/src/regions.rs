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
    While(LoopInfo),
    For(LoopInfo),
    Scan(LoopInfo),
    Checkpoint,
    Cond(usize),
    Switch(usize),
    CustomJvp(usize),
    CustomVjp(usize, bool),
    FirstOnly,
}

/// A linear call selects one input block and optionally transposes it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LoopInfo {
    pub streams: u64,
    pub counted: bool,
    pub limit: usize,
    pub reverse: bool,
    pub history: bool,
    pub input: Option<usize>,
    pub transpose: bool,
    pub batch_rank: usize,
}

#[pliron_attr(name = "rivet.region_info", format, verifier = "succ")]
#[derive(Clone, PartialEq, Debug, Hash)]
struct Info {
    index: usize,
    higher: bool,
}

#[pliron_attr(name = "rivet.loop_info", format, verifier = "succ")]
#[derive(Clone, PartialEq, Debug, Hash)]
struct LoopAttr {
    limit: usize,
    reverse: bool,
    streams: u64,
    counted: bool,
    history: bool,
    direction: usize,
    transpose: bool,
    batch_rank: usize,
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
region!(While, "rivet.while");
region!(For, "rivet.for");
#[pliron_op(name="rivet.scan",format,interfaces=[IsolatedFromAboveInterface],verifier="succ")]
struct Scan;
#[op_interface_impl]
impl RegionKindInterface for Scan {
    fn get_region_kind(&self, _: usize) -> Kind {
        Kind::SSACFG
    }
}

// The definition API numbers individual values. Adjacent projections of
// one scan share the operation and its isolated body in Pliron.
pub(crate) fn pair_scan(
    ctx: &Context,
    block: Ptr<BasicBlock>,
    op: &Op,
    args: &[Value],
    ty: TypeHandle,
    source: usize,
) -> Result<Option<Value>> {
    let Op::Region(RegionKind::Scan(m), bodies) = op else {
        return Ok(None);
    };
    if !m.history || m.input.is_some() {
        return Ok(None);
    }
    let Some(prev) = block.deref(ctx).get_tail() else {
        return Ok(None);
    };
    if Operation::get_op::<Scan>(prev, ctx).is_none()
        || prev.deref(ctx).get_num_results() != 1
        || !prev.deref(ctx).operands().eq(args.iter().copied())
    {
        return Ok(None);
    }
    let Some(Op::Region(RegionKind::Scan(first), other)) = decode(ctx, prev)? else {
        return Ok(None);
    };
    if first.history
        || (LoopInfo {
            history: true,
            ..first
        }) != *m
        || other != *bodies
    {
        return Ok(None);
    }
    RegionKind::Scan(*m).verify(ctx, args, ty, bodies)?;
    Operation::push_result(prev, ctx, ty);
    prev.deref_mut(ctx)
        .attributes
        .set(ident!("history_source"), SourceIndex(source));
    Ok(Some(prev.deref(ctx).get_result(1)))
}

pub(crate) fn projections(
    ctx: &Context,
    ptr: Ptr<Operation>,
    source: usize,
) -> Result<Vec<(usize, Op, Value)>> {
    let op = Op::decode(ctx, ptr)?;
    let raw = ptr.deref(ctx);
    let mut results = vec![];
    if raw.get_num_results() == 2 {
        let Op::Region(RegionKind::Scan(m), body) = &op else {
            return Err(IrError("expected a scan".into()));
        };
        let second = raw
            .attributes
            .get::<SourceIndex>(&ident!("history_source"))
            .ok_or_else(|| IrError("missing scan result source".into()))?
            .0;
        let kind = RegionKind::Scan(LoopInfo {
            history: true,
            ..*m
        });
        let y = raw.get_result(1);
        kind.verify(
            ctx,
            &raw.operands().collect::<Vec<_>>(),
            y.get_type(ctx),
            body,
        )?;
        results.push((second, Op::Region(kind, body.clone()), y));
    }
    results.insert(0, (source, op, raw.get_result(0)));
    Ok(results)
}
region!(Checkpoint, "rivet.checkpoint");
region!(Cond, "rivet.cond");
region!(Switch, "rivet.switch");
region!(CustomJvp, "rivet.custom_jvp");
region!(CustomVjp, "rivet.custom_vjp");
region!(FirstOnly, "rivet.first_order_only");

impl RegionKind {
    fn loop_info(self) -> Option<LoopInfo> {
        match self {
            Self::While(m) | Self::For(m) | Self::Scan(m) => Some(m),
            _ => None,
        }
    }
    fn check(self, n: usize, count: usize) -> Result<()> {
        let valid = match self {
            Self::While(m) => n == 1 + usize::from(m.input.is_some()) && count == 2,
            Self::For(m) if m.counted => n >= 2 + usize::from(m.input.is_some()) && count == 1,
            Self::For(m) => n == 3 + usize::from(m.input.is_some()) && count == 1,
            Self::Scan(m) => n >= 2 + usize::from(m.input.is_some()) && count == 1,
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
        if let Some(m) = self.loop_info() {
            let err = || IrError("invalid loop signature".into());
            let rank = m.batch_rank;
            if rank > 64 || (rank < 64 && (m.streams >> rank) != 0) {
                return Err(err());
            }
            let batch = inputs[0].dims.get(..rank).ok_or_else(err)?;
            let mut args = inputs.clone();
            for t in &mut args {
                if !t.dims.starts_with(batch) {
                    return Err(err());
                }
                t.dims.drain(..rank);
            }
            let seed = m
                .input
                .map(|_| args.pop().expect("verified direction operand"));
            let mut output = args[0].clone();
            let mut scalar = output.clone();
            scalar.dims.clear();
            let body = bodies.last().expect("verified loop body");
            if body.outputs.first() != Some(&output) || (m.transpose && seed.is_none()) {
                return Err(err());
            }
            if m.counted {
                if !matches!(self, Self::For(_))
                    || m.history
                    || m.reverse
                    || m.input == Some(1)
                    || args[1] != scalar
                    || body.inputs != args
                    || body.outputs.len() != 1
                {
                    return Err(err());
                }
            } else if matches!(self, Self::Scan(_)) {
                if body.outputs.len() != 2 || args[1].dims.first() != Some(&m.limit) {
                    return Err(err());
                }
                let mut step = args.clone();
                step[1].dims.remove(0);
                if body.inputs != step {
                    return Err(err());
                }
                if m.history {
                    output = body.outputs[1].clone();
                    output.dims.insert(0, m.limit);
                }
            } else {
                if m.reverse
                    || m.history
                    || m.input.is_some_and(|i| i != 0)
                    || body.outputs.len() != 1
                {
                    return Err(err());
                }
                if matches!(self, Self::While(_)) {
                    if bodies[0].inputs != args
                        || bodies[0].outputs != [scalar]
                        || body.inputs != args
                    {
                        return Err(err());
                    }
                } else if args[1] != scalar
                    || args[2] != scalar
                    || body.inputs != [scalar, output.clone()]
                {
                    return Err(err());
                }
            }
            if let Some(i) = m.input {
                let mut d = args.get(i).ok_or_else(err)?.clone();
                if m.transpose {
                    std::mem::swap(&mut d, &mut output)
                }
                if seed != Some(d) {
                    return Err(err());
                }
            }
            output.dims.splice(..0, batch.iter().copied());
            return if result == output { Ok(()) } else { Err(err()) };
        }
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
                Self::While(_) | Self::For(_) | Self::Scan(_) => unreachable!(),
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
            Self::While(m) => (While::get_concrete_op_info(), m.limit, m.reverse),
            Self::For(m) => (For::get_concrete_op_info(), m.limit, m.reverse),
            Self::Scan(m) => (Scan::get_concrete_op_info(), m.limit, m.reverse),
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
        if let Some(m) = self.loop_info() {
            ptr.deref_mut(ctx).attributes.set(
                ident!("loop_info"),
                LoopAttr {
                    limit: index,
                    reverse: higher,
                    streams: m.streams,
                    counted: m.counted,
                    history: m.history,
                    direction: m.input.map_or(0, |i| i + 1),
                    transpose: m.transpose,
                    batch_rank: m.batch_rank,
                },
            );
        } else {
            ptr.deref_mut(ctx)
                .attributes
                .set(ident!("region_info"), Info { index, higher });
        }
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
                let operands = resolve(&values, step.args)?;
                if let Some(y) = pair_scan(ctx, block, &step.op, &operands, ty, step.source)? {
                    values.push(y);
                    continue;
                }
                let op = step.op.build(ctx, step.source, operands, ty)?;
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
                if self.loop_info().is_some() {
                    crate::dialect::YieldOp::get_concrete_op_info()
                } else {
                    ReturnOp::get_concrete_op_info()
                },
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
    let kind = if let Some(&LoopAttr {
        limit,
        reverse,
        streams,
        counted,
        history,
        direction,
        transpose,
        batch_rank,
    }) = op.attributes.get::<LoopAttr>(&ident!("loop_info"))
    {
        let m = LoopInfo {
            streams,
            counted,
            limit,
            reverse,
            history,
            input: direction.checked_sub(1),
            transpose,
            batch_rank,
        };
        if Operation::get_op::<While>(ptr, ctx).is_some() {
            RegionKind::While(m)
        } else if Operation::get_op::<For>(ptr, ctx).is_some() {
            RegionKind::For(m)
        } else if Operation::get_op::<Scan>(ptr, ctx).is_some() {
            RegionKind::Scan(m)
        } else {
            return Err(IrError("unexpected loop operation".into()));
        }
    } else {
        let &Info { index, higher } = op
            .attributes
            .get::<Info>(&ident!("region_info"))
            .ok_or_else(|| IrError("missing region information".into()))?;
        if Operation::get_op::<Checkpoint>(ptr, ctx).is_some() {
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
        }
    };
    if op.get_num_results() != 1
        && !(op.get_num_results() == 2
            && matches!(kind,RegionKind::Scan(m) if !m.history&&m.input.is_none()))
    {
        return Err(IrError("invalid region result count".into()));
    }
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
            .filter(|&p| {
                if kind.loop_info().is_some() {
                    Operation::get_op::<crate::dialect::YieldOp>(p, ctx).is_some()
                } else {
                    Operation::get_op::<ReturnOp>(p, ctx).is_some()
                }
            })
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
    fn scan_pair_round_trip_and_signature_checks() -> Result<()> {
        let t = TensorType {
            dims: vec![],
            element: Element::F64,
        };
        let xs = TensorType {
            dims: vec![1024],
            element: Element::F64,
        };
        let sig = vec![t.clone(), xs.clone()];
        let mut body = Builder::new(vec![t.clone(), t.clone()], vec![t.clone(), t.clone()]);
        body.push(0, Op::Add, &[0, 1], t.clone())?;
        let body = body.finish(&[2, 2])?.definitions()?;
        let scan = |limit, history| {
            Op::Region(
                RegionKind::Scan(LoopInfo {
                    limit,
                    history,
                    ..Default::default()
                }),
                vec![body.clone()],
            )
        };
        let mut b = Builder::new(sig.clone(), sig);
        assert!(b.push(0, scan(1, false), &[0, 1], t.clone()).is_err());
        b.push(0, scan(1024, false), &[0, 1], t.clone())?;
        assert!(b.push(1, scan(1024, true), &[0, 1], t).is_err());
        b.push(1, scan(1024, true), &[0, 1], xs)?;
        let p = b.finish(&[2, 3])?;
        let text = p.text();
        assert_eq!(text.matches("rivet.scan").count(), 1);
        assert_eq!(text.matches("rivet.yield").count(), 1);
        let parsed = Function::parse(&text)?;
        assert_eq!(p.definitions()?, parsed.definitions()?);
        assert_eq!(parsed.freeze()?.returns.len(), 2);
        Ok(())
    }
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
