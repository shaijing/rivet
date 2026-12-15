//! Isolated single-block regions. Local definition numbers only exist at
//! the builder boundary and never reference an enclosing SSA scope.
use crate::ir::portable::{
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
    Call,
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
    (@emit $op:ident $name:literal $($iface:ident)?) => {
        #[pliron_op(name=$name,format,interfaces=[$($iface,)? IsolatedFromAboveInterface],verifier="succ")]
        struct $op;
        #[op_interface_impl]
        impl RegionKindInterface for $op {
            fn get_region_kind(&self,_:usize)->Kind {Kind::SSACFG}
        }
    };
    (Region Scan $name:literal)=>{region!(@emit Scan $name);};
    (Region Call $name:literal)=>{region!(@emit Call $name);};
    (Region $id:ident $name:literal)=>{region!(@emit $id $name OneResultInterface);};
    ($family:ident $id:ident $name:literal)=>{};
}

macro_rules! regions {
    (plain $plain:tt typed $typed:tt packed $packed:tt
     semantic { $( $id:ident $name:literal $wire:literal $cat:ident $kernel:ident $effects:ident $route:ident, $args:expr, $results:expr;)* }
     composites $composites:tt special $special:tt) => {
        $(region!($kernel $id $wire);)*
    };
}
crate::ops::staged_operations!(regions);

impl RegionKind {
    pub const fn kind(self) -> crate::ir::portable::OpKind {
        use crate::ir::portable::OpKind as K;
        match self {
            Self::Call => K::Call,
            Self::While(_) => K::While,
            Self::Scan(_) => K::Scan,
            Self::For(_) => K::For,
            Self::Checkpoint => K::Checkpoint,
            Self::Cond(_) => K::Cond,
            Self::Switch(_) => K::Switch,
            Self::CustomJvp(_) => K::CustomJvp,
            Self::CustomVjp(..) => K::CustomVjp,
            Self::FirstOnly => K::FirstOnly,
        }
    }
    fn loop_info(self) -> Option<LoopInfo> {
        match self {
            Self::While(m) | Self::For(m) | Self::Scan(m) => Some(m),
            _ => None,
        }
    }
    fn check(self, n: usize, count: usize) -> Result<()> {
        let valid = match self {
            Self::Call => count == 1,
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
    fn verify_many(
        self,
        ctx: &Context,
        args: &[Value],
        types: &[TypeHandle],
        bodies: &[ExecutionPlan],
    ) -> Result<()> {
        self.check(args.len(), bodies.len())?;
        for body in bodies {
            body.validate()?;
        }
        if self == Self::Call {
            let inputs = args
                .iter()
                .map(|a| spec(ctx, a.get_type(ctx)))
                .collect::<Result<Vec<_>>>()?;
            let outputs = types
                .iter()
                .map(|&t| spec(ctx, t))
                .collect::<Result<Vec<_>>>()?;
            if bodies[0].inputs != inputs || bodies[0].outputs != outputs {
                return Err(IrError("invalid call signature".into()));
            }
            return Ok(());
        }
        match (self, types) {
            (_, [t]) => self.verify(ctx, args, *t, bodies),
            (Self::Scan(m), [carry, ys]) if !m.history && m.input.is_none() => {
                self.verify(ctx, args, *carry, bodies)?;
                Self::Scan(LoopInfo { history: true, ..m }).verify(ctx, args, *ys, bodies)
            }
            _ => Err(IrError("invalid region result count".into())),
        }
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
                    || !args[1].dims.is_empty()
                    || args[1].element != crate::ir::portable::Element::I64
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
                } else if !args[1].dims.is_empty()
                    || (args[1] != scalar
                        && !matches!(
                            args[1].element,
                            crate::ir::portable::Element::U8
                                | crate::ir::portable::Element::U32
                                | crate::ir::portable::Element::I16
                                | crate::ir::portable::Element::I32
                                | crate::ir::portable::Element::I64
                        ))
                    || args[2] != args[1]
                    || body.inputs != [args[1].clone(), output.clone()]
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
                Self::Call | Self::While(_) | Self::For(_) | Self::Scan(_) => unreachable!(),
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
        types: Vec<TypeHandle>,
        bodies: Vec<ExecutionPlan>,
    ) -> Result<Ptr<Operation>> {
        self.verify_many(ctx, &operands, &types, &bodies)?;
        let (info, index, higher) = match self {
            Self::Call => (Call::get_concrete_op_info(), 0, false),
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

        let ptr = Operation::new(ctx, info, types, operands, vec![], bodies.len());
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
                .iter()
                .cloned()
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
            for step in &body.steps {
                let types = body
                    .result_types(step)?
                    .into_iter()
                    .map(|ty| tensor_type(ctx, ty))
                    .collect();
                let operands = resolve(&values, step.operands.to_vec())?;
                let op = step
                    .op
                    .clone()
                    .build_many(ctx, step.source, operands, types)?;
                op.insert_at_back(block, ctx);
                values.extend(op.deref(ctx).results());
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
                    crate::ir::portable::dialect::YieldOp::get_concrete_op_info()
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
        if Operation::get_op::<Call>(ptr, ctx).is_some() {
            RegionKind::Call
        } else if Operation::get_op::<Checkpoint>(ptr, ctx).is_some() {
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
                    Operation::get_op::<crate::ir::portable::dialect::YieldOp>(p, ctx).is_some()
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
    kind.verify_many(
        ctx,
        &op.operands().collect::<Vec<_>>(),
        &op.result_types().collect::<Vec<_>>(),
        &bodies,
    )?;
    Ok(Some(Op::Region(kind, bodies)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::portable::{Builder, Element, Function, TensorType};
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
        assert!(
            b.push_many(0, scan(1024, false), &[0, 1], vec![t.clone(), t.clone()])
                .is_err()
        );
        assert_eq!(
            b.push_many(0, scan(1024, false), &[0, 1], vec![t, xs])?,
            [2, 3]
        );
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
