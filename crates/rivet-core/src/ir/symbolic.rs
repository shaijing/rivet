//! Symbolic signatures are checked before specializing the original SSA.
//! No callback or tensor data is required to infer or bind these shapes.
use super::{
    DimExpr, Primitive, Program, ShapeBindings, ShapeConstraint, ShapeExpr, TensorSpec, Trace,
    ValueType, staging::compilation,
};
use crate::{DType, Device, Error, Result, Tensor};

#[derive(Clone, Debug)]
pub struct AbstractEvaluation {
    pub value: ValueType,
    pub constraints: Vec<ShapeConstraint>,
}

fn invalid(reason: &'static str) -> Error {
    Error::InvalidArgument {
        op: "abstract_eval",
        reason,
    }
}
fn equal(a: &DimExpr, b: &DimExpr, guards: &mut Vec<ShapeConstraint>) -> Result<()> {
    if a == b {
        return Ok(());
    }
    // Static reshape sizes may be products, not just literal dimensions.
    let bindings = ShapeBindings::new();
    if let (Ok(x), Ok(y)) = (a.evaluate(&bindings), b.evaluate(&bindings)) {
        if x == y {
            return Ok(());
        }
        return Err(invalid("incompatible static dimensions"));
    }
    guards.push(ShapeConstraint::Equal(a.clone(), b.clone()));
    Ok(())
}
fn broadcast(a: &ShapeExpr, b: &ShapeExpr, guards: &mut Vec<ShapeConstraint>) -> Result<ShapeExpr> {
    let out = a.broadcast(b).map_err(compilation)?;
    for (l, r) in a.0.iter().rev().zip(b.0.iter().rev()) {
        if l != r && !matches!(l, DimExpr::Static(1)) && !matches!(r, DimExpr::Static(1)) {
            guards.push(ShapeConstraint::Broadcastable(l.clone(), r.clone()));
        }
    }
    Ok(out)
}
fn matmul(a: &ShapeExpr, b: &ShapeExpr, guards: &mut Vec<ShapeConstraint>) -> Result<ShapeExpr> {
    let (left, x) = a.0.split_at(a.0.len().saturating_sub(2));
    let (right, y) = b.0.split_at(b.0.len().saturating_sub(2));
    equal(
        x.last()
            .ok_or_else(|| invalid("matmul requires non-scalar operands"))?,
        y.first()
            .ok_or_else(|| invalid("matmul requires non-scalar operands"))?,
        guards,
    )?;
    let mut shape = broadcast(
        &ShapeExpr(left.to_vec()),
        &ShapeExpr(right.to_vec()),
        guards,
    )?;
    if let [m, _] = x {
        shape.0.push(m.clone())
    }
    if let [_, n] = y {
        shape.0.push(n.clone())
    }
    Ok(shape)
}

impl Primitive {
    /// Infer one result and the guards required to use it at runtime.
    pub fn abstract_eval(&self, inputs: &[ValueType]) -> Result<AbstractEvaluation> {
        self.infer_symbolic(inputs, None)
    }
    fn infer_symbolic(
        &self,
        inputs: &[ValueType],
        target_shape: Option<&ShapeExpr>,
    ) -> Result<AbstractEvaluation> {
        if inputs.len() != self.arity() {
            return Err(invalid("wrong operand count"));
        }
        let args = inputs
            .iter()
            .map(|x| x.as_tensor().map_err(compilation))
            .collect::<Result<Vec<_>>>()?;
        let mut constraints = vec![];
        let Some(first) = args.first() else {
            let spec = self.infer(&[])?;
            return Ok(AbstractEvaluation {
                value: ValueType::tensor(
                    spec.dtype.into(),
                    ShapeExpr::concrete(spec.shape.dims()),
                    matches!(self, Self::Scalar(..)),
                ),
                constraints,
            });
        };
        use Primitive::*;
        // The sequence axis is external to the body signature. Bind it
        // independently of the fixed per-step dimensions.
        if let Loop(l) = self
            && l.scan()
            && l.info.input.is_none()
        {
            let rank = l.info.batch_rank;
            let batch = first
                .shape
                .0
                .get(..rank)
                .ok_or_else(|| invalid("invalid batch rank"))?;
            let length = args[1]
                .shape
                .0
                .get(rank)
                .ok_or_else(|| invalid("missing scan axis"))?;
            for (i, (arg, expected)) in args.iter().zip(l.body().inputs()).enumerate() {
                let mut dims = batch.to_vec();
                if i == 1 {
                    dims.push(length.clone())
                }
                dims.extend(ShapeExpr::concrete(expected.shape.dims()).0);
                if dims.len() != arg.shape.0.len() || arg.dtype != expected.dtype.into() {
                    return Err(invalid("scan signature mismatch"));
                }
                for (a, b) in dims.iter().zip(&arg.shape.0) {
                    equal(a, b, &mut constraints)?
                }
            }
            let output = &l.body().output_specs()[usize::from(l.info.history)];
            let mut dims = batch.to_vec();
            if l.info.history {
                dims.push(length.clone())
            }
            dims.extend(ShapeExpr::concrete(output.shape.dims()).0);
            return Ok(AbstractEvaluation {
                value: ValueType::tensor(output.dtype.into(), ShapeExpr(dims), false),
                constraints,
            });
        }
        // Packed lengths and derivative directions share the concrete matrix contract.
        let factor = matches!(self, Factor(_) | FactorJvp(_) | FactorVjp(_));
        if factor
            && args
                .iter()
                .any(|arg| arg.shape.0.iter().any(|d| !matches!(d, DimExpr::Static(_))))
        {
            return Err(invalid(
                "matrix factorization requires static operand dimensions",
            ));
        }
        if factor
            || matches!(
                self,
                Loop(_)
                    | Branch(_)
                    | Remat(_)
                    | Custom(_)
                    | Index(_)
                    | IndexedAdd(_)
                    | LoopGuard
                    | LoopIndex
            )
        {
            let specs = inputs
                .iter()
                .map(|v| TensorSpec::from_abstract(v, &ShapeBindings::new(), Device::Cpu))
                .collect::<Result<Vec<_>>>()?;
            let output = self.infer(&specs.iter().collect::<Vec<_>>())?;
            return Ok(AbstractEvaluation {
                value: output.value_type(),
                constraints,
            });
        }
        let mut dtype = args.iter().find(|a| !a.weak_type).unwrap_or(first).dtype;
        for input in &args {
            if input.dtype != dtype
                && (!input.weak_type || input.dtype.differentiable() && !dtype.differentiable())
            {
                return Err(invalid("incompatible operand dtypes"));
            }
        }
        match dtype {
            super::ElementType::Bool
                if !matches!(
                    self,
                    Cast(_)
                        | Reshape(_)
                        | Permute(_)
                        | Broadcast(_)
                        | StopGradient
                        | Less
                        | Eq
                        | Ne
                        | Le
                        | Ge
                ) =>
            {
                return Err(invalid("unsupported boolean operation"));
            }
            super::ElementType::C64 | super::ElementType::C128
                if matches!(
                    self,
                    Less | Eq | Ne | Le | Ge | Atan2 | Hypot | Abs | Minimum | Maximum
                ) =>
            {
                return Err(invalid("unsupported complex operation"));
            }
            _ => {
                if let Ok(d) = DType::try_from(dtype) {
                    self.check_numeric(d)?
                }
            }
        }
        let weak_type =
            args.iter().all(|a| a.weak_type) && !matches!(self, Cast(_) | Less | Eq | Ne | Le | Ge);
        let a = &first.shape;
        let shape = match self {
            WhereCond => {
                let pair = broadcast(a, &args[1].shape, &mut constraints)?;
                broadcast(&pair, &args[2].shape, &mut constraints)?
            }
            _ if self.rule().abstract_eval == super::AbstractEvalRule::Binary => {
                broadcast(a, &args[1].shape, &mut constraints)?
            }
            _ if self.rule().abstract_eval == super::AbstractEvalRule::Matrix => {
                matmul(a, &args[1].shape, &mut constraints)?
            }
            Cast(to) => {
                dtype = (*to).into();
                a.clone()
            }
            Sum(axes, keep) | Mean(axes, keep) | Min(axes, keep) | Max(axes, keep) => {
                let mut dims = a.0.clone();
                let mut ordered = axes.clone();
                ordered.sort_unstable();
                if ordered.windows(2).any(|w| w[0] == w[1]) {
                    return Err(invalid("duplicate reduction axis"));
                }
                for i in ordered.into_iter().rev() {
                    let d = dims
                        .get(i)
                        .ok_or_else(|| invalid("invalid reduction axis"))?;
                    if !matches!(self, Sum(..)) {
                        if *d == DimExpr::Static(0) {
                            return Err(invalid("empty reduction axis"));
                        }
                        constraints.push(ShapeConstraint::AtLeast(d.clone(), 1));
                    }
                    if *keep {
                        dims[i] = 1.into()
                    } else {
                        dims.remove(i);
                    }
                }
                ShapeExpr(dims)
            }
            Permute(axes) => {
                let mut sorted = axes.clone();
                sorted.sort_unstable();
                if !sorted.iter().copied().eq(0..a.0.len()) {
                    return Err(invalid("invalid permutation"));
                }
                ShapeExpr(axes.iter().map(|&i| a.0[i].clone()).collect())
            }
            Reshape(target) => {
                let out = target_shape
                    .cloned()
                    .unwrap_or_else(|| ShapeExpr::concrete(target.dims()));
                equal(&a.elements(), &out.elements(), &mut constraints)?;
                out
            }
            Broadcast(target) => {
                let out = target_shape
                    .cloned()
                    .unwrap_or_else(|| ShapeExpr::concrete(target.dims()));
                let expanded = broadcast(a, &out, &mut constraints)?;
                if out.0.len() != expanded.0.len() {
                    return Err(invalid("invalid broadcast rank"));
                }
                for (x, y) in expanded.0.iter().zip(&out.0) {
                    equal(x, y, &mut constraints)?
                }
                out
            }
            DeviceCopy(_) => first.shape.clone(),
            _ if self.rule().abstract_eval == super::AbstractEvalRule::Preserve => a.clone(),
            _ => return Err(invalid("missing symbolic evaluation rule")),
        };
        let value = ValueType::tensor(dtype, shape, weak_type);
        Ok(AbstractEvaluation { value, constraints })
    }
}

/// A rank-specialized program with runtime dimension guards.
#[derive(Debug, Clone)]
pub struct SymbolicProgram {
    program: Program,
    shapes: Vec<ShapeExpr>,
    values: Vec<ValueType>,
    guards: Vec<ShapeConstraint>,
}

impl Program {
    /// Generalize concrete dimensions without executing the tracing callback again.
    pub fn polymorphic(
        &self,
        shapes: &[ShapeExpr],
        guards: &[ShapeConstraint],
    ) -> Result<SymbolicProgram> {
        self.polymorphic_with_targets(shapes, guards, &Default::default())
    }

    /// Explicit symbolic targets for reshape/broadcast, keyed by result ValueId.
    pub fn polymorphic_with_targets(
        &self,
        shapes: &[ShapeExpr],
        guards: &[ShapeConstraint],
        targets: &std::collections::BTreeMap<usize, ShapeExpr>,
    ) -> Result<SymbolicProgram> {
        for &id in targets.keys() {
            let step = id
                .checked_sub(self.inputs().len())
                .and_then(|i| self.body.steps.get(i));
            if !step
                .is_some_and(|s| matches!(s.op, Primitive::Reshape(_) | Primitive::Broadcast(_)))
            {
                return Err(invalid(
                    "symbolic target must name a reshape or broadcast result",
                ));
            }
        }
        if shapes.len() != self.inputs().len() {
            return Err(invalid("shape input count mismatch"));
        }
        let mut constraints = guards.to_vec();
        let mut values = vec![];
        for (s, shape) in self.inputs().iter().zip(shapes) {
            if s.shape.rank() != shape.0.len() {
                return Err(invalid("input rank mismatch"));
            }
            values.push(ValueType::tensor(s.dtype.into(), shape.clone(), false));
        }
        for step in &self.body.steps {
            let inputs = step
                .args
                .iter()
                .map(|&id| values[id].clone())
                .collect::<Vec<_>>();
            let eval = step
                .op
                .infer_symbolic(&inputs, targets.get(&values.len()))?;
            constraints.extend(eval.constraints);
            values.push(eval.value)
        }
        let p = SymbolicProgram {
            program: self.clone(),
            shapes: shapes.to_vec(),
            values,
            guards: constraints,
        };
        let binding = p.bind(self.inputs())?;
        for (&id, target) in targets {
            if target.evaluate(&binding).map_err(compilation)? != self.spec(id).shape.dims() {
                return Err(invalid("symbolic target differs from trace shape"));
            }
        }
        Ok(p)
    }
}

impl SymbolicProgram {
    pub fn values(&self) -> &[ValueType] {
        &self.values
    }
    pub fn constraints(&self) -> &[ShapeConstraint] {
        &self.guards
    }
    pub fn output_types(&self) -> Vec<ValueType> {
        self.program
            .outputs()
            .iter()
            .map(|&id| self.values[id].clone())
            .collect()
    }
    pub fn bind(&self, inputs: &[TensorSpec]) -> Result<ShapeBindings> {
        for (spec, expected) in inputs.iter().zip(self.program.inputs()) {
            if spec.dtype != expected.dtype {
                return Err(Error::DTypeMismatch {
                    lhs: spec.dtype,
                    rhs: expected.dtype,
                });
            }
            if !spec.device.same_device(&expected.device) {
                return Err(Error::DeviceMismatch);
            }
        }
        let shapes = inputs.iter().map(|s| s.shape.dims()).collect::<Vec<_>>();
        let bindings = crate::ir::portable::bind_shapes(&self.shapes, &shapes, &self.guards)
            .map_err(compilation)?;
        for v in &self.values {
            v.as_tensor()
                .and_then(|t| t.specialize(&bindings))
                .map_err(compilation)?;
        }
        Ok(bindings)
    }
    pub fn specialize(&self, inputs: &[TensorSpec]) -> Result<Program> {
        let bindings = self.bind(inputs)?;
        if inputs == self.program.inputs() {
            return Ok(self.program.clone());
        }
        let mut trace = Trace::new(inputs)?;
        for (op, group) in self.program.operations().zip(self.program.groups()) {
            let mut specs = vec![];
            let mut ops = vec![];
            for (step, &id) in group.iter().zip(&op.results) {
                let expected = TensorSpec::from_abstract(
                    &self.values[id],
                    &bindings,
                    step.spec.device.clone(),
                )?;
                let primitive = match &step.op {
                    Primitive::Loop(l) if l.scan() && l.info.input.is_none() => {
                        let mut l = l.clone();
                        l.info.limit = trace.spec(step.args[1]).shape.dims()[l.info.batch_rank];
                        Primitive::Loop(l)
                    }
                    Primitive::Reshape(_) => Primitive::Reshape(expected.shape.clone()),
                    Primitive::Broadcast(_) => Primitive::Broadcast(expected.shape.clone()),
                    op => op.clone(),
                };
                let actual = primitive
                    .infer(&step.args.iter().map(|&i| trace.spec(i)).collect::<Vec<_>>())?;
                if actual != expected {
                    return Err(invalid("symbolic result differs from concrete inference"));
                }
                ops.push(primitive);
                specs.push(actual)
            }
            if group.len() == 1 {
                trace.push(ops.remove(0), &op.operands, &specs[0])?;
            } else {
                trace.push_many(&ops, &op.operands, &specs)?;
            }
        }
        trace.finish(inputs.to_vec(), self.program.outputs())
    }
    pub fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        let specs = inputs.iter().map(TensorSpec::of).collect::<Vec<_>>();
        self.specialize(&specs)?.run(inputs)
    }
    /// Maximum byte capacity per reusable execution slot for this binding.
    pub fn memory_plan(&self, inputs: &[TensorSpec]) -> Result<Vec<usize>> {
        let b = self.bind(inputs)?;
        let (function, _) =
            Trace::copy_of(&self.program)?.finish_function(self.program.outputs())?;
        let plan = function.freeze().map_err(compilation)?;
        let mut slots = vec![0; plan.slot_count];
        for (slot, value) in plan.slots.iter().zip(&self.values) {
            if let Some(i) = slot {
                let ty = value
                    .as_tensor()
                    .and_then(|t| t.specialize(&b))
                    .map_err(compilation)?;
                let bytes = ty
                    .dims
                    .iter()
                    .try_fold(ty.element.byte_width(), |n, &d| n.checked_mul(d))
                    .ok_or(Error::ShapeElementCountOverflow)?;
                slots[*i] = slots[*i].max(bytes);
            }
        }
        Ok(slots)
    }
}
