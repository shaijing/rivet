//! Operation-level access to the same immutable SSA used by the interpreter.
//! Value IDs are local to a block. They are never physical storage slots.
use super::{FrozenProgram, Program, TensorSpec, compilation, tensor_type};
use crate::ir::portable::{Builder, ExecutionPlan, Function, Op, RegionKind};
pub use crate::ir::portable::{OpId, Producer, ValueId};
use crate::{Error, Result};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OperationInfo {
    pub kind: crate::OpKind,
    pub name: &'static str,
    pub operands: Vec<ValueId>,
    pub results: Vec<ValueId>,
    pub source: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValueInfo {
    pub spec: TensorSpec,
    pub ty: crate::ir::ValueType,
    pub producer: Producer,
}

impl Program {
    pub fn operations(&self) -> impl ExactSizeIterator<Item = &OperationInfo> {
        self.execution.operations()
    }
    pub fn values(&self) -> Vec<ValueInfo> {
        self.execution.values()
    }
}

struct Call {
    body: FrozenProgram,
    operands: Vec<ValueId>,
    outputs: Vec<usize>,
}

/// Compose verified CPU programs using one closed region per call.
/// Arguments occupy IDs 0..inputs.len(). Results follow in declaration order.
pub struct FrozenBuilder {
    inputs: usize,
    specs: Vec<TensorSpec>,
    calls: Vec<Call>,
}

fn invalid(reason: &'static str) -> Error {
    Error::InvalidArgument {
        op: "frozen_builder",
        reason,
    }
}

impl FrozenBuilder {
    pub fn new(inputs: &[TensorSpec]) -> Result<Self> {
        for input in inputs {
            tensor_type(input)?;
        }
        Ok(Self {
            inputs: inputs.len(),
            specs: inputs.to_vec(),
            calls: vec![],
        })
    }

    /// Select result positions in the callee's flattened return list. None
    /// keeps every result. An empty list executes the call for effects only.
    pub fn call(
        &mut self,
        body: &FrozenProgram,
        operands: &[ValueId],
        outputs: Option<&[usize]>,
    ) -> Result<Vec<ValueId>> {
        if body.inputs().len() != operands.len()
            || operands
                .iter()
                .zip(body.inputs())
                .any(|(&id, s)| self.specs.get(id) != Some(s))
        {
            return Err(invalid("call operand signature mismatch"));
        }
        body.definitions()?;
        let all = body.output_specs();
        let outputs = outputs.map_or_else(|| (0..all.len()).collect::<Vec<_>>(), |s| s.to_vec());
        if outputs.iter().any(|&i| i >= all.len()) {
            return Err(invalid("unknown call result"));
        }
        let first = self.specs.len();
        self.specs.extend(outputs.iter().map(|&i| all[i].clone()));
        self.calls.push(Call {
            body: body.clone(),
            operands: operands.to_vec(),
            outputs,
        });
        Ok((first..self.specs.len()).collect())
    }

    /// Freeze a snapshot. Later appends do not change existing snapshots.
    pub fn finish(&self, outputs: &[ValueId]) -> Result<FrozenProgram> {
        if outputs.iter().any(|&i| i >= self.specs.len()) {
            return Err(invalid("unknown output value"));
        }
        let mut b = Builder::new(
            self.specs[..self.inputs]
                .iter()
                .map(tensor_type)
                .collect::<Result<_>>()?,
            vec![],
        );
        for (source, call) in self.calls.iter().enumerate() {
            let original = call.body.definitions()?;
            let mut body = (**original).clone();
            body.outputs = call
                .outputs
                .iter()
                .map(|&i| original.outputs[i].clone())
                .collect();
            body.returns = call.outputs.iter().map(|&i| original.returns[i]).collect();
            let types = body.outputs.clone();
            b.push_many(
                source,
                Op::Region(RegionKind::Call, vec![body]),
                &call.operands,
                types,
            )
            .map_err(compilation)?;
        }
        FrozenProgram::lower(&b.finish_inferred(outputs).map_err(compilation)?)
    }
}

// Transform passes operate on the callee definitions. Remap every result
// independently, including repeated returns, without adding identity ops.
pub(super) fn inline_calls(plan: &ExecutionPlan) -> Result<Function> {
    fn append(
        b: &mut Builder,
        p: &ExecutionPlan,
        mut ids: Vec<ValueId>,
        source: &mut usize,
    ) -> Result<Vec<ValueId>> {
        for op in &p.steps {
            let operands = op.operands.iter().map(|&i| ids[i]).collect::<Vec<_>>();
            let results = if let Op::Region(RegionKind::Call, regions) = &op.op {
                append(b, &regions[0], operands, source)?
            } else {
                let types = p.result_types(op).map_err(compilation)?;
                let results = b
                    .push_many(*source, op.op.clone(), &operands, types)
                    .map_err(compilation)?;
                *source += 1;
                results
            };
            ids.extend(results);
        }
        Ok(p.returns.iter().map(|&id| ids[id]).collect())
    }
    let mut b = Builder::new(plan.inputs.clone(), plan.outputs.clone());
    let mut source = 0;
    let outputs = append(&mut b, plan, (0..plan.inputs.len()).collect(), &mut source)?;
    b.finish(&outputs).map_err(compilation)
}
