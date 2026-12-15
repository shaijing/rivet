//! Native kernels for straight-line spans and closed loop regions. The host
//! owns the trip counter, runtime checks, and per-invocation residual tape.
use super::{CompiledProgram, KernelSource, Primitive, Program};
use crate::{Result, Tensor, ir::loops::Loop};
use std::collections::BTreeSet;

enum Action {
    Kernel(CompiledProgram),
    Loop(Loop),
}

struct Stage {
    inputs: Vec<usize>,
    outputs: Vec<usize>,
    action: Action,
}

pub(super) struct Plan(Vec<Stage>);

impl Plan {
    pub(super) fn compile(p: &Program) -> Result<(Self, KernelSource)> {
        let mut code = KernelSource {
            source: String::new(),
            loops: 0,
            scratch_bytes: 0,
        };
        let mut record = |kernel: &CompiledProgram| {
            code.source.push_str(kernel.source());
            code.loops += kernel.loop_count();
            code.scratch_bytes = code.scratch_bytes.max(kernel.scratch_bytes());
        };
        let mut stages = vec![];
        let n = p.inputs().len();
        let steps = &p.body.steps;
        let mut i = 0;
        while i < steps.len() {
            let start = i;
            let stage = if let Primitive::Loop(region) = &steps[i].op {
                let inputs = steps[i].args.clone();
                let crate::ir::portable::Producer::Operation { operation, .. } =
                    p.body.plan.values[n + i].producer
                else {
                    unreachable!("verified result")
                };
                let outputs = p.body.plan.steps[operation].results.to_vec();
                let mut region = region.clone();
                region.compile_regions(&mut record)?;
                i += outputs.len();
                Stage {
                    inputs,
                    outputs,
                    action: Action::Loop(region),
                }
            } else {
                // Compile only values crossing a region boundary as ABI results.
                let mut inputs = BTreeSet::new();
                let mut live = vec![false; p.body.uses.len()];
                while i < steps.len() && !matches!(steps[i].op, Primitive::Loop(_)) {
                    inputs.extend(steps[i].args.iter().copied().filter(|&id| id < n + start));
                    live[n + i] = true;
                    i += 1;
                }
                let inputs = inputs.into_iter().collect::<Vec<_>>();
                let outputs = steps[i..]
                    .iter()
                    .flat_map(|s| s.args.iter())
                    .chain(p.outputs())
                    .copied()
                    .filter(|id| (n + start..n + i).contains(id))
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect::<Vec<_>>();
                let block = p.subprogram(inputs.iter().copied(), &live, &outputs)?;
                let kernel = block.compile()?;
                record(&kernel);
                Stage {
                    inputs,
                    outputs,
                    action: Action::Kernel(kernel),
                }
            };
            stages.push(stage);
        }
        Ok((Self(stages), code))
    }

    pub(super) fn run(&self, p: &Program, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        let mut slots = vec![None; p.body.uses.len()];
        for (slot, t) in slots.iter_mut().zip(inputs) {
            *slot = Some(t.clone())
        }
        for stage in &self.0 {
            let args = stage
                .inputs
                .iter()
                .map(|&i| slots[i].as_ref().expect("live kernel operand").clone())
                .collect::<Vec<_>>();
            let results = match &stage.action {
                Action::Kernel(kernel) => kernel.run(&args)?,
                Action::Loop(l) if stage.outputs.len() == 2 => {
                    let mut ys = None;
                    let c = l.paired(&args, &mut ys)?;
                    vec![c, ys.expect("scan history")]
                }
                Action::Loop(l) => vec![l.execute(&args.iter().collect::<Vec<_>>())?],
            };
            for (&i, t) in stage.outputs.iter().zip(results) {
                slots[i] = Some(t)
            }
        }
        Ok(p.outputs()
            .iter()
            .map(|&i| slots[i].as_ref().expect("live kernel result").clone())
            .collect())
    }
}
