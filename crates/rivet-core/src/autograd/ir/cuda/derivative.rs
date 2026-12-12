//! Host autograd sees explicit copies as identity edges. Saved operands
//! stay on the device. Derivative kernels are built from the same SSA as
//! the CPU interpreter, with a cache for each active input mask.
use super::{CudaProgram, CudaTensor, Program};
use crate::{
    Error, Result, Tensor,
    autograd::{
        self, VjpRule,
        graph::{Node, NodeKind},
    },
};
use std::sync::Arc;

impl CudaProgram {
    pub(super) fn record(
        &self,
        xs: &[CudaTensor],
        outputs: Vec<CudaTensor>,
    ) -> Result<Vec<CudaTensor>> {
        if !autograd::is_grad_enabled() || !xs.iter().any(CudaTensor::requires_grad) {
            return Ok(outputs);
        }
        let inputs = xs
            .iter()
            .map(CudaTensor::source)
            .collect::<Result<Vec<_>>>()?;
        autograd::checkpoint::check_capture(inputs.iter())?;
        let saved = xs.iter().map(CudaTensor::detach).collect::<Arc<[_]>>();
        outputs
            .into_iter()
            .enumerate()
            .map(|(index, out)| {
                let selection = &self.0.paths[index];
                let edges = inputs
                    .iter()
                    .zip(selection)
                    .map(|(x, &keep)| keep.then_some(x));
                let rule = CudaRule {
                    kernel: self.clone(),
                    index,
                    saved: saved.clone(),
                };
                let proxy = out.source()?.record_inputs(edges, |_| {
                    Ok(VjpRule::Compiled(super::super::CompiledRule::Cuda(rule)))
                })?;
                out.with_source(&proxy)
            })
            .collect()
    }

    fn derivative(&self, index: usize, active: Option<Vec<bool>>) -> Result<Self> {
        let mut cache = self
            .0
            .derivatives
            .lock()
            .map_err(|_| Error::Cuda("derivative cache poisoned".into()))?;
        let key = (index, active);
        if let Some(p) = cache.get(&key) {
            return Ok(p.clone());
        }
        let p = self.program();
        let local =
            Program::new(p.inputs.clone(), p.steps.clone(), vec![p.outputs[index]]).pruned();
        let transformed = if let Some(mask) = &key.1 {
            let mut q = local.jvp_active(mask)?;
            q.outputs.remove(0);
            q.pruned()
        } else {
            local.vjp()?
        };
        let executable = transformed.compile_cuda(self.device())?;
        cache.insert(key, executable.clone());
        Ok(executable)
    }
}

#[derive(Clone)]
pub(crate) struct CudaRule {
    kernel: CudaProgram,
    index: usize,
    saved: Arc<[CudaTensor]>,
}

impl CudaRule {
    fn args(&self, node: &Node) -> Result<Vec<CudaTensor>> {
        let NodeKind::Op { inputs, .. } = &node.kind else {
            unreachable!("operation")
        };
        self.saved
            .iter()
            .zip(inputs)
            .map(|(t, edge)| {
                if let Some(history) = Node::project(edge, &node.layer.outer) {
                    t.clone()
                        .with_source(&t.source()?.with_history(Some(history)))
                } else {
                    Ok(t.clone())
                }
            })
            .collect()
    }
    pub(in crate::autograd) fn apply(&self, node: &Node, seed: &Tensor) -> Result<Vec<Tensor>> {
        let mut args = self.args(node)?;
        args.push(self.kernel.device().upload(seed)?);
        let outputs = self.kernel.derivative(self.index, None)?.run(&args)?;
        outputs.iter().map(CudaTensor::to_cpu).collect()
    }
    pub(in crate::autograd) fn push(&self, node: &Node, ds: &[Option<&Tensor>]) -> Result<Tensor> {
        let mut args = self.args(node)?;
        for x in ds.iter().flatten() {
            args.push(self.kernel.device().upload(x)?);
        }
        let mask = ds.iter().map(Option::is_some).collect();
        self.kernel.derivative(self.index, Some(mask))?.run(&args)?[0].to_cpu()
    }
    pub(in crate::autograd) fn bytes(&self) -> usize {
        self.saved
            .iter()
            .map(CudaTensor::storage_bytes)
            .fold(0, usize::saturating_add)
    }
}
