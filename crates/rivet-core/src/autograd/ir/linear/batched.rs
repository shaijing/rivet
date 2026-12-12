//! Batch only the linear arguments. Residuals remain at the evaluation
//! point and are shared by every lane. A sweep needs at most two widths.
use super::{LinearMap, Program, TensorSpec, check_slots, mode};
use crate::autograd::{AutogradErrorKind, transform::Batch};
use crate::{Error, Result, Tensor};
use std::collections::HashMap;

#[derive(Debug, Default, Clone, Copy)]
pub struct LinearBatchStats {
    pub lanes: usize,
    pub chunks: usize,
    pub programs: usize,
    pub instructions: usize,
}

pub(in crate::autograd) struct BatchRunner<'a> {
    map: &'a LinearMap,
    programs: HashMap<usize, Program>,
    pub stats: LinearBatchStats,
}
impl<'a> BatchRunner<'a> {
    pub fn new(map: &'a LinearMap) -> Self {
        Self {
            map,
            programs: HashMap::new(),
            stats: LinearBatchStats::default(),
        }
    }
    pub fn run(&mut self, width: usize, ds: &[Tensor]) -> Result<Vec<Tensor>> {
        let r = self.map.residuals.len();
        let p = match self.programs.entry(width) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let mut axes = vec![None; r];
                axes.resize(r + ds.len(), Some(0));
                let p = self.map.program.0.lowered.vmap(width, &axes, &[Some(0)])?;
                p.validate()?;
                self.stats.programs += 1;
                e.insert(p)
            }
        };
        self.stats.lanes += width;
        self.stats.chunks += 1;
        self.stats.instructions += p.instructions().len();
        self.map.execute(p, ds)
    }
}

impl LinearMap {
    /// Execute one operator-level batch per chunk, retaining the primal
    /// residual environment across directions. No per-lane callback runs.
    pub fn apply_batched(&self, directions: &[Tensor], chunk_size: usize) -> Result<Vec<Tensor>> {
        Ok(self.apply_batched_with_stats(directions, chunk_size)?.0)
    }

    pub fn apply_batched_with_stats(
        &self,
        directions: &[Tensor],
        chunk_size: usize,
    ) -> Result<(Vec<Tensor>, LinearBatchStats)> {
        const OP: &str = "linear_batched";
        if chunk_size == 0 {
            return Err(Error::InvalidArgument {
                op: OP,
                reason: "chunk_size must be positive",
            });
        }
        let n = directions
            .first()
            .and_then(|t| t.dims().first())
            .copied()
            .ok_or(Error::InvalidArgument {
                op: OP,
                reason: "expected a leading batch axis",
            })?;
        let specs = self
            .program
            .inputs()
            .iter()
            .map(|s| {
                let mut dims = vec![n];
                dims.extend_from_slice(s.shape.dims());
                TensorSpec::new(dims, s.dtype, s.device.clone())
            })
            .collect::<Result<Vec<_>>>()?;
        check_slots(&specs, directions, OP, AutogradErrorKind::SeedMismatch)?;
        let mut runner = BatchRunner::new(self);
        if n <= chunk_size {
            let values = runner.run(n, directions)?;
            return Ok((values, runner.stats));
        }
        let targets = self.program.output_specs();
        let nested = !mode::active().id.is_eager();
        let _record = mode::GradModeGuard::new(nested);
        let mut buffers = targets
            .iter()
            .map(|t| Batch::new(&t.shape, t.dtype, n, nested))
            .collect::<Result<Vec<_>>>()?;
        for start in (0..n).step_by(chunk_size) {
            let width = chunk_size.min(n - start);
            let tile = directions
                .iter()
                .map(|d| d.narrow(0, start, width))
                .collect::<Result<Vec<_>>>()?;
            for (buffer, value) in buffers.iter_mut().zip(runner.run(width, &tile)?) {
                buffer.append_chunk(value)?;
            }
        }
        let values = buffers
            .into_iter()
            .zip(targets)
            .map(|(b, t)| b.finish(&t.shape, &t.device, n))
            .collect::<Result<_>>()?;
        Ok((values, runner.stats))
    }
}
