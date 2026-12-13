//! Embed already verified inner tapes into a new arena. No numerical
//! directions, seeds, or foreign IDs are used to derive the outer map.
use super::{
    Action, Draft, LinearMap, Program, TangentId, TensorSpec, index::IndexAction, invalid,
};
use crate::{DType, Device, Layout, Result, Shape, Tensor};

impl Draft {
    /// Inline one single-argument, single-result block. All positions are
    /// local to the source proof until remapped through these slot tables.
    pub(super) fn splice(
        &mut self,
        map: LinearMap,
        d: TangentId,
        residuals: &mut Vec<Tensor>,
    ) -> Result<Option<TangentId>> {
        if map.program().inputs() != std::slice::from_ref(self.spec(d, self.specs.len())?)
            || map.program().output_specs().len() != 1
        {
            return Err(invalid(
                "splice",
                self.specs.len() - self.inputs,
                "inner signature mismatch",
            ));
        }
        let captures = map
            .residuals
            .iter()
            .map(|v| {
                residuals.push(v.clone());
                self.residual(TensorSpec::of(v))
            })
            .collect::<Vec<_>>();
        Ok(self.embed(map.program(), &[Some(d)], &captures)?[0])
    }

    pub(super) fn compiled(
        &mut self,
        p: &Program,
        xs: &[Tensor],
        ds: &[Option<TangentId>],
        residuals: &mut Vec<Tensor>,
    ) -> Result<Option<TangentId>> {
        let mut total = None;
        for (i, &d) in ds.iter().enumerate() {
            let Some(d) = d else { continue };
            let pair = p.linearize_one(Some(i))?;
            // The host kernel already produced its primal. Evaluate only
            // residual expressions, not the entire program or its callback.
            let captures = pair.primal();
            let values = captures.pruned_outputs(&captures.outputs()[1..]).run(xs)?;
            if let Some(term) = self.splice(pair.linear().bind(&values)?, d, residuals)? {
                self.add(&mut total, term)?;
            }
        }
        Ok(total)
    }

    /// Logical row-major positions refer to the immediate input, not its
    /// backing allocation. Flattening lets IndexAction transpose repeated
    /// positions with the same additive scatter used by gather.
    pub(super) fn slice(
        &mut self,
        d: TangentId,
        positions: &Layout,
        reverse: &[usize],
        fold: bool,
        output: &Shape,
    ) -> Result<TangentId> {
        let input = &self.spec(d, self.specs.len())?.shape;
        let (full, selected) = if fold {
            (output, input)
        } else {
            (input, output)
        };
        if positions.shape() != selected {
            return Err(invalid(
                "slice",
                self.specs.len() - self.inputs,
                "selection shape mismatch",
            ));
        }
        if reverse.is_empty() && positions.contiguous_offsets() == Some((0, full.elem_count())) {
            return self.apply(Action::Reshape(output.clone()), d);
        }
        let mut ids = Tensor::from_exact_iter(
            positions.strided_index().map(|offset| offset as i64),
            positions.shape(),
            &Device::Cpu,
        )?;
        if !reverse.is_empty() {
            ids = ids.flip(reverse)?
        }
        let ids = ids.reshape(selected.elem_count())?;
        let flat = Shape::from(full.checked_elem_count()?);
        let action = IndexAction::new(&flat, &ids, 0, true)?;
        let action = if fold { action.transpose() } else { action };
        let d = self.apply(Action::Reshape(input.elem_count().into()), d)?;
        let d = self.apply(Action::Index(action), d)?;
        self.apply(Action::Reshape(output.clone()), d)
    }

    pub(super) fn wide_scale(
        &mut self,
        d: TangentId,
        c: Tensor,
        residuals: &mut Vec<Tensor>,
    ) -> Result<TangentId> {
        let dtype = self.spec(d, self.specs.len())?.dtype;
        let id = self.residual(TensorSpec::of(&c));
        residuals.push(c);
        let d = if dtype == DType::F32 {
            self.apply(Action::Cast(dtype, DType::F64), d)?
        } else {
            d
        };
        let d = self.apply(Action::Scale(id), d)?;
        if dtype == DType::F32 {
            self.apply(Action::Cast(DType::F64, dtype), d)
        } else {
            Ok(d)
        }
    }
}
