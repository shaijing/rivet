//! Bind calls that need borrowed indices or mutable state.
use super::execute::invalid_params;
use crate::backend::KernelExecutor;
use crate::{AdvancedIndex, ExclusiveTensor, OpId, OpParams, OpResult, Result, Tensor, TensorSpec};

pub(crate) fn advanced(xs: &[&Tensor], p: &OpParams) -> Result<OpResult> {
    let OpParams::Advanced {
        indices,
        array_positions,
    } = p
    else {
        return Err(invalid_params(OpId::AdvancedIndex));
    };
    let mut keys: Vec<_> = indices.iter().copied().map(AdvancedIndex::Basic).collect();
    // Inference checked the positions against the basic indices and operand count.
    for (i, t) in xs[1..].iter().enumerate() {
        keys.insert(
            array_positions.get(i).copied().unwrap_or(i),
            AdvancedIndex::Tensor(t),
        );
    }
    xs[0].advanced_index(&keys).map(Into::into)
}

/// Access required for the second operand of an exclusive operation.
pub enum ExclusiveOperand<'a> {
    None,
    Read(&'a Tensor),
    Write(&'a mut ExclusiveTensor),
}

impl ExclusiveTensor {
    /// Copy logical elements into a private contiguous allocation. Call
    /// Tensor::try_into_exclusive to transfer unique storage without copying.
    pub fn copy_from_tensor(source: &Tensor) -> Result<Self> {
        source
            .copy_to(source.device())?
            .try_into_exclusive()
            .map_err(|_| crate::Error::InvalidArgument {
                op: "copy_from_tensor",
                reason: "cannot obtain exclusive storage",
            })
    }

    /// Registered mutations in registry order.
    pub fn apply_ops() -> impl Iterator<Item = OpId> {
        OpId::ALL
            .iter()
            .copied()
            .filter(|id| id.definition().can_apply_exclusive())
    }

    /// Validate both operands before mutating either allocation.
    pub fn apply(
        &mut self,
        id: OpId,
        other: ExclusiveOperand<'_>,
        params: &OpParams,
    ) -> Result<()> {
        let def = id.definition();
        let execute = def.binding.exclusive_fn.ok_or_else(|| invalid_params(id))?;
        execute(self, id, other, params)
    }

    pub(super) fn execute_mutation(
        &mut self,
        id: OpId,
        other: ExclusiveOperand<'_>,
        params: &OpParams,
    ) -> Result<()> {
        let def = id.definition();
        let spec = |x: &Self| TensorSpec::new(x.layout.shape(), x.dtype, x.device.clone());
        let lhs = spec(self);
        let opts = params.infer_options();
        match &other {
            ExclusiveOperand::None => def.infer(&[lhs], &opts)?,
            ExclusiveOperand::Read(x) => def.infer(&[lhs, x.spec()], &opts)?,
            ExclusiveOperand::Write(x) => def.infer(&[lhs, spec(x)], &opts)?,
        };
        let kernel = self
            .device
            .execution_kernel(id)
            .ok_or_else(|| invalid_params(id))?;
        kernel.dispatch_exclusive(self, other, params)
    }
}
