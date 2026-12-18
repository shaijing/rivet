//! Bind calls that need borrowed indices or mutable state.
use super::execute::invalid_params;
use crate::{AdvancedIndex, ExclusiveTensor, OpId, OpParams, OpResult, Result, Tensor};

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
    crate::PrimitiveOp::eager(crate::primitives::AdvancedIndex, (xs[0], &keys), ()).map(Into::into)
}

/// Additional operands borrowed for a single exclusive call.
pub enum ExclusiveOperand<'a> {
    /// Zero or more immutable inputs in schema order, after the destination.
    Read(&'a [&'a Tensor]),
    /// A second mutable destination for pairwise operations.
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
            .filter(|id| id.primitive().can_apply_exclusive())
    }

    /// Validate every operand before writing to any allocation.
    pub fn apply(
        &mut self,
        id: OpId,
        other: ExclusiveOperand<'_>,
        params: &OpParams,
    ) -> Result<()> {
        id.primitive().bind_exclusive(self, other, params)
    }
}

impl super::Primitive {
    /// Bind a mutation without erasing the destination's exclusive borrow.
    pub fn bind_exclusive(
        &self,
        dest: &mut ExclusiveTensor,
        other: ExclusiveOperand<'_>,
        params: &OpParams,
    ) -> Result<()> {
        crate::bind(self, (dest, other), params)
    }
}

impl crate::PrimitiveOp<(&mut ExclusiveTensor, ExclusiveOperand<'_>), &OpParams>
    for &super::Primitive
{
    type Output = ();
    fn eager(
        self,
        (dest, other): (&mut ExclusiveTensor, ExclusiveOperand<'_>),
        params: &OpParams,
    ) -> Result<()> {
        let execute = self
            .id
            .binding()
            .exclusive_fn
            .ok_or_else(|| invalid_params(self.id))?;
        execute(dest, other, params)
    }
}
