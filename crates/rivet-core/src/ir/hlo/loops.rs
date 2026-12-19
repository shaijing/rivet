//! Shared builder for StableHLO loops in higher-order and primitive lowerings.

use crate::ir::hlo::*;

impl Lower<'_> {
    /// Build the condition first, then the body using the same carry signature.
    /// A checked body must include its status in the carry explicitly.
    pub(super) fn while_op(
        &mut self,
        initial: Vec<Value>,
        mut build: impl FnMut(&mut Lower<'_>, &[Value], bool) -> Result<Vec<Value>>,
    ) -> Result<Vec<Value>> {
        let types = initial
            .iter()
            .map(|v| v.get_type(self.ctx))
            .collect::<Vec<_>>();
        let predicate = [tensor(self.ctx, &[], ElementType::I1)];
        let op = WhileOp::new(self.ctx, initial, types.clone());
        for condition in [true, false] {
            let region = if condition {
                op.condition_region(self.ctx)
            } else {
                op.body_region(self.ctx)
            };
            let block = BasicBlock::new(self.ctx, None, types.clone());
            block.insert_at_back(region, self.ctx);
            let inputs = block.deref(self.ctx).arguments().collect::<Vec<_>>();
            let mut inner = Lower {
                ctx: self.ctx,
                block,
                status: None,
            };
            let outputs = build(&mut inner, &inputs, condition)?;
            let expected = if condition {
                &predicate[..]
            } else {
                &types[..]
            };
            if outputs.len() != expected.len()
                || outputs
                    .iter()
                    .zip(expected)
                    .any(|(v, &t)| v.get_type(self.ctx) != t)
            {
                return Err(invalid(if condition {
                    "StableHLO while condition must return a scalar predicate"
                } else {
                    "StableHLO while body must preserve carry types"
                }));
            }
            ReturnOp::new_many(self.ctx, outputs)
                .get_operation()
                .insert_at_back(block, self.ctx);
        }
        let ptr = op.get_operation();
        ptr.insert_at_back(self.block, self.ctx);
        let results = ptr.deref(self.ctx);
        Ok((0..types.len()).map(|i| results.get_result(i)).collect())
    }
}
