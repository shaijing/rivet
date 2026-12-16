//! Typed dispatch for operations migrated to the kernel registry.
use super::KernelDef;
use crate::{BinaryOp, CmpOp, Error, Layout, Result, Storage, UnaryOp};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KernelDispatch {
    /// The operation still owns its typed storage call.
    Typed,
    UnaryOp(UnaryOp),
    BinaryOp(BinaryOp),
    CmpOp(CmpOp),
}

pub(crate) type Operand<'a> = (&'a Storage, &'a Layout);

impl KernelDef {
    pub(crate) fn dispatch(&self, operands: &[Operand<'_>]) -> Result<Storage> {
        use KernelDispatch::*;
        let output = match (self.dispatch, operands) {
            (UnaryOp(op), [(Storage::Cpu(x), layout)]) => x.unary(layout, op)?,
            (BinaryOp(op), [(Storage::Cpu(x), left), (Storage::Cpu(y), right)]) => {
                x.binary(left, y, right, op)?
            }
            (CmpOp(op), [(Storage::Cpu(x), left), (Storage::Cpu(y), right)]) => {
                x.cmp(left, y, right, op)?
            }
            _ => return Err(Error::UnsupportedBackendOperation { op: self.id.name() }),
        };
        Ok(Storage::Cpu(output))
    }
}
