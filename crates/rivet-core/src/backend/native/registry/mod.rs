//! CPU capabilities in OpId order. The frontend owns operation identity.
use super::kernels;
use crate::backend::KernelDef;
use crate::{DType, DType::*, OpId, OpKind};

pub(super) const INTEGERS: &[DType] = &[U8, U32, I16, I32, I64];
pub(super) const FLOATS: &[DType] = &[BF16, F16, F32, F64];
pub(super) const ALL: &[DType] = &[U8, U32, I16, I32, I64, BF16, F16, F32, F64];
pub(super) const MASK: &[DType] = &[U8];
pub(super) const F32_F64: &[DType] = &[F32, F64];

pub(super) struct Registration {
    pub(super) id: OpId,
    pub(super) dtypes: &'static [DType],
    pub(super) signature: Option<crate::KernelSignature>,
}

const COUNT: usize = OpId::ALL.len();

struct Registry {
    definitions: [Option<KernelDef>; COUNT],
    dtypes: [&'static [DType]; COUNT],
}

const fn register(table: &mut Registry, group: &[Registration]) {
    let mut i = 0;
    while i < group.len() {
        let entry = &group[i];
        let slot = entry.id as usize;
        assert!(table.dtypes[slot].is_empty(), "duplicate CPU registration");
        assert!(!entry.dtypes.is_empty(), "empty CPU dtype contract");
        table.dtypes[slot] = entry.dtypes;
        if let Some(signature) = entry.signature {
            table.definitions[slot] = Some(KernelDef::new(entry.id, entry.dtypes, signature));
        }
        i += 1;
    }
}

const REGISTRY: Registry = {
    let mut table = Registry {
        definitions: [None; COUNT],
        dtypes: [&[]; COUNT],
    };
    let mut i = 0;
    while i < kernels::FAMILIES.len() {
        register(&mut table, kernels::FAMILIES[i]);
        i += 1;
    }
    let mut i = 0;
    while i < COUNT {
        let id = OpId::ALL[i];
        let kind = id.definition().kind;
        let direct = id.definition().uses_kernel_dispatch();
        assert!(
            matches!(kind, OpKind::InPlace) == id.definition().can_apply_exclusive(),
            "invalid exclusive signature"
        );
        assert!(
            direct == table.definitions[i].is_some(),
            "missing or misplaced CPU binding"
        );
        if let Some(binding) = table.definitions[i] {
            assert!(
                id.definition().accepts_signature(binding.signature),
                "invalid CPU kernel signature"
            );
        }
        assert!(
            table.definitions[i].is_some() != matches!(kind, OpKind::View | OpKind::Composite),
            "missing or misplaced CPU kernel"
        );
        if matches!(kind, OpKind::View) {
            assert!(
                table.dtypes[i].is_empty(),
                "views cannot register CPU kernels"
            );
            table.dtypes[i] = ALL;
        }
        assert!(!table.dtypes[i].is_empty(), "missing CPU dtype contract");
        i += 1;
    }
    table
};

/// Direct CPU capabilities in OpId order. Views and composites have no entry.
pub static CPU_KERNELS: [Option<KernelDef>; COUNT] = REGISTRY.definitions;
static DTYPES: [&[DType]; COUNT] = REGISTRY.dtypes;

// Special kernels already publish their dtype set through cpu_kernels!.
// Reuse the same compile-time table for their static contracts.
impl<Op: crate::tensor::ops::special::SpecialOp> crate::tensor::ops::typed::SupportedDTypes<Op>
    for super::CpuDevice
{
    const DTYPES: &'static [DType] = DTYPES[Op::ID as usize];
}

pub(super) fn supported_dtypes(op: OpId) -> &'static [DType] {
    DTYPES[op as usize]
}

#[cfg(test)]
mod tests;
