//! Backend-owned legalization policies. CUDA coverage is inspectable even
//! on CPU-only hosts. It does not imply a CUDA driver is installed.
use super::super::{Primitive, Program, registry::RuleFamily};
use crate::{DType, Error, OpKind, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoweringRule {
    Kernel,
    Inline,
    Host,
    Unsupported(&'static str),
}
impl LoweringRule {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Kernel => "kernel",
            Self::Inline => "inline",
            Self::Host => "host",
            Self::Unsupported(_) => "unsupported",
        }
    }

    pub fn restriction(self) -> Option<&'static str> {
        if let Self::Unsupported(reason) = self {
            Some(reason)
        } else {
            None
        }
    }
}

pub(in crate::ir) fn native_symbol(name: OpKind) -> Option<&'static str> {
    match name {
        OpKind::Erf => Some("erf"),
        OpKind::Erfc => Some("erfc"),
        OpKind::Gamma => Some("tgamma"),
        OpKind::Lgamma => Some("lgamma"),
        OpKind::PositiveLgamma => Some("rv_positive_lgamma"),
        OpKind::BesselJn => Some("jn"),
        OpKind::BesselYn => Some("yn"),
        _ => None,
    }
}

// Each backend covers every family explicitly. New registrations must
// choose a lowering or give a reason for rejecting the operation.
pub(in crate::ir) fn native(kind: RuleFamily, name: OpKind) -> LoweringRule {
    use LoweringRule::*;
    use RuleFamily::*;
    match kind {
        DeviceCopy => Unsupported("device transfers require interpreter"),
        Factor | FactorJvp | FactorVjp => Unsupported("matrix function requires interpreter"),
        Branch | LoopGuard | LoopIndex => Unsupported("requires interpreted control flow"),
        Special if native_symbol(name).is_none() => Unsupported("no native math symbol"),
        Loop | Random => Host,
        WhereCond | Min | Max => Kernel,
        Abs | Minimum | Maximum | Eq | Ne | Le | Ge => Kernel,
        Checkpoint | Custom => Inline,
        Constant | Scalar | Add | Sub | Mul | Div | Pow | Atan2 | Hypot | Matmul | Index
        | IndexedAdd | Neg | Floor | Copy | Contiguous | ForceContiguous | Sin | Cos | Log1p
        | Expm1 | Asin | Acos | Atan | Sinh | Cosh | Asinh | Acosh | Atanh | Deg2Rad | Rad2Deg
        | Softplus | Exp | Log | Tanh | Sqrt | Sigmoid | Special | Powf | Sum | Mean | Reshape
        | Permute | Broadcast | Cast | Less | StopGradient => Kernel,
    }
}
pub(in crate::ir) fn cuda(kind: RuleFamily, name: OpKind) -> LoweringRule {
    use LoweringRule::*;
    use RuleFamily::*;
    match kind {
        DeviceCopy => Unsupported("device transfers require interpreter"),
        Factor | FactorJvp | FactorVjp => Unsupported("matrix function requires interpreter"),
        Branch | Loop | LoopGuard | LoopIndex => Unsupported("no CUDA control-flow lowering"),
        Random => Unsupported("no CUDA random stream lowering"),
        WhereCond | Min | Max => Kernel,
        Abs | Minimum | Maximum | Eq | Ne | Le | Ge => Kernel,
        Special if !matches!(name, OpKind::Erf | OpKind::Erfc) => {
            Unsupported("no CUDA math kernel")
        }
        Checkpoint | Custom => Inline,
        Constant | Scalar | Add | Sub | Mul | Div | Pow | Atan2 | Hypot | Matmul | Index
        | IndexedAdd | Neg | Floor | Copy | Contiguous | ForceContiguous | Sin | Cos | Log1p
        | Expm1 | Asin | Acos | Atan | Sinh | Cosh | Asinh | Acosh | Atanh | Deg2Rad | Rad2Deg
        | Softplus | Exp | Log | Tanh | Sqrt | Sigmoid | Special | Powf | Sum | Mean | Reshape
        | Permute | Broadcast | Cast | Less | StopGradient => Kernel,
    }
}
impl Primitive {
    pub fn native_lowering(&self) -> LoweringRule {
        native(self.rule().family, self.kind())
    }
    pub fn cuda_lowering(&self) -> LoweringRule {
        cuda(self.rule().family, self.kind())
    }
}

pub(in crate::ir) fn check_cuda(p: &Program) -> Result<()> {
    for spec in p
        .inputs()
        .iter()
        .chain(p.body.steps.iter().map(|s| &s.spec))
    {
        if !matches!(spec.dtype, DType::F32 | DType::F64) {
            return Err(Error::UnsupportedDTypeForOp {
                op: "cuda",
                dtype: spec.dtype,
            });
        }
    }
    for s in &p.body.steps {
        if s.op.cuda_lowering().restriction().is_some()
            && !(matches!(s.op, Primitive::Special(_)) && s.spec.shape.elem_count() == 0)
        {
            return Err(Error::UnsupportedBackendOperation { op: s.op.name() });
        }
    }
    Ok(())
}

use super::{BackendExecutable, BackendRegistry, BackendTarget, Definitions, FrozenProgram};
use crate::ir::{PrimitiveDefinition, PrimitiveId};
use std::hash::{Hash, Hasher};

// The program key also distinguishes attributes and signatures of built-ins.
// Two registry-local extensions can have identical decompositions.
#[derive(PartialEq, Eq)]
pub(super) struct LoweringKey {
    backend: String,
    id: Option<PrimitiveId>,
    kind: Option<OpKind>,
    name: String,
    version: u64,
    hash: u64,
    body: Definitions,
}
impl Hash for LoweringKey {
    fn hash<H: Hasher>(&self, h: &mut H) {
        (
            &self.backend,
            &self.id,
            self.kind,
            &self.name,
            self.version,
            self.hash,
        )
            .hash(h)
    }
}

impl BackendRegistry {
    fn lowering_key(
        &self,
        backend: &str,
        d: &PrimitiveDefinition,
    ) -> Result<(LoweringKey, FrozenProgram)> {
        self.get(backend)?;
        let p = d.program().freeze(false)?;
        Ok((
            LoweringKey {
                backend: backend.into(),
                id: d.id().cloned(),
                kind: d.kind(),
                name: d.name().into(),
                version: d.version(),
                hash: p.fingerprint()?,
                body: Definitions(p.definitions()?.clone()),
            },
            p,
        ))
    }
    /// Install a portable replacement for one signature on one backend.
    /// Numerical equivalence is the responsibility of the rule author.
    pub fn register_lowering(
        &mut self,
        backend: &str,
        d: &PrimitiveDefinition,
        lowered: &Program,
    ) -> Result<()> {
        self.register_lowerings(d, &[(backend, lowered)])
    }
    pub(in crate::ir) fn register_lowerings(
        &mut self,
        d: &PrimitiveDefinition,
        lowerings: &[(&str, &Program)],
    ) -> Result<()> {
        let mut pending = std::collections::HashMap::new();
        for &(backend, lowered) in lowerings {
            let (key, source) = self.lowering_key(backend, d)?;
            if self.lowerings.contains_key(&key) || pending.contains_key(&key) {
                return Err(Error::Compilation("duplicate primitive lowering".into()));
            }
            if source.inputs() != lowered.inputs()
                || source.output_specs() != lowered.output_specs()
            {
                return Err(Error::Compilation("lowering signature mismatch".into()));
            }
            let replacement = lowered.freeze(false)?;
            let effects = |p: &FrozenProgram| {
                p.effects()
                    .iter()
                    .map(|e| (e.op, e.key, e.batch_rank))
                    .collect::<Vec<_>>()
            };
            if effects(&source) != effects(&replacement) {
                return Err(Error::Compilation("lowering effects mismatch".into()));
            }
            pending.insert(key, replacement);
        }
        self.lowerings.extend(pending);
        Ok(())
    }
    /// Select the backend-specific rule before computing the executable cache key.
    pub fn lower(&self, backend: &str, d: &PrimitiveDefinition) -> Result<FrozenProgram> {
        let (key, source) = self.lowering_key(backend, d)?;
        Ok(self.lowerings.get(&key).cloned().unwrap_or(source))
    }
    pub fn compile_primitive(
        &self,
        backend: &str,
        d: &PrimitiveDefinition,
        target: &BackendTarget,
    ) -> Result<BackendExecutable> {
        self.compile(backend, &self.lower(backend, d)?, target)
    }
}
