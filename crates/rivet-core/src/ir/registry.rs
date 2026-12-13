//! A registry owns immutable, signature-specialized decompositions. Resolution
//! happens before replay, so emitted programs contain only checked built-ins.
//! Already lowered programs keep their original semantics across upgrades.
use super::{Primitive, Program, TensorSpec, Trace};
use crate::{Error, Result};
use std::{
    collections::HashMap,
    sync::atomic::{AtomicU64, Ordering},
};

fn invalid(reason: &'static str) -> Error {
    Error::InvalidArgument {
        op: "primitive_registry",
        reason,
    }
}

/// A registration is local to one registry. Neither a name nor a version
/// imported from another registry is sufficient to authorize resolution.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct PrimitiveId {
    name: String,
    identity: u64,
    version: u64,
}

impl PrimitiveId {
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn identity(&self) -> u64 {
        self.identity
    }
    pub fn version(&self) -> u64 {
        self.version
    }
}

/// Built-ins carry attributes in their enum variant. Extensions carry a
/// registry-issued handle. The two namespaces are disjoint.
#[derive(Clone, Copy, Debug)]
pub enum PrimitiveRef<'a> {
    Builtin(&'a Primitive),
    Extension(&'a PrimitiveId),
}

impl<'a> From<&'a Primitive> for PrimitiveRef<'a> {
    fn from(op: &'a Primitive) -> Self {
        Self::Builtin(op)
    }
}
impl<'a> From<&'a PrimitiveId> for PrimitiveRef<'a> {
    fn from(id: &'a PrimitiveId) -> Self {
        Self::Extension(id)
    }
}

/// Transform probes are applied to the exact input signature and attributes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrimitiveTransform {
    Infer,
    Execute,
    Linearize,
    Jvp,
    Vjp,
    Grad,
    /// Leading batch axis of size two on all inputs and outputs.
    Vmap,
    /// Invokes the native compiler, including its host toolchain checks.
    Compile,
}

impl PrimitiveTransform {
    pub fn name(self) -> &'static str {
        match self {
            Self::Infer => "infer",
            Self::Execute => "execute",
            Self::Linearize => "linearize",
            Self::Jvp => "jvp",
            Self::Vjp => "vjp",
            Self::Grad => "grad",
            Self::Vmap => "vmap",
            Self::Compile => "compile",
        }
    }

    fn check(self, program: &Program) -> Result<()> {
        match self {
            Self::Infer | Self::Execute => program.validate(),
            Self::Linearize => program.linearize().map(drop),
            Self::Jvp => program.jvp()?.validate(),
            Self::Vjp => program.vjp()?.validate(),
            Self::Grad => program.grad()?.validate(),
            Self::Vmap => program.vmap(2, &[Some(0)], &[Some(0)])?.validate(),
            Self::Compile => program.compile().map(drop),
        }
    }
}

impl std::str::FromStr for PrimitiveTransform {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        use PrimitiveTransform::*;
        [Infer, Execute, Linearize, Jvp, Vjp, Grad, Vmap, Compile]
            .into_iter()
            .find(|t| t.name() == s)
            .ok_or_else(|| invalid("unknown primitive transform"))
    }
}

/// Structural input activity. An active path still needs a rule, and may
/// yield a numerically zero derivative at a particular evaluation point.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrimitiveTangent {
    Active,
    Zero,
    Unused,
    Float0,
    NoTangent,
    /// A rejected signature has no graph on which to infer activity.
    Unknown,
}

impl PrimitiveTangent {
    pub fn name(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Zero => "zero",
            Self::Unused => "unused",
            Self::Float0 => "float0",
            Self::NoTangent => "no_tangent",
            Self::Unknown => "unknown",
        }
    }

    fn inputs(inputs: &[TensorSpec], program: Option<&Program>) -> Vec<Self> {
        use PrimitiveTangent::*;
        let Some(program) = program else {
            return inputs
                .iter()
                .map(|s| if s.dtype.is_int() { Float0 } else { Unknown })
                .collect();
        };
        let mut activity = vec![Unused; program.body.uses.len()];
        for &id in program.outputs() {
            activity[id] = Active;
        }
        for (i, step) in program.body.steps.iter().enumerate().rev() {
            let path = activity[inputs.len() + i];
            if path == Unused {
                continue;
            }
            let stopped = step.spec.dtype.is_int()
                || matches!(
                    step.op,
                    Primitive::Less
                        | Primitive::LoopIndex
                        | Primitive::StopGradient
                        | Primitive::Powf(0.)
                );
            for (pos, &arg) in step.args.iter().enumerate() {
                let stopped = stopped
                    || matches!(&step.op, Primitive::Loop(l) if !l.scan() && (pos==1||(!l.info.counted&&pos==2)))
                    || pos == 0
                        && matches!(
                            step.op,
                            Primitive::Branch(_) | Primitive::Custom(_) | Primitive::LoopGuard
                        );
                if activity[arg] != Active {
                    activity[arg] = if stopped { Zero } else { path };
                }
            }
        }
        activity.truncate(inputs.len());
        for (slot, spec) in activity.iter_mut().zip(inputs) {
            if spec.dtype.is_int() {
                *slot = Float0;
            }
        }
        activity
    }
}

/// A signature-level answer, independent of concrete operand storage and
/// numerical values. Outputs describe the primal operation, even when the
/// requested transform fails after successful shape inference.
#[derive(Clone, Debug)]
pub struct PrimitiveCapability {
    pub name: String,
    pub version: u64,
    pub transform: PrimitiveTransform,
    pub input_tangents: Vec<PrimitiveTangent>,
    pub outputs: Vec<TensorSpec>,
    pub restriction: Option<String>,
}

impl PrimitiveCapability {
    pub fn supported(&self) -> bool {
        self.restriction.is_none()
    }
}

#[derive(Default, Debug)]
pub struct PrimitiveRegistry {
    entries: HashMap<String, (PrimitiveId, Program)>,
}

impl PrimitiveRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Device-level declarations. A name in this catalogue need not have
    /// a staged rule. Use query for a concrete primitive and signature.
    pub fn backend_capabilities(
        &self,
        device: &crate::Device,
        dtype: crate::DType,
        order: usize,
    ) -> Result<Vec<(&'static str, bool, bool)>> {
        if order == 0 {
            return Err(invalid("expected a positive derivative order"));
        }
        Ok(crate::BackendOp::ALL
            .iter()
            .map(|&op| {
                (
                    op.name(),
                    device.supports(op, dtype),
                    device.supports_backward_order(op, dtype, order),
                )
            })
            .collect())
    }
    /// Current extension handles in name order. Replaced versions are not listed.
    pub fn extensions(&self) -> Vec<PrimitiveId> {
        let mut ids = self
            .entries
            .values()
            .map(|(id, _)| id.clone())
            .collect::<Vec<_>>();
        ids.sort_unstable_by(|a, b| a.name.cmp(&b.name));
        ids
    }
    /// Install a checked decomposition. A higher rule version supersedes the
    /// old handle atomically. A failed registration leaves that handle valid.
    pub fn register(
        &mut self,
        name: &str,
        version: u64,
        decomposition: Program,
    ) -> Result<PrimitiveId> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        if name.is_empty() || name.trim() != name {
            return Err(invalid(
                "expected a nonempty primitive name without surrounding whitespace",
            ));
        }
        if version == 0 {
            return Err(invalid("expected a positive rule version"));
        }
        if decomposition.body.inputs.is_empty() || decomposition.body.outputs.is_empty() {
            return Err(invalid("decomposition requires inputs and outputs"));
        }

        let identity = match self.entries.get(name) {
            Some((previous, _)) => {
                if version <= previous.version {
                    return Err(invalid("rule version must increase"));
                }
                previous.identity
            }
            None => NEXT
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
                .map_err(|_| invalid("primitive identity exhausted"))?,
        };
        let id = PrimitiveId {
            name: name.into(),
            identity,
            version,
        };
        self.entries
            .insert(name.into(), (id.clone(), decomposition));
        Ok(id)
    }

    /// Use the returned program's replay method inside an Expr trace, or run
    /// it directly. This never dispatches a foreign callback.
    pub fn resolve(&self, id: &PrimitiveId) -> Result<&Program> {
        let (registered, program) = self
            .entries
            .get(id.name())
            .ok_or_else(|| invalid("unregistered primitive"))?;
        if registered.identity != id.identity {
            return Err(invalid("foreign primitive identity"));
        }
        if registered.version != id.version {
            return Err(invalid("stale primitive rule version"));
        }
        Ok(program)
    }

    /// Check signature and transform availability. Invalid identities are
    /// errors, while unsupported signatures and transforms carry a diagnostic.
    pub fn query<'a>(
        &self,
        op: impl Into<PrimitiveRef<'a>>,
        inputs: &[TensorSpec],
        transform: PrimitiveTransform,
    ) -> Result<PrimitiveCapability> {
        let builtin;
        let (name, version, program) = match op.into() {
            PrimitiveRef::Builtin(op) => {
                let args = inputs.iter().collect::<Vec<_>>();
                builtin = op.infer(&args).and_then(|spec| {
                    let mut trace = Trace::new(inputs)?;
                    let out =
                        trace.push(op.clone(), &(0..inputs.len()).collect::<Vec<_>>(), &spec)?;
                    trace.finish(inputs.to_vec(), &[out])
                });
                (op.name(), 1, builtin.as_ref().map_err(ToString::to_string))
            }
            PrimitiveRef::Extension(id) => {
                let program = self.resolve(id)?;
                let matched = if program.inputs() == inputs {
                    Ok(program)
                } else {
                    Err(format!(
                        "{} expected {:?}, got {inputs:?}",
                        id.name(),
                        program.inputs()
                    ))
                };
                (id.name(), id.version(), matched)
            }
        };
        let input_tangents = PrimitiveTangent::inputs(inputs, program.as_ref().ok().copied());
        let mut outputs = Vec::new();
        let restriction = program
            .and_then(|p| {
                outputs = p.output_specs();
                transform.check(p).map_err(|e| e.to_string())
            })
            .err();
        Ok(PrimitiveCapability {
            name: name.into(),
            version,
            transform,
            input_tangents,
            outputs,
            restriction,
        })
    }
}
