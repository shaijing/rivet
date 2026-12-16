//! Static built-in rules and versioned, signature-specialized definitions.
//! Resolve before replay so emitted programs keep their original semantics
//! after a registry upgrade and carry no mutable registry references.
mod catalog;
pub use catalog::OperationCapability;
mod matrix;
pub use matrix::PrimitiveRule;
mod rules;
use super::{Primitive, Program, TensorSpec, Trace};
use crate::{Error, Result};
pub use rules::*;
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

// One declaration drives query spellings, automatic probe order and the
// reference tables. Compilation always requires an explicit request.
macro_rules! transforms {
    ($($variant:ident $name:literal $description:literal;)+
     @explicit $manual:ident $manual_name:literal $manual_description:literal;) => {
        /// Transform probes are applied to the exact input signature and attributes.
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        pub enum PrimitiveTransform {
            $(#[doc = $description] $variant,)+
            #[doc = $manual_description] $manual,
        }

        impl PrimitiveTransform {
            pub const ALL: &'static [Self] = &[$(Self::$variant,)+ Self::$manual];
            pub const MATRIX: &'static [Self] = &[$(Self::$variant,)+];
            pub const fn name(self) -> &'static str {
                match self { $(Self::$variant => $name,)+ Self::$manual => $manual_name }
            }
            pub const fn description(self) -> &'static str {
                match self {
                    $(Self::$variant => $description,)+
                    Self::$manual => $manual_description,
                }
            }
        }
    };
}

transforms! {
    Infer "infer" "Validate the inferred input and output specifications.";
    Execute "execute" "Validate the executable program without running tensor kernels.";
    Linearize "linearize" "Build a linear map at the supplied primal signature.";
    Jvp "jvp" "Construct and validate a forward derivative program.";
    Vjp "vjp" "Construct and validate a reverse derivative program.";
    Grad "grad" "Differentiate a single scalar result.";
    Vmap "vmap" "Map a leading axis of size two with implicit randomness disabled.";
    Jet "jet" "Build a second-order Taylor program with factorial scaling.";
    PartialEval "partial_eval" "Partition alternating known inputs with both save and recompute policies.";
    Effects "effects" "Collect program effects, including nested regions.";
    Native "native" "Check native lowering without invoking a compiler.";
    Cuda "cuda" "Check CUDA lowering without requiring a driver or device.";
    @explicit Compile "compile" "Invoke the native compiler, including host toolchain checks.";
}

impl PrimitiveTransform {
    fn check(self, definition: &PrimitiveDefinition) -> Result<()> {
        let program = definition.program();
        match self {
            Self::Infer | Self::Execute => program.validate(),
            Self::Linearize => definition.linearize().map(drop),
            Self::Jvp => program.jvp()?.validate(),
            Self::Vjp => program.vjp()?.validate(),
            Self::Grad => program.grad()?.validate(),
            Self::Vmap => definition
                .vmap(
                    2,
                    &[Some(0)],
                    &[Some(0)],
                    crate::autograd::VmapRandomness::Error,
                )?
                .validate(),
            Self::Jet => program.jet(2, true)?.validate(),
            Self::PartialEval => {
                let known = (0..program.inputs().len())
                    .map(|i| i % 2 == 0)
                    .collect::<Vec<_>>();
                for policy in [
                    super::PartialEvalPolicy::Save,
                    super::PartialEvalPolicy::Recompute,
                ] {
                    definition.partial_eval(&known, &policy)?;
                }
                Ok(())
            }
            Self::Effects => {
                definition.effects();
                Ok(())
            }
            Self::Native => super::compiled::check(
                &program
                    .freeze(false)?
                    .restore()?
                    .inline_remat()?
                    .optimized()?,
            ),
            Self::Cuda => super::backend::lowering::check_cuda(
                &program.freeze(false)?.restore()?.inline_remat()?.pruned(),
            ),
            Self::Compile => program.compile().map(drop),
        }
    }
}

impl std::str::FromStr for PrimitiveTransform {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        Self::ALL
            .iter()
            .copied()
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
            for (pos, &arg) in step.args.iter().enumerate() {
                let stopped = step.spec.dtype.is_int() || step.op.stops_input(pos);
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

/// Immutable, signature-specialized rule bundle. A built-in and a checked
/// decomposition use the same Program transforms and frozen calling convention.
#[derive(Clone, Debug)]
pub struct PrimitiveDefinition {
    kind: Option<crate::OpKind>,
    id: Option<PrimitiveId>,
    name: String,
    version: u64,
    program: Program,
}
impl PrimitiveDefinition {
    pub fn new(name: &str, version: u64, program: Program) -> Result<Self> {
        if name.is_empty() || name.trim() != name {
            return Err(invalid(
                "expected a nonempty primitive name without surrounding whitespace",
            ));
        }
        if version == 0 {
            return Err(invalid("expected a positive rule version"));
        }
        program.validate()?;
        Ok(Self {
            id: None,
            kind: None,
            name: name.into(),
            version,
            program,
        })
    }
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn version(&self) -> u64 {
        self.version
    }
    pub fn kind(&self) -> Option<crate::OpKind> {
        self.kind
    }
    pub fn id(&self) -> Option<&PrimitiveId> {
        self.id.as_ref()
    }
    pub fn program(&self) -> &Program {
        &self.program
    }
    /// One abstract value per output occurrence, including repeated returns.
    pub fn abstract_eval(&self) -> Vec<super::ValueType> {
        let values = &self.program.body.plan.values;
        self.program
            .outputs()
            .iter()
            .map(|&id| values[id].ty.clone())
            .collect()
    }
    pub fn execute(&self, inputs: &[crate::Tensor]) -> Result<Vec<crate::Tensor>> {
        self.program.run(inputs)
    }
    pub fn replay(&self, inputs: &[super::Expr]) -> Result<Vec<super::Expr>> {
        self.program.replay(inputs)
    }
    pub fn effects(&self) -> Vec<super::ProgramEffect> {
        self.program.effects()
    }
    pub fn linearize(&self) -> Result<super::LinearizedProgram> {
        self.program.linearize()
    }
    pub fn linearize_with_policy(
        &self,
        policy: super::RematPolicy,
    ) -> Result<super::LinearizedProgram> {
        self.program.linearize_with_policy(policy)
    }
    pub fn vmap(
        &self,
        size: usize,
        inputs: &[Option<isize>],
        outputs: &[Option<isize>],
        randomness: crate::autograd::VmapRandomness,
    ) -> Result<Program> {
        self.program
            .vmap_with_randomness(size, inputs, outputs, randomness)
    }
    pub fn partial_eval(
        &self,
        known: &[bool],
        policy: &super::PartialEvalPolicy,
    ) -> Result<super::PartialEvalResult> {
        self.program.partial_eval(known, policy)
    }
    pub fn with_jvp(self, rule: &Program) -> Result<Self> {
        let mut d = Self::new(&self.name, self.version, self.program.custom_jvp(rule)?)?;
        d.kind = self.kind;
        Ok(d)
    }
    pub fn with_vjp(self, rule: &Program, supports_higher_order: bool) -> Result<Self> {
        let mut d = Self::new(
            &self.name,
            self.version,
            self.program.custom_vjp(rule, supports_higher_order)?,
        )?;
        d.kind = self.kind;
        Ok(d)
    }
    fn builtin(op: &Primitive, inputs: &[TensorSpec]) -> Result<Self> {
        let args = inputs.iter().collect::<Vec<_>>();
        let spec = op.infer(&args)?;
        let mut trace = Trace::new(inputs)?;
        let ids = (0..inputs.len()).collect::<Vec<_>>();
        let outputs = if let Primitive::Loop(l) = op
            && l.scan()
            && !l.info.history
            && l.info.input.is_none()
        {
            let mut history = l.clone();
            history.info.history = true;
            let y = history.infer(&args)?;
            trace.push_many(&[op.clone(), Primitive::Loop(history)], &ids, &[spec, y])?
        } else {
            vec![trace.push(op.clone(), &ids, &spec)?]
        };
        let program = trace.finish(inputs.to_vec(), &outputs)?;
        Ok(Self {
            id: None,
            kind: Some(op.kind()),
            name: op.name().into(),
            version: op.rule().version,
            program,
        })
    }
    pub fn query(&self, transform: PrimitiveTransform) -> PrimitiveCapability {
        let p = &self.program;
        PrimitiveCapability {
            name: self.name.clone(),
            version: self.version,
            transform,
            outputs: p.output_specs(),
            input_tangents: PrimitiveTangent::inputs(p.inputs(), Some(p)),
            restriction: transform.check(self).err().map(|e| e.to_string()),
        }
    }
    pub fn matrix(&self) -> Vec<PrimitiveCapability> {
        PrimitiveTransform::MATRIX
            .iter()
            .map(|&t| self.query(t))
            .collect()
    }
}

#[derive(Default, Debug)]
pub struct PrimitiveRegistry {
    entries: HashMap<String, PrimitiveDefinition>,
}

impl PrimitiveRegistry {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn builtins(&self) -> &'static [BuiltinRule] {
        &BUILTINS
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
            .filter_map(|d| d.id.clone())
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
        self.register_primitive(PrimitiveDefinition::new(name, version, decomposition)?)
    }

    pub fn register_primitive(&mut self, definition: PrimitiveDefinition) -> Result<PrimitiveId> {
        self.install(definition, |_| Ok(()))
    }
    /// Validate all lowering replacements before publishing any part of a version.
    pub fn register_with_lowerings(
        &mut self,
        definition: PrimitiveDefinition,
        backends: &mut super::BackendRegistry,
        lowerings: &[(&str, &Program)],
    ) -> Result<PrimitiveId> {
        self.install(definition, |d| backends.register_lowerings(d, lowerings))
    }
    fn install(
        &mut self,
        mut definition: PrimitiveDefinition,
        prepare: impl FnOnce(&PrimitiveDefinition) -> Result<()>,
    ) -> Result<PrimitiveId> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let name = &definition.name;
        let version = definition.version;
        let identity = match self.entries.get(name).and_then(|d| d.id()) {
            Some(previous) => {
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
            name: name.clone(),
            identity,
            version,
        };
        definition.id = Some(id.clone());
        prepare(&definition)?;
        self.entries.insert(name.clone(), definition);
        Ok(id)
    }

    pub fn get(&self, id: &PrimitiveId) -> Result<&PrimitiveDefinition> {
        let d = self
            .entries
            .get(id.name())
            .ok_or_else(|| invalid("unregistered primitive"))?;
        let registered = d.id().expect("registered definition");
        if registered.identity != id.identity {
            return Err(invalid("foreign primitive identity"));
        }
        if registered.version != id.version {
            return Err(invalid("stale primitive rule version"));
        }
        Ok(d)
    }
    pub fn resolve(&self, id: &PrimitiveId) -> Result<&Program> {
        Ok(self.get(id)?.program())
    }

    /// Bind attributes and validate the input signature before applying any rule.
    pub fn definition<'a>(
        &self,
        op: impl Into<PrimitiveRef<'a>>,
        inputs: &[TensorSpec],
    ) -> Result<PrimitiveDefinition> {
        match op.into() {
            PrimitiveRef::Builtin(op) => PrimitiveDefinition::builtin(op, inputs),
            PrimitiveRef::Extension(id) => {
                let d = self.get(id)?;
                if d.program.inputs() != inputs {
                    return Err(invalid("primitive input signature mismatch"));
                }
                Ok(d.clone())
            }
        }
    }

    /// Invalid identities are errors. Signature rejection is a capability
    /// result with a diagnostic and no inferred outputs.
    pub fn query<'a>(
        &self,
        op: impl Into<PrimitiveRef<'a>>,
        inputs: &[TensorSpec],
        transform: PrimitiveTransform,
    ) -> Result<PrimitiveCapability> {
        let op = op.into();
        let (name, version) = match op {
            PrimitiveRef::Builtin(p) => (p.name(), p.rule().version),
            PrimitiveRef::Extension(id) => {
                self.get(id)?;
                (id.name(), id.version())
            }
        };
        Ok(match self.definition(op, inputs) {
            Ok(d) => d.query(transform),
            Err(err) => PrimitiveCapability {
                name: name.into(),
                version,
                transform,
                input_tangents: PrimitiveTangent::inputs(inputs, None),
                outputs: vec![],
                restriction: Some(err.to_string()),
            },
        })
    }
}
