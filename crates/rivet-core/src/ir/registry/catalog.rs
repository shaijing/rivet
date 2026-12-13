//! Join device declarations to structural IR rule coverage. Only a concrete
//! primitive definition can answer shape- and attribute-dependent questions.
use super::{PrimitiveDefinition, PrimitiveRegistry, PrimitiveRule, PrimitiveTransform, invalid};
use crate::{BackendOp, DType, Device, Implementation, OpKind, Result, ir::Program};
use std::fmt::Write;

#[derive(Clone, Debug)]
pub struct OperationCapability {
    pub kind: OpKind,
    pub backend: Option<BackendOp>,
    pub dtype: DType,
    pub order: usize,
    pub forward: Option<bool>,
    pub backward: Option<bool>,
    pub rules: Vec<PrimitiveRule>,
}

impl OperationCapability {
    pub fn name(&self) -> &'static str {
        self.backend
            .map_or_else(|| self.kind.name(), BackendOp::name)
    }
    /// Declaration-level check over all possible decomposition leaves.
    /// Signature probes remain available through PrimitiveRegistry::query.
    pub fn restriction(&self, t: PrimitiveTransform) -> Option<&'static str> {
        if self.kind.schema().implementation == Implementation::RuntimeOnly {
            return Some("no registered IR path");
        }
        if self.rules.is_empty() {
            return Some("structural IR operation");
        }
        if self
            .rules
            .iter()
            .any(|rule| !super::super::types::supports_dtype(rule.kind, self.dtype))
        {
            return Some("unsupported dtype for an IR primitive");
        }
        match t {
            PrimitiveTransform::Cuda if !matches!(self.dtype, DType::F32 | DType::F64) => {
                return Some("CUDA lowering requires F32 or F64");
            }
            PrimitiveTransform::Native | PrimitiveTransform::Compile
                if matches!(self.dtype, DType::F16 | DType::BF16) =>
            {
                return Some("native lowering does not support half precision");
            }
            _ => {}
        }
        self.rules.iter().find_map(|rule| {
            // Literal leaves within a decomposition have an enclosing trace.
            if matches!(t, PrimitiveTransform::Vmap | PrimitiveTransform::Jet)
                && rule.rules.arity == Some(0)
                && matches!(
                    self.kind.schema().implementation,
                    Implementation::Composite(_)
                )
            {
                return None;
            }
            rule.restriction(t)
        })
    }
}

impl PrimitiveRegistry {
    fn describe(
        &self,
        kind: OpKind,
        op: Option<BackendOp>,
        device: &Device,
        dtype: DType,
        order: usize,
    ) -> OperationCapability {
        // Builtins are static and shared across registries. Keep all arities
        // for a semantic kind, in declaration order, without indexing extensions.
        static RULES: std::sync::LazyLock<[Vec<PrimitiveRule>; OpKind::ALL.len()]> =
            std::sync::LazyLock::new(|| {
                let mut by_kind = std::array::from_fn(|_| Vec::new());
                for rules in super::BUILTINS {
                    for &kind in rules.kinds {
                        by_kind[kind as usize].push(PrimitiveRule {
                            kind,
                            name: kind.name(),
                            rules,
                        });
                    }
                }
                by_kind
            });
        let rules = kind
            .leaf_kinds()
            .iter()
            .flat_map(|&k| RULES[k as usize].iter().copied())
            .collect();
        OperationCapability {
            kind,
            backend: op,
            dtype,
            order,
            forward: op.map(|op| device.supports(op, dtype)),
            backward: op.map(|op| device.supports_backward_order(op, dtype, order)),
            rules,
        }
    }
    /// Accept either an exact device API spelling or a canonical IR name.
    pub fn operation(
        &self,
        name: &str,
        device: &Device,
        dtype: DType,
        order: usize,
    ) -> Result<OperationCapability> {
        if order == 0 {
            return Err(invalid("expected a positive derivative order"));
        }
        let kind =
            OpKind::from_name(name).ok_or_else(|| crate::Error::UnknownBackendOp(name.into()))?;
        let backend = name
            .parse::<BackendOp>()
            .ok()
            .or_else(|| BackendOp::ALL.iter().copied().find(|op| op.kind() == kind));
        Ok(self.describe(kind, backend, device, dtype, order))
    }

    /// Keep device call forms distinct, then append operations with no device API.
    pub fn operation_catalog(
        &self,
        device: &Device,
        dtype: DType,
        order: usize,
    ) -> Result<Vec<OperationCapability>> {
        if order == 0 {
            return Err(invalid("expected a positive derivative order"));
        }
        let mut rows = BackendOp::ALL
            .iter()
            .map(|&op| self.describe(op.kind(), Some(op), device, dtype, order))
            .collect::<Vec<_>>();
        for &kind in OpKind::ALL {
            if !kind.has_device_api() {
                rows.push(self.describe(kind, None, device, dtype, order))
            }
        }
        Ok(rows)
    }

    /// Generate a reproducible reference for a selected backend and precision.
    pub fn operation_matrix_markdown(
        &self,
        device: &Device,
        dtype: DType,
        order: usize,
    ) -> Result<String> {
        use PrimitiveTransform::*;
        let mut out = String::from("# Operation capabilities\n\n");
        writeln!(out, "Device {:?}, dtype `{}`, derivative order {order}. Generated by `bench/validation/check_primitive_rules.py`.", device.location(), dtype.name()).expect("string");
        out.push_str("\nDevice columns describe API calls. Semantic arity excludes static attributes. Transform and lowering columns check all declared dependencies. ✓ indicates coverage, × a restriction, and — no entry. See the [registry](primitives.md) for signature checks.\n\n");
        out.push_str("| API | OpKind | Category | Inputs | Outputs | Effects | Kernel | Route | Dialect | Dependencies | Eager | AD | JVP | VJP | vmap | Jet | Native | CUDA |\n");
        out.push_str("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n");
        let flag = |v| match v {
            Some(true) => "✓",
            Some(false) => "×",
            None => "—",
        };
        for row in self.operation_catalog(device, dtype, order)? {
            let s = row.kind.schema();
            let cell = |t| flag((!row.rules.is_empty()).then(|| row.restriction(t).is_none()));
            let deps = s
                .dependencies()
                .iter()
                .map(|k| k.name())
                .collect::<Vec<_>>()
                .join(", ");
            let kernel = match row.kind.kernel_kind() {
                Some(k) if k != row.kind => format!("{:?} ({})", s.kernel, k.name()),
                _ => format!("{:?}", s.kernel),
            };
            let dialect = match row.kind.dialect_forms() {
                [] => "—".to_string(),
                forms => forms.iter().map(|f| f.name).collect::<Vec<_>>().join(", "),
            };
            writeln!(out,"| `{}` | `{}` | {:?} | {} | {} | {:?} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                row.name(),s.name,s.category,s.operands,s.results,s.effects,kernel,s.implementation.name(),dialect,deps,flag(row.forward),flag(row.backward),
                cell(Jvp),cell(Vjp),cell(Vmap),cell(Jet),cell(Native),cell(Cuda)).expect("string");
        }
        Ok(out)
    }
}

impl PrimitiveDefinition {
    /// Check that an actual specialization uses only the registered dependencies.
    /// This checks structural coverage, not mathematical equivalence.
    pub fn decomposition(kind: OpKind, version: u64, program: Program) -> Result<Self> {
        let schema = kind.schema();
        if !matches!(schema.implementation, Implementation::Composite(_)) {
            return Err(invalid("expected a composite operation"));
        }
        if !schema.accepts(program.inputs().len(), program.outputs().len()) {
            return Err(invalid("decomposition signature mismatch"));
        }
        let leaves = kind.leaf_kinds();
        for op in program.operations() {
            if !leaves.contains(&op.kind) {
                return Err(crate::Error::Compilation(format!(
                    "undeclared dependency {} in {}",
                    op.name, schema.name
                )));
            }
        }
        let mut definition = Self::new(schema.name, version, program)?;
        definition.kind = Some(kind);
        Ok(definition)
    }
}
