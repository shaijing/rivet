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
    /// Aggregate restrictions over declared dependencies in automatic probe order.
    pub fn coverage(
        &self,
    ) -> impl Iterator<Item = (PrimitiveTransform, Option<&'static str>)> + '_ {
        PrimitiveTransform::MATRIX
            .iter()
            .map(|&t| (t, self.restriction(t)))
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

// Each dialect form can select one family. In particular, index updates
// have both a unary zero-base form and a binary explicit-base form.
const MAX_FORMS: usize = {
    let mut max = 0;
    let mut i = 0;
    while i < OpKind::ALL.len() {
        let n = OpKind::ALL[i].dialect_forms().len();
        if n > max {
            max = n;
        }
        i += 1;
    }
    max
};
type Families = [Option<&'static super::BuiltinRule>; MAX_FORMS];
static RULES: [Families; OpKind::ALL.len()] = {
    let mut table: [Families; OpKind::ALL.len()] = [[None; MAX_FORMS]; OpKind::ALL.len()];
    let mut i = 0;
    while i < super::BUILTINS.len() {
        let rule = &super::BUILTINS[i];
        let mut j = 0;
        while j < rule.kinds.len() {
            let kind = rule.kinds[j];
            let forms = kind.dialect_forms();
            let row = &mut table[kind as usize];
            let mut slot = 0;
            if let Some(arity) = rule.arity {
                while slot < forms.len() && !forms[slot].operands.accepts(arity) {
                    slot += 1;
                }
            }
            assert!(slot < forms.len(), "invalid primitive arity");
            assert!(row[slot].is_none(), "duplicate primitive family");
            row[slot] = Some(rule);
            j += 1;
        }
        i += 1;
    }
    let mut k = 0;
    while k < OpKind::ALL.len() {
        let kind = OpKind::ALL[k];
        if !matches!(kind.schema().category, crate::Category::Structural) {
            let mut slot = 0;
            while slot < kind.dialect_forms().len() {
                assert!(table[k][slot].is_some(), "missing primitive family");
                slot += 1;
            }
        }
        k += 1;
    }
    table
};

impl PrimitiveRegistry {
    fn describe(
        &self,
        kind: OpKind,
        op: Option<BackendOp>,
        device: &Device,
        dtype: DType,
        order: usize,
    ) -> OperationCapability {
        let rules = kind
            .leaf_kinds()
            .iter()
            .flat_map(|&k| {
                RULES[k as usize]
                    .iter()
                    .flatten()
                    .map(move |&rules| PrimitiveRule {
                        kind: k,
                        name: k.name(),
                        rules,
                    })
            })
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
        let mut out = String::from("# Operation capabilities\n\n");
        writeln!(out, "Device {:?}, dtype `{}`, derivative order {order}. Generated by `bench/validation/check_primitive_rules.py`.", device.location(), dtype.name()).expect("string");
        out.push_str("\nEager and AD describe device calls. Semantic arity excludes static attributes. \
            [Transform columns](primitive-rules.md#transform-probes) check all declared dependencies. \
            ✓ indicates coverage, × a restriction, and — no entry. Use `OperationCapability.coverage()` for reasons.\n\n\
            [Jump to transform coverage](#transform-coverage)\n\n## Device calls and schemas\n\n");
        super::matrix::write_header(
            &mut out,
            &[
                "API",
                "OpKind",
                "Category",
                "Inputs",
                "Outputs",
                "Schema effects",
                "Kernel",
                "Route",
                "Dialect",
                "Dependencies",
                "Eager",
                "AD",
            ],
            &[],
        );
        let flag = |v| match v {
            Some(true) => "✓",
            Some(false) => "×",
            None => "—",
        };
        let rows = self.operation_catalog(device, dtype, order)?;
        for row in &rows {
            let s = row.kind.schema();
            let deps = s
                .dependencies()
                .iter()
                .map(|k| k.name())
                .collect::<Vec<_>>()
                .join(", ");
            let kernel = match row.kind.kernel_kind() {
                Some(k) if k != row.kind => format!("{} ({})", s.kernel.name(), k.name()),
                _ => s.kernel.name().to_owned(),
            };
            let dialect = match row.kind.dialect_forms() {
                [] => "—".to_string(),
                forms => forms.iter().map(|f| f.name).collect::<Vec<_>>().join(", "),
            };
            writeln!(
                out,
                "| `{}` | `{}` | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                row.name(),
                s.name,
                s.category.name(),
                s.operands,
                s.results,
                s.effects.name(),
                kernel,
                s.implementation.name(),
                dialect,
                deps,
                flag(row.forward),
                flag(row.backward)
            )
            .expect("string");
        }
        out.push_str("\n## Transform coverage\n\n");
        super::matrix::write_header(&mut out, &["API"], PrimitiveTransform::MATRIX);
        for row in rows {
            write!(out, "| `{}` |", row.name()).expect("string");
            for (_, reason) in row.coverage() {
                let cell = flag((!row.rules.is_empty()).then_some(reason.is_none()));
                write!(out, " {cell} |").expect("string");
            }
            out.push('\n');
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
