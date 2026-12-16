//! Declaration coverage, separate from signature-specific probes.
use super::{
    BatchingRule, BuiltinRule, JetRule, LinearizeRule, PrimitiveRegistry, PrimitiveTransform as T,
};
use crate::ir::LoweringRule;
use crate::ir::backend::lowering;
use std::fmt::Write;

/// One public spelling of an attribute-bearing family. The arity distinguishes
/// zero-base index transposes from additive updates with an explicit base.
#[derive(Clone, Copy, Debug)]
pub struct PrimitiveRule {
    pub kind: crate::OpKind,
    pub name: &'static str,
    pub rules: &'static BuiltinRule,
}
impl PrimitiveRule {
    pub fn native(self) -> LoweringRule {
        lowering::native(self.rules.family, self.kind)
    }
    pub fn cuda(self) -> LoweringRule {
        lowering::cuda(self.rules.family, self.kind)
    }
    /// Registered algorithm, when this transform has its own rule selector.
    pub fn algorithm(self, t: T) -> Option<&'static str> {
        Some(match t {
            T::Infer => self.rules.abstract_eval.name(),
            T::Linearize => self.rules.linearize.name(),
            T::Jvp => self.rules.jvp.name(),
            T::Vmap => self.rules.batching.name(),
            T::Jet => self.rules.jet.name(),
            T::PartialEval => self.rules.partial_eval.name(),
            T::Effects => self.rules.effects.name(),
            T::Native => self.native().name(),
            T::Cuda => self.cuda().name(),
            T::Execute | T::Vjp | T::Grad | T::Compile => return None,
        })
    }

    /// Declaration-level restrictions in automatic probe order.
    pub fn coverage(self) -> impl Iterator<Item = (T, Option<&'static str>)> {
        T::MATRIX.iter().map(move |&t| (t, self.restriction(t)))
    }

    /// A restriction can be conditional. Use PrimitiveDefinition::query for
    /// the actual attributes, nested programs, shapes and precision.
    pub fn restriction(self, t: T) -> Option<&'static str> {
        use crate::OpKind as K;
        match (t, self.kind) {
            (T::Compile | T::Native, _) => self.native().restriction(),
            (T::Cuda, _) => self.cuda().restriction(),
            (T::Linearize | T::Jvp | T::Vjp | T::Grad, _)
                if self.rules.linearize == LinearizeRule::FirstOrder =>
            {
                Some("first-order matrix derivative")
            }
            (T::Jet, _) if self.rules.jet == JetRule::Unsupported => {
                Some(match self.rules.linearize {
                    LinearizeRule::Factor | LinearizeRule::FirstOrder => "no matrix series rule",
                    LinearizeRule::Loop => "no loop series rule",
                    _ => "no series rule",
                })
            }
            (T::Linearize | T::Jvp | T::Vjp | T::Grad | T::Jet, K::FirstOnly) => {
                Some("higher derivatives disabled")
            }
            (T::Linearize | T::Jvp | T::Jet, K::CustomVjp) => Some("requires higher-order support"),
            (T::Vmap, _) if self.rules.batching == BatchingRule::Random => {
                Some("requires explicit randomness policy")
            }
            (T::Vmap | T::Jet, _) if self.rules.arity == Some(0) => {
                Some("requires enclosing input")
            }
            _ => None,
        }
    }
}

pub(super) fn write_header(out: &mut String, columns: &[&str], transforms: &[T]) {
    out.push('|');
    for name in columns
        .iter()
        .copied()
        .chain(transforms.iter().map(|t| t.name()))
    {
        write!(out, " {name} |").expect("write string");
    }
    out.push_str("\n|");
    out.push_str(&"---|".repeat(columns.len() + transforms.len()));
    out.push('\n');
}

impl PrimitiveRegistry {
    pub fn capability_matrix(&self) -> Vec<PrimitiveRule> {
        let mut rows = self
            .builtins()
            .iter()
            .flat_map(|rules| {
                rules.kinds.iter().map(move |&kind| PrimitiveRule {
                    kind,
                    name: kind.name(),
                    rules,
                })
            })
            .collect::<Vec<_>>();
        rows.sort_unstable_by_key(|r| (r.name, r.rules.arity));
        rows
    }
    pub fn matrix_markdown(&self) -> String {
        let mut text = String::from(
            "# Primitive rule coverage\n\nGenerated from the Rust registry by `bench/validation/check_primitive_rules.py`. \
             Each cell shows a registered algorithm, ✓ for coverage without a separate selector, or a restriction. \
             A declaration can still depend on the signature, nested regions and device. \
             Use `PrimitiveDefinition.query()` to check a concrete program.\n\n\
             ## Transform probes\n\n| Transform | Signature check |\n|---|---|\n",
        );
        for &t in T::ALL {
            writeln!(text, "| `{}` | {} |", t.name(), t.description()).expect("write string");
        }
        text.push_str("\n`compile` is opt-in and excluded from automatic probes and coverage columns.\n\n## Registered primitives\n\n");
        write_header(&mut text, &["Primitive", "Arity", "Version"], T::MATRIX);
        for row in self.capability_matrix() {
            let arity = row
                .rules
                .arity
                .map_or_else(|| "region".to_string(), |n| n.to_string());
            write!(text, "| `{}` | {arity} | {} |", row.name, row.rules.version)
                .expect("write string");
            for (t, reason) in row.coverage() {
                let cell = reason.or_else(|| row.algorithm(t)).unwrap_or("✓");
                write!(text, " {cell} |").expect("write string");
            }
            text.push('\n');
        }
        text
    }
}
