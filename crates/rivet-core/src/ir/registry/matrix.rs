//! Declaration coverage, separate from signature-specific probes.
use super::{BuiltinRule, JetRule, PrimitiveRegistry, PrimitiveTransform as T};
use crate::ir::LoweringRule;
use crate::ir::backend::lowering;
use std::fmt::Write;

/// One public spelling of an attribute-bearing family. The arity distinguishes
/// zero-base index transposes from additive updates with an explicit base.
#[derive(Clone, Copy, Debug)]
pub struct PrimitiveRule {
    pub name: &'static str,
    pub rules: &'static BuiltinRule,
}
impl PrimitiveRule {
    pub fn native(self) -> LoweringRule {
        lowering::native(self.rules.kind, self.name)
    }
    pub fn cuda(self) -> LoweringRule {
        lowering::cuda(self.rules.kind, self.name)
    }
    /// A restriction can be conditional. Use PrimitiveDefinition::query for
    /// the actual attributes, nested programs, shapes and precision.
    pub fn restriction(self, t: T) -> Option<&'static str> {
        match (t, self.name) {
            (T::Compile | T::Native, _) => self.native().restriction(),
            (T::Cuda, _) => self.cuda().restriction(),
            (T::Jet, _) if self.rules.jet == JetRule::Unsupported => Some("no loop series rule"),
            (T::Linearize | T::Jvp | T::Vjp | T::Grad | T::Jet, "first_order_only") => {
                Some("higher derivatives disabled")
            }
            (T::Linearize | T::Jvp | T::Jet, "custom_vjp") => Some("requires higher-order support"),
            (T::Vmap, "random_uniform" | "random_normal") => {
                Some("requires explicit randomness policy")
            }
            (T::Vmap | T::Jet, _) if self.rules.arity == Some(0) => {
                Some("requires enclosing input")
            }
            _ => None,
        }
    }
}

impl PrimitiveRegistry {
    pub fn capability_matrix(&self) -> Vec<PrimitiveRule> {
        let mut rows = self
            .builtins()
            .iter()
            .flat_map(|rules| {
                rules
                    .names
                    .iter()
                    .map(move |&name| PrimitiveRule { name, rules })
            })
            .collect::<Vec<_>>();
        rows.sort_unstable_by_key(|r| (r.name, r.rules.arity));
        rows
    }
    pub fn matrix_markdown(&self) -> String {
        let mut text = String::from(
            "# Primitive 规则覆盖表\n\n由 `PrimitiveRegistry.matrix_markdown()` 生成。✓ 表示已注册规则。具体签名、嵌套区域和设备仍可能受限。Native 与 CUDA 两列检查降级规则，不启动编译器或设备。\n\n| Primitive | Arity | Infer | JVP | VJP | vmap | Jet | Partial evaluation | Effects | Native | CUDA |\n|---|---:|---|---|---|---|---|---|---|---|---|\n",
        );
        for row in self.capability_matrix() {
            let cell = |t| row.restriction(t).unwrap_or("✓");
            let arity = row
                .rules
                .arity
                .map_or_else(|| "region".to_string(), |n| n.to_string());
            writeln!(
                text,
                "| `{}` | {} | {} | {} | {} | {} | {} | {:?} | {:?} | {} | {} |",
                row.name,
                arity,
                cell(T::Infer),
                cell(T::Jvp),
                cell(T::Vjp),
                cell(T::Vmap),
                cell(T::Jet),
                row.rules.partial_eval,
                row.rules.effects,
                cell(T::Native),
                cell(T::Cuda)
            )
            .expect("write string");
        }
        text
    }
}
