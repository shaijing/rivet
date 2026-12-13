//! Kernel selectors describe the operation after tensor-level lowering.
//! For example, Add, AddScalar and BroadcastAdd all use BinaryOp::Add.
//! Converting a selector returns its canonical operation, not the call form.
mod registry;
pub use registry::BackendOp;
pub use rivet_ops::{
    Arity, ArityRelation, AttrKind, AttrSchema, Category, DecompositionSchema, DialectForm,
    Effects, Implementation, IndexDirection, IndexMode, KernelFamily, KernelSelector,
    MemoryBehavior, OpKind, OpSchema, OpStructure, RuntimeReason, ShapeRule, Signature, TypeRule,
};

// Referencing the registry variant here makes an unregistered selector a
// compile error. Parameters such as decimal places only affect execution.
macro_rules! kernel_ops {
    ($(#[$attr:meta])* $vis:vis enum $kind:ident {
        $($variant:ident $(($field:ident: $param:ty))?),+ $(,)?
    }) => {
        $(#[$attr])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        $vis enum $kind {
            $($variant $(($param))?),+
        }

        impl From<$kind> for OpKind{
            fn from(op:$kind)->Self{BackendOp::from(op).kind()}
        }
        impl From<$kind> for BackendOp {
            fn from(op: $kind) -> Self {
                match op {
                    $($kind::$variant $(($field))? => Self::$variant),+
                }
            }
        }
    };
}

kernel_ops! {
    /// Pairwise arithmetic and extrema.
    pub enum BinaryOp { Add, Sub, Mul, Div, Minimum, Maximum }
}

kernel_ops! {
    /// Element-wise comparisons that produce masks.
    pub enum CmpOp { Eq, Ne, Lt, Le, Gt, Ge }
}

kernel_ops! {
    /// Value and index reductions.
    pub enum ReduceOp { Sum, Min, Max, ArgMin, ArgMax }
}

kernel_ops! {
    /// Arithmetic on one operand.
    pub enum UnaryOp { Neg, Abs }
}

kernel_ops! {
    pub(crate) enum ElementwiseOp {
        Exp, Log, Log1p, Expm1, Sqrt, Recip, Rsqrt,
        Floor, Ceil, Trunc, Sign, RoundTo(_decimals: i32),
    }
}

impl ElementwiseOp {
    pub(crate) fn name(self) -> &'static str {
        BackendOp::from(self).name()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selectors_resolve_to_canonical_backend_names() {
        assert_eq!(BackendOp::from(BinaryOp::Add), BackendOp::Add);
        assert_eq!(BackendOp::from(CmpOp::Ge).name(), "ge");
        assert_eq!(BackendOp::from(ReduceOp::ArgMax).name(), "argmax");
        assert_eq!(BackendOp::from(UnaryOp::Neg).name(), "neg");
        for decimals in [-2, 0, 3] {
            assert_eq!(ElementwiseOp::RoundTo(decimals).name(), "round_to");
        }
    }
}
