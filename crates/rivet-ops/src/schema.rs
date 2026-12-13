use crate::OpKind;

/// Number of SSA operands or results. Static attributes are not operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Arity {
    Fixed(usize),
    Range(usize, usize),
    Variadic(usize),
}
impl Arity {
    pub const fn min(self) -> usize {
        match self {
            Self::Fixed(n) | Self::Range(n, _) | Self::Variadic(n) => n,
        }
    }
    pub const fn max(self) -> Option<usize> {
        match self {
            Self::Fixed(n) | Self::Range(_, n) => Some(n),
            Self::Variadic(_) => None,
        }
    }
    pub const fn accepts(self, n: usize) -> bool {
        n >= self.min()
            && match self.max() {
                Some(max) => n <= max,
                None => true,
            }
    }
}
impl std::fmt::Display for Arity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fixed(n) => write!(f, "{n}"),
            Self::Range(l, r) => write!(f, "{l}..={r}"),
            Self::Variadic(n) => write!(f, "{n}+"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Category {
    Elementwise,
    Comparison,
    Reduction,
    Shape,
    Indexing,
    Contraction,
    LinearAlgebra,
    Creation,
    Random,
    Special,
    NeuralNetwork,
    Spatial,
    Signal,
    Transfer,
    ControlFlow,
    Autodiff,
    Structural,
    Quantization,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelFamily {
    Unary,
    Binary,
    Comparison,
    Reduction,
    Elementwise,
    Gemm,
    LinearAlgebra,
    View,
    Index,
    DataMovement,
    Creation,
    Random,
    NeuralNetwork,
    Spatial,
    Convolution,
    Signal,
    Region,
    Composite,
    None,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Effects {
    Pure,
    Random,
    Guard,
    Nested,
    Transfer,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Implementation {
    Primitive(OpKind),
    /// Possible dependencies. Order and multiplicity depend on attributes.
    Composite(&'static [OpKind]),
    RuntimeOnly,
    IrOnly,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OpSchema {
    pub kind: OpKind,
    pub name: &'static str,
    pub dialect: Option<&'static str>,
    pub category: Category,
    pub kernel: KernelFamily,
    pub operands: Arity,
    pub results: Arity,
    pub effects: Effects,
    pub implementation: Implementation,
}
impl OpSchema {
    pub const fn dependencies(self) -> &'static [OpKind] {
        match self.implementation {
            Implementation::Composite(d) => d,
            _ => &[],
        }
    }
    pub const fn accepts(self, inputs: usize, outputs: usize) -> bool {
        self.operands.accepts(inputs) && self.results.accepts(outputs)
    }
}

impl Implementation {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Primitive(_) => "primitive",
            Self::Composite(_) => "composite",
            Self::RuntimeOnly => "runtime_only",
            Self::IrOnly => "ir_only",
        }
    }
}
impl OpKind {
    /// Ordered, distinct leaves in the declared decomposition DAG. A
    /// composite describes potential dependencies, not an executable graph.
    pub fn leaves(self) -> Vec<Self> {
        fn visit(
            kind: OpKind,
            seen: &mut std::collections::BTreeSet<OpKind>,
            out: &mut Vec<OpKind>,
        ) {
            if !seen.insert(kind) {
                return;
            }
            match kind.schema().implementation {
                Implementation::Composite(deps) => {
                    for &dep in deps {
                        visit(dep, seen, out)
                    }
                }
                Implementation::Primitive(_) | Implementation::IrOnly => out.push(kind),
                Implementation::RuntimeOnly => {}
            }
        }
        let mut out = vec![];
        visit(self, &mut Default::default(), &mut out);
        out
    }
    /// Canonical selector for call forms sharing a binary kernel.
    pub fn kernel_kind(self) -> Option<Self> {
        let schema = self.schema();
        match (schema.kernel, schema.implementation) {
            (KernelFamily::None | KernelFamily::Region | KernelFamily::Composite, _) => None,
            (KernelFamily::Binary, Implementation::Composite(parts)) => parts
                .iter()
                .copied()
                .find(|k| k.schema().kernel == KernelFamily::Binary),
            _ => Some(self),
        }
    }
    pub const fn dialect_for(self, arity: usize) -> Option<&'static str> {
        let schema = self.schema();
        if !schema.operands.accepts(arity) {
            return None;
        }
        match (self, arity) {
            (Self::IndexAdd | Self::ScatterAdd, 1) => Self::IndexSelect.schema().dialect,
            _ => schema.dialect,
        }
    }
}

// Reject invalid ranges, empty recipes and cycles while compiling the catalogue.
const fn validate(kind: OpKind, marks: &mut [u8]) {
    let i = kind as usize;
    if marks[i] == 2 {
        return;
    }
    assert!(marks[i] == 0, "cyclic operation dependency");
    marks[i] = 1;
    let schema = kind.schema();
    assert!(schema.operands.accepts(schema.operands.min()));
    assert!(schema.results.accepts(schema.results.min()));
    if let Implementation::Composite(parts) = schema.implementation {
        assert!(!parts.is_empty(), "empty composite");
        let mut j = 0;
        while j < parts.len() {
            let dep = parts[j];
            assert!(
                !matches!(dep.schema().implementation, Implementation::RuntimeOnly),
                "runtime-only decomposition dependency"
            );
            validate(dep, marks);
            j += 1;
        }
    }
    marks[i] = 2;
}

const _: () = {
    let mut marks = [0; OpKind::ALL.len()];
    let mut i = 0;
    while i < OpKind::ALL.len() {
        validate(OpKind::ALL[i], &mut marks);
        i += 1;
    }
};
