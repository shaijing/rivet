use super::OpKind;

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

macro_rules! classification {
    ($vis:vis $name:ident { $($variant:ident,)* }) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        $vis enum $name { $($variant,)* }
        impl $name {
            pub const fn name(self)->&'static str {
                match self {$(Self::$variant=>stringify!($variant),)*}
            }
        }
    };
}
pub(crate) use classification;
classification! { pub Category {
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
}}
classification! { pub KernelFamily {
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
}}
classification! { pub Effects {
    Pure,
    Random,
    Guard,
    Nested,
    Transfer,
}}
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
        self.signature().accepts(inputs, outputs)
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
        self.leaf_kinds().to_vec()
    }
    /// Borrowed, allocation-free after the first query of a composite.
    pub fn leaf_kinds(self) -> &'static [Self] {
        use std::sync::OnceLock;
        static CACHE: [OnceLock<Box<[OpKind]>>; OpKind::ALL.len()] =
            [const { OnceLock::new() }; OpKind::ALL.len()];
        let i = self as usize;
        match self.schema().implementation {
            Implementation::RuntimeOnly => &[],
            Implementation::Primitive(_) | Implementation::IrOnly => &Self::ALL[i..=i],
            Implementation::Composite(deps) => CACHE[i].get_or_init(|| {
                let mut seen = [false; OpKind::ALL.len()];
                deps.iter()
                    .flat_map(|k| k.leaf_kinds())
                    .copied()
                    .filter(|&k| !std::mem::replace(&mut seen[k as usize], true))
                    .collect()
            }),
        }
    }
    /// Canonical selector for call forms sharing a binary kernel.
    pub fn kernel_kind(self) -> Option<Self> {
        match self.schema().kernel_selector() {
            super::KernelSelector::None => None,
            super::KernelSelector::Shared(k) => Some(k),
            super::KernelSelector::SelfOp => Some(self),
        }
    }
    pub const fn dialect_for(self, arity: usize) -> Option<&'static str> {
        let forms = self.dialect_forms();
        let mut i = 0;
        while i < forms.len() {
            if forms[i].operands.accepts(arity) {
                return Some(forms[i].name);
            }
            i += 1;
        }
        None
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
    assert!(schema.kind as usize == i);
    assert!(!schema.name.is_empty());
    assert!(schema.accepts(schema.operands.min(), schema.results.min()));
    let forms = kind.dialect_forms();
    assert!(forms.is_empty() == schema.dialect.is_none());
    assert!(
        forms.is_empty()
            == matches!(
                schema.implementation,
                Implementation::Composite(_) | Implementation::RuntimeOnly
            )
    );
    if !forms.is_empty() {
        assert!(forms[0].operands.min() == schema.operands.min());
        match (forms[forms.len() - 1].operands.max(), schema.operands.max()) {
            (Some(a), Some(b)) => assert!(a == b),
            (None, None) => (),
            _ => panic!("incomplete dialect forms"),
        }
    }
    let attrs = schema.attributes();
    let mut a = 0;
    while a < attrs.len() {
        assert!(!attrs[a].name.is_empty());
        let mut b = 0;
        while b < a {
            let x = attrs[a].name.as_bytes();
            let y = attrs[b].name.as_bytes();
            if x.len() == y.len() {
                let mut pos = 0;
                while pos < x.len() && x[pos] == y[pos] {
                    pos += 1;
                }
                assert!(pos < x.len(), "duplicate attribute");
            }
            b += 1;
        }
        a += 1;
    }
    let mut f = 0;
    while f < forms.len() {
        let form = forms[f];
        assert!(!form.name.is_empty());
        assert!(form.operands.accepts(form.operands.min()));
        assert!(schema.operands.accepts(form.operands.min()));
        if f > 0 {
            assert!(matches!(forms[f-1].operands.max(),Some(n) if n+1==form.operands.min()));
        }
        f += 1;
    }
    if let Some(sig) = schema.device_signature() {
        assert!(sig.accepts(sig.operands.min(), sig.results.min()));
    }
    if let super::KernelSelector::Shared(k) = schema.kernel_selector() {
        assert!(matches!(
            k.schema().kernel_selector(),
            super::KernelSelector::SelfOp
        ));
        assert!(k.schema().kernel as usize == schema.kernel as usize);
    }
    if let Some(recipe) = schema.decomposition() {
        let mut r = 0;
        while r < recipe.required.len() {
            let mut d = 0;
            while d < recipe.possible.len()
                && recipe.possible[d] as usize != recipe.required[r] as usize
            {
                d += 1;
            }
            assert!(d < recipe.possible.len(), "undeclared required dependency");
            r += 1;
        }
    }
    if let Implementation::Composite(parts) = schema.implementation {
        assert!(!parts.is_empty(), "empty composite");
        let mut j = 0;
        while j < parts.len() {
            let dep = parts[j];
            let mut prev = 0;
            while prev < j {
                assert!(parts[prev] as usize != dep as usize, "duplicate dependency");
                prev += 1;
            }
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
        assert!(OpKind::ALL[i] as usize == i);
        validate(OpKind::ALL[i], &mut marks);
        i += 1;
    }
};
