//! Static contracts for the primary Rust entry points of registered operations.

macro_rules! labels {
    ($ty:ident { $($variant:ident => $name:literal,)+ }) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[non_exhaustive]
        pub enum $ty { $($variant,)+ }

        impl $ty {
            pub const fn name(self) -> &'static str {
                match self { $(Self::$variant => $name,)+ }
            }
        }
    };
}

labels! {
    OpFamily {
        Access => "access",
        Advanced => "advanced",
        Basic => "basic",
        Construction => "construction",
        Contractions => "contractions",
        Convert => "convert",
        Counts => "counts",
        Elementwise => "elementwise",
        Factories => "factories",
        Index => "index",
        Join => "join",
        Linalg => "linalg",
        Linear => "linear",
        Masks => "masks",
        Matmul => "matmul",
        Numerics => "numerics",
        Ordering => "ordering",
        Padding => "padding",
        Quantization => "quantization",
        Reductions => "reductions",
        Sampling => "sampling",
        Sequence => "sequence",
        Slice => "slice",
        Spatial => "spatial",
        Spectral => "spectral",
        View => "view",
    }
}

labels! {
    OpKind {
        Kernel => "kernel",
        View => "view",
        Composite => "composite",
        Factory => "factory",
        InPlace => "in_place",
        Transfer => "transfer",
    }
}

labels! {
    OpOutput {
        Tensor => "tensor",
        Pair => "pair",
        Triple => "triple",
        List => "list",
        Iterator => "iterator",
        Bool => "bool",
        Index => "index",
        Unit => "unit",
    }
}

/// Number of tensor operands including the receiver and any supplied optional tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpArity {
    Fixed(usize),
    /// Inclusive lower and upper bounds.
    Range(usize, usize),
    /// Minimum length of a variable input list.
    Variadic(usize),
}

impl OpArity {
    pub const fn bounds(self) -> (usize, Option<usize>) {
        match self {
            Self::Fixed(n) => (n, Some(n)),
            Self::Range(min, max) => (min, Some(max)),
            Self::Variadic(min) => (min, None),
        }
    }

    pub fn accepts(self, count: usize) -> bool {
        let (min, max) = self.bounds();
        count >= min && max.is_none_or(|limit| count <= limit)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpSchema {
    pub inputs: OpArity,
    /// Successful return value, excluding the Result wrapper.
    pub output: OpOutput,
    /// Non-tensor arguments in Rust signature order, including index specifications.
    pub parameters: &'static [&'static str],
}
