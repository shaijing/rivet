/// Runtime operation selected by the small CPU kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Minimum,
    Maximum,
}

/// Element-wise comparison selected by the CPU backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// Reduction selected by the CPU backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Min,
    Max,
    ArgMin,
    ArgMax,
}

/// Runtime unary operation selected by the small CPU kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Abs,
}

#[derive(Clone, Copy)]
pub(crate) enum ElementwiseOp {
    Exp,
    Log,
    Log1p,
    Expm1,
    Sqrt,
    Recip,
    Rsqrt,
    Floor,
    Ceil,
    Trunc,
    Sign,
    RoundTo(i32),
}

impl ElementwiseOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Exp => "exp",
            Self::Log => "log",
            Self::Log1p => "log1p",
            Self::Expm1 => "expm1",
            Self::Sqrt => "sqrt",
            Self::Recip => "recip",
            Self::Rsqrt => "rsqrt",
            Self::Floor => "floor",
            Self::Ceil => "ceil",
            Self::Trunc => "trunc",
            Self::Sign => "sign",
            Self::RoundTo(_) => "round_to",
        }
    }
}
