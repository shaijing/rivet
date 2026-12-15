primitive! {
    Sigmoid, infer Preserve, jvp Diagonal => emit(|ctx| ctx.diagonal()),
    batch Unary, jet Chain, partial Fold, effects Pure,
}

pub(crate) use crate::ir::linear::nonlinear::sigmoid_slope as coefficient;
