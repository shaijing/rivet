primitive! {
    Min, infer Specific, jvp Diagonal => emit(|ctx| ctx.diagonal()),
    batch Reduce, jet Chain, partial Fold, effects Pure,
}

pub(crate) use crate::ir::linear::nonlinear::reduction_slope as coefficient;
