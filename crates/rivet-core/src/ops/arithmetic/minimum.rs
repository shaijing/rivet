primitive! {
    Minimum, infer Binary, jvp Diagonal => emit(|ctx| ctx.diagonal()),
    batch Binary, jet Chain, partial Fold, effects Pure,
}

pub(crate) use crate::ir::linear::nonlinear::extrema_slope as coefficient;
