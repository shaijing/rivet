primitive! {
    Atan2, infer Binary, jvp Diagonal => emit(|ctx| ctx.diagonal()),
    batch Binary, jet Chain, partial Fold, effects Pure,
}

pub(crate) use crate::ir::linear::nonlinear::polar_slope as coefficient;
