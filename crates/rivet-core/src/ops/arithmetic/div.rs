primitive! {
    Div, infer Binary, jvp Diagonal => emit(|ctx| ctx.diagonal()),
    batch Binary, jet Quotient, partial Fold, effects Pure,
}

pub(crate) use crate::ir::linear::nonlinear::quotient_slope as coefficient;
