primitive! {
    Branch, infer Specific, jvp Branch => emit(|ctx| ctx.branch()),
    batch Branch, jet Branch, partial Runtime, effects Branch,
}
