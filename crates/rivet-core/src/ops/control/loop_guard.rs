primitive! {
    LoopGuard, infer Specific, jvp Guard => emit(|ctx| ctx.guard()),
    batch Guard, jet Guard, partial Runtime, effects Guard,
}
