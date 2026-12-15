primitive! {
    Loop, infer Specific, jvp Loop => emit(|ctx| ctx.loop_region()),
    batch Loop, jet Unsupported, partial Runtime, effects Loop,
}
