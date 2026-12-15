macro_rules! predicates {
    ($next:ident $($rest:tt)*) => { $next! { $($rest)* {
        plain {
            Less LessOp "lt" "rivet.lt" 2 Comparison Comparison Pure Direct [];
            Eq EqOp "eq" "rivet.eq" 2 Comparison Comparison Pure Direct [];
            Ne NeOp "ne" "rivet.ne" 2 Comparison Comparison Pure Direct [];
            Le LeOp "le" "rivet.le" 2 Comparison Comparison Pure Direct [];
            Ge GeOp "ge" "rivet.ge" 2 Comparison Comparison Pure Direct [];
            LoopGuard LoopGuardOp "loop_guard" "rivet.loop_guard" 2 ControlFlow None Guard Internal [];
            LoopIndex LoopIndexOp "loop_index" "rivet.loop_index" 1 ControlFlow None Guard Internal [];
            StopGradient StopGradientOp "stop_gradient" "rivet.stop_gradient" 1 Autodiff None Pure Internal [];
        }
    } } };
}
