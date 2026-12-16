macro_rules! predicates {
    ($next:ident $($rest:tt)*) => { $next! { $($rest)* {
        plain {
            Less LessOp "lt" "rivet.lt" 2 Comparison Comparison Pure Direct [] => 39 "comparison/less.rs";
            Eq EqOp "eq" "rivet.eq" 2 Comparison Comparison Pure Direct [] => 40 "comparison/eq.rs";
            Ne NeOp "ne" "rivet.ne" 2 Comparison Comparison Pure Direct [] => 41 "comparison/ne.rs";
            Le LeOp "le" "rivet.le" 2 Comparison Comparison Pure Direct [] => 42 "comparison/le.rs";
            Ge GeOp "ge" "rivet.ge" 2 Comparison Comparison Pure Direct [] => 43 "comparison/ge.rs";
            LoopGuard LoopGuardOp "loop_guard" "rivet.loop_guard" 2 ControlFlow None Guard Internal [] => 61 "control/loop_guard.rs";
            LoopIndex LoopIndexOp "loop_index" "rivet.loop_index" 1 ControlFlow None Guard Internal [] => 62 "control/loop_index.rs";
            StopGradient StopGradientOp "stop_gradient" "rivet.stop_gradient" 1 Autodiff None Pure Internal [] => 65 "autodiff/stop_gradient.rs";
        }
    } } };
}
