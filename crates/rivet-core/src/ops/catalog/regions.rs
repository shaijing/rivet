macro_rules! regions {
    ($next:ident $($rest:tt)*) => { $next! { $($rest)* {
        semantic {
            Scan "scan" "rivet.scan" ControlFlow Region Nested Internal, V(2), Range(1,2);
            While "while" "rivet.while" ControlFlow Region Nested Internal, Range(1,2), N(1);
            For "for" "rivet.for" ControlFlow Region Nested Internal, V(2), N(1);
            Cond "cond" "rivet.cond" ControlFlow Region Nested Internal, V(2), N(1);
            Switch "switch" "rivet.switch" ControlFlow Region Nested Internal, V(2), N(1);
            Checkpoint "checkpoint" "rivet.checkpoint" Autodiff Region Nested Internal, N(1), N(1);
            CustomJvp "custom_jvp" "rivet.custom_jvp" Autodiff Region Pure Internal, V(2), N(1);
            CustomVjp "custom_vjp" "rivet.custom_vjp" Autodiff Region Pure Internal, V(2), N(1);
            FirstOnly "first_order_only" "rivet.first_order_only" Autodiff Region Pure Internal, V(2), N(1);
            Call "call" "rivet.call" Structural Region Nested Internal, V(0), V(0);
            Bound "bound" "rivet.bound" Structural None Nested Internal, V(0), V(1);
            Return "return" "rivet.return" Structural None Pure Internal, V(0), N(0);
            Yield "yield" "rivet.yield" Structural None Pure Internal, V(0), N(0);
        }
        region {
            Checkpoint Remat(std::sync::Arc<super::Program>) arity Some(1) => 66 "autodiff/checkpoint.rs";
            Loop Loop(super::loops::Loop) kinds [Scan, While, For] arity None => 63 "control/loop_region.rs";
            Branch Branch(super::Branch) kinds [Cond, Switch] arity None => 64 "control/branch.rs";
            Custom Custom(super::linear::CustomDerivative) kinds [CustomJvp, CustomVjp, FirstOnly] arity None => 67 "autodiff/custom.rs";
        }
    } } };
}
