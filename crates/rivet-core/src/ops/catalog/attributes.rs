macro_rules! attributes {
    ($next:ident $($rest:tt)*) => { $next! { $($rest)* {
        typed {
            DeviceCopy DeviceCopyOp "device_copy" "rivet.device_copy" 1 Transfer DataMovement Transfer Internal (Device);
            Factor FactorOp "factor" "rivet.factor" 1 LinearAlgebra LinearAlgebra Pure Internal (super::MatrixFunction);
            FactorJvp FactorJvpOp "factor_jvp" "rivet.factor_jvp" 2 LinearAlgebra LinearAlgebra Pure Internal (super::MatrixFunction);
            FactorVjp FactorVjpOp "factor_vjp" "rivet.factor_vjp" 2 LinearAlgebra LinearAlgebra Pure Internal (super::MatrixFunction);

            #[doc = "A captured value without history. Pass tracked values as inputs."]
            Constant ConstantOp "constant" "rivet.constant" 0 Creation Creation Pure Internal (Tensor);
            #[doc = "A rank-zero literal with explicit storage precision."]
            Scalar ScalarOp "scalar" "rivet.scalar" 0 Creation Creation Pure Internal (f64, DType);
            Powf PowfOp "powf" "rivet.powf" 1 Elementwise Elementwise Pure Direct (f64);
            Min MinOp "min" "rivet.min" 1 Reduction Reduction Pure Direct (Vec<usize>, bool);
            Max MaxOp "max" "rivet.max" 1 Reduction Reduction Pure Direct (Vec<usize>, bool);
            #[doc = "Mean over nonempty groups, optionally retaining singleton axes."]
            Mean MeanOp "mean" "rivet.mean" 1 Reduction Reduction Pure Direct (Vec<usize>, bool);
            Permute PermuteOp "permute" "rivet.permute" 1 Shape View Pure Direct (Vec<usize>);
            #[doc = "Cast between differentiable floating-point formats."]
            Cast CastOp "cast" "rivet.cast" 1 Elementwise Elementwise Pure Direct (DType);
            #[doc = "Sum over the indicated axes, optionally retaining singleton axes."]
            Sum SumOp "sum" "rivet.sum" 1 Reduction Reduction Pure Direct (Vec<usize>, bool);
            Reshape ReshapeOp "reshape" "rivet.reshape" 1 Shape View Pure Direct (Shape);
            Broadcast BroadcastOp "broadcast" "rivet.broadcast" 1 Shape View Pure Direct (Shape);
        }
    } } };
}
