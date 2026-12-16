macro_rules! attributes {
    ($next:ident $($rest:tt)*) => { $next! { $($rest)* {
        typed {
            DeviceCopy DeviceCopyOp "device_copy" "rivet.device_copy" 1 Transfer DataMovement Transfer Internal (Device) => 51 "shape/device_copy.rs";
            Factor FactorOp "factor" "rivet.factor" 1 LinearAlgebra LinearAlgebra Pure Internal (super::MatrixFunction) => 34 "linalg/factor.rs";
            FactorJvp FactorJvpOp "factor_jvp" "rivet.factor_jvp" 2 LinearAlgebra LinearAlgebra Pure Internal (super::MatrixFunction) => 35 "linalg/factor_jvp.rs";
            FactorVjp FactorVjpOp "factor_vjp" "rivet.factor_vjp" 2 LinearAlgebra LinearAlgebra Pure Internal (super::MatrixFunction) => 36 "linalg/factor_vjp.rs";

            #[doc = "A captured value without history. Pass tracked values as inputs."]
            Constant ConstantOp "constant" "rivet.constant" 0 Creation Creation Pure Internal (Tensor) => 44 "creation/constant.rs";
            #[doc = "A rank-zero literal with explicit storage precision."]
            Scalar ScalarOp "scalar" "rivet.scalar" 0 Creation Creation Pure Internal (f64, DType) => 45 "creation/scalar.rs";
            Powf PowfOp "powf" "rivet.powf" 1 Elementwise Elementwise Pure Direct (f64) => 5 "arithmetic/powf.rs";
            Min MinOp "min" "rivet.min" 1 Reduction Reduction Pure Direct (Vec<usize>, bool) => 49 "reduction/min.rs";
            Max MaxOp "max" "rivet.max" 1 Reduction Reduction Pure Direct (Vec<usize>, bool) => 50 "reduction/max.rs";
            #[doc = "Mean over nonempty groups, optionally retaining singleton axes."]
            Mean MeanOp "mean" "rivet.mean" 1 Reduction Reduction Pure Direct (Vec<usize>, bool) => 48 "reduction/mean.rs";
            Permute PermuteOp "permute" "rivet.permute" 1 Shape View Pure Direct (Vec<usize>) => 56 "shape/permute.rs";
            #[doc = "Cast between differentiable floating-point formats."]
            Cast CastOp "cast" "rivet.cast" 1 Elementwise Elementwise Pure Direct (DType) => 58 "shape/cast.rs";
            #[doc = "Sum over the indicated axes, optionally retaining singleton axes."]
            Sum SumOp "sum" "rivet.sum" 1 Reduction Reduction Pure Direct (Vec<usize>, bool) => 47 "reduction/sum.rs";
            Reshape ReshapeOp "reshape" "rivet.reshape" 1 Shape View Pure Direct (Shape) => 55 "shape/reshape.rs";
            Broadcast BroadcastOp "broadcast" "rivet.broadcast" 1 Shape View Pure Direct (Shape) => 57 "shape/broadcast.rs";
        }
    } } };
}
