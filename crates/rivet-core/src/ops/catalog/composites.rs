macro_rules! composites {
    ($next:ident $($rest:tt)*) => { $next! { $($rest)* {
        composites {
            WeightedSquaredError "weighted_squared_error" Reduction 3 [Sub,Mul,Sum];
            LtScalar "lt_scalar" Comparison 1 [Scalar,Constant,Less];
            Atan2Scalar "atan2_scalar" Elementwise 1 [Scalar,Atan2];
            HypotScalar "hypot_scalar" Elementwise 1 [Scalar,Hypot];
        }
    } } };
}
