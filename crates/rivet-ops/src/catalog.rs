//! The callback receives static descriptors. Algorithm implementations stay
//! in their owning crates. Wire names are literals for Pliron derive macros.
#[macro_export]
macro_rules! staged_operations {
    ($apply:ident $(,$context:tt)?) => { $apply! {
    $($context)?
    plain {
        Add AddOp "add" "rivet.add" 2 Elementwise Binary Pure Direct [];
        Sub SubOp "sub" "rivet.sub" 2 Elementwise Binary Pure Direct [];
        Mul MulOp "mul" "rivet.mul" 2 Elementwise Binary Pure Direct [];
        Div DivOp "div" "rivet.div" 2 Elementwise Binary Pure Direct [];
        Pow PowOp "pow" "rivet.pow" 2 Elementwise Elementwise Pure Direct [];
        Atan2 Atan2Op "atan2" "rivet.atan2" 2 Elementwise Elementwise Pure Direct [];
        Hypot HypotOp "hypot" "rivet.hypot" 2 Elementwise Elementwise Pure Direct [];
        Matmul MatmulOp "matmul" "rivet.matmul" 2 Contraction Gemm Pure Direct [];
        Minimum MinimumOp "minimum" "rivet.minimum" 2 Elementwise Binary Pure Direct [];
        Maximum MaximumOp "maximum" "rivet.maximum" 2 Elementwise Binary Pure Direct [];
        Abs AbsOp "abs" "rivet.abs" 1 Elementwise Unary Pure Direct [];
        Neg NegOp "neg" "rivet.neg" 1 Elementwise Unary Pure Direct [];
        Sin SinOp "sin" "rivet.sin" 1 Elementwise Elementwise Pure Direct [SameOperandsType,SameResultsType,SameOperandsAndResultType];
        Cos CosOp "cos" "rivet.cos" 1 Elementwise Elementwise Pure Direct [SameOperandsType,SameResultsType,SameOperandsAndResultType];
        Exp ExpOp "exp" "rivet.exp" 1 Elementwise Elementwise Pure Direct [];
        Log LogOp "log" "rivet.log" 1 Elementwise Elementwise Pure Direct [];
        Tanh TanhOp "tanh" "rivet.tanh" 1 Elementwise Elementwise Pure Direct [];
        Sqrt SqrtOp "sqrt" "rivet.sqrt" 1 Elementwise Elementwise Pure Direct [];
        Sigmoid SigmoidOp "sigmoid" "rivet.sigmoid" 1 Elementwise Elementwise Pure Direct [];
        WhereCond WhereCondOp "where_cond" "rivet.where_cond" 3 Elementwise Elementwise Pure Direct [];
        Less LessOp "lt" "rivet.lt" 2 Comparison Comparison Pure Direct [];
        Eq EqOp "eq" "rivet.eq" 2 Comparison Comparison Pure Direct [];
        Ne NeOp "ne" "rivet.ne" 2 Comparison Comparison Pure Direct [];
        Le LeOp "le" "rivet.le" 2 Comparison Comparison Pure Direct [];
        Ge GeOp "ge" "rivet.ge" 2 Comparison Comparison Pure Direct [];
        LoopGuard LoopGuardOp "loop_guard" "rivet.loop_guard" 2 ControlFlow None Guard Internal [];
        LoopIndex LoopIndexOp "loop_index" "rivet.loop_index" 1 ControlFlow None Guard Internal [];
        StopGradient StopGradientOp "stop_gradient" "rivet.stop_gradient" 1 Autodiff None Pure Internal [];
    }
    typed {
        Constant ConstantOp "constant" "rivet.constant" 0 Creation Creation Pure Internal;
        Scalar ScalarOp "scalar" "rivet.scalar" 0 Creation Creation Pure Internal;
        Powf PowfOp "powf" "rivet.powf" 1 Elementwise Elementwise Pure Direct;
        Min MinOp "min" "rivet.min" 1 Reduction Reduction Pure Direct;
        Max MaxOp "max" "rivet.max" 1 Reduction Reduction Pure Direct;
        Mean MeanOp "mean" "rivet.mean" 1 Reduction Reduction Pure Direct;
        Permute PermuteOp "permute" "rivet.permute" 1 Shape View Pure Direct;
        Cast CastOp "cast" "rivet.cast" 1 Elementwise Elementwise Pure Direct;
        Sum SumOp "sum" "rivet.sum" 1 Reduction Reduction Pure Direct;
        Reshape ReshapeOp "reshape" "rivet.reshape" 1 Shape View Pure Direct;
        Broadcast BroadcastOp "broadcast" "rivet.broadcast" 1 Shape View Pure Direct;
    }
    packed {
        Special SpecialOp "rivet.special" 1;
        Index IndexOp "rivet.index" 1;
        IndexedAdd IndexedAddOp "rivet.indexed_add" 2;
        Random RandomOp "rivet.random" 0;
    }
    semantic {
        IndexSelect "index_select" "rivet.index" Indexing Index Pure Direct, N(1), N(1);
        Gather "gather" "rivet.index" Indexing Index Pure Direct, N(1), N(1);
        IndexAdd "index_add" "rivet.indexed_add" Indexing Index Pure Direct, Range(1,2), N(1);
        ScatterAdd "scatter_add" "rivet.indexed_add" Indexing Index Pure Direct, Range(1,2), N(1);
        RandomUniform "random_uniform" "rivet.random" Random Random Random Internal, N(0), N(1);
        RandomNormal "random_normal" "rivet.random" Random Random Random Internal, N(0), N(1);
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
    // Expr helpers without a separate device capability spelling.
    composites {
        WeightedSquaredError "weighted_squared_error" Reduction 3 [Sub,Mul,Sum];
        LtScalar "lt_scalar" Comparison 1 [Scalar,Constant,Less];
        Atan2Scalar "atan2_scalar" Elementwise 1 [Scalar,Atan2];
        HypotScalar "hypot_scalar" Elementwise 1 [Scalar,Hypot];
    }
    special {
        Erf "erf" Direct unit;
        Erfc "erfc" Direct unit;
        Erfinv "erfinv" Direct unit;
        Gamma "gamma" Direct unit;
        Lgamma "lgamma" Direct unit;
        Digamma "digamma" Direct unit;
        LogNdtr "log_ndtr" Direct unit;
        PositiveLgamma "positive_lgamma" Internal unit;
        LogNdtrSlope "log_ndtr_slope" Internal unit;
        LogNdtrRemainder "log_ndtr_remainder" Internal unit;
        Polygamma "polygamma" Direct param;
        Betainc "betainc" Direct param;
        Zeta "zeta" Direct param;
        BesselJn "bessel_jn" Direct param;
        BesselYn "bessel_yn" Direct param;
        BetaDensity "beta_density" Internal param;
    }
    }};
}
