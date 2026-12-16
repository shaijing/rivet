macro_rules! arithmetic {
    ($next:ident $($rest:tt)*) => { $next! { $($rest)* {
        plain {
            Add AddOp "add" "rivet.add" 2 Elementwise Binary Pure Direct [] => 0 "arithmetic/add.rs";
            Sub SubOp "sub" "rivet.sub" 2 Elementwise Binary Pure Direct [] => 1 "arithmetic/sub.rs";
            Mul MulOp "mul" "rivet.mul" 2 Elementwise Binary Pure Direct [] => 2 "arithmetic/mul.rs";
            Div DivOp "div" "rivet.div" 2 Elementwise Binary Pure Direct [] => 3 "arithmetic/div.rs";
            Pow PowOp "pow" "rivet.pow" 2 Elementwise Elementwise Pure Direct [] => 4 "arithmetic/pow.rs";
            #[doc = "Quadrant-aware atan2(y, x). Both partials are NaN at the origin."]
            Atan2 Atan2Op "atan2" "rivet.atan2" 2 Elementwise Elementwise Pure Direct [] => 11 "math/atan2.rs";
            #[doc = "Euclidean radius. Both partials are NaN at the origin."]
            Hypot HypotOp "hypot" "rivet.hypot" 2 Elementwise Elementwise Pure Direct [] => 12 "math/hypot.rs";
            Matmul MatmulOp "matmul" "rivet.matmul" 2 Contraction Gemm Pure Direct [] => 37 "linalg/matmul.rs";
            Minimum MinimumOp "minimum" "rivet.minimum" 2 Elementwise Binary Pure Direct [] => 6 "arithmetic/minimum.rs";
            Maximum MaximumOp "maximum" "rivet.maximum" 2 Elementwise Binary Pure Direct [] => 7 "arithmetic/maximum.rs";
            Abs AbsOp "abs" "rivet.abs" 1 Elementwise Unary Pure Direct [] => 8 "arithmetic/abs.rs";
        }
    } } };
}
