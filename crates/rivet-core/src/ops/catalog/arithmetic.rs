macro_rules! arithmetic {
    ($next:ident $($rest:tt)*) => { $next! { $($rest)* {
        plain {
            Add AddOp "add" "rivet.add" 2 Elementwise Binary Pure Direct [];
            Sub SubOp "sub" "rivet.sub" 2 Elementwise Binary Pure Direct [];
            Mul MulOp "mul" "rivet.mul" 2 Elementwise Binary Pure Direct [];
            Div DivOp "div" "rivet.div" 2 Elementwise Binary Pure Direct [];
            Pow PowOp "pow" "rivet.pow" 2 Elementwise Elementwise Pure Direct [];
            #[doc = "Quadrant-aware atan2(y, x). Both partials are NaN at the origin."]
            Atan2 Atan2Op "atan2" "rivet.atan2" 2 Elementwise Elementwise Pure Direct [];
            #[doc = "Euclidean radius. Both partials are NaN at the origin."]
            Hypot HypotOp "hypot" "rivet.hypot" 2 Elementwise Elementwise Pure Direct [];
            Matmul MatmulOp "matmul" "rivet.matmul" 2 Contraction Gemm Pure Direct [];
            Minimum MinimumOp "minimum" "rivet.minimum" 2 Elementwise Binary Pure Direct [];
            Maximum MaximumOp "maximum" "rivet.maximum" 2 Elementwise Binary Pure Direct [];
            Abs AbsOp "abs" "rivet.abs" 1 Elementwise Unary Pure Direct [];
        }
    } } };
}
