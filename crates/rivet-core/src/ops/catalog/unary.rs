macro_rules! unary {
    ($next:ident $($rest:tt)*) => { $next! { $($rest)* {
        plain {
            Floor FloorOp "floor" "rivet.floor" 1 Elementwise Elementwise Pure Direct [];
            Copy CopyOp "copy" "rivet.copy" 1 Transfer DataMovement Pure Direct [];
            Contiguous ContiguousOp "contiguous" "rivet.contiguous" 1 Shape DataMovement Pure Direct [];
            ForceContiguous ForceContiguousOp "force_contiguous" "rivet.force_contiguous" 1 Shape DataMovement Pure Direct [];
            Log1p Log1pOp "log1p" "rivet.log1p" 1 Elementwise Elementwise Pure Direct [];
            Expm1 Expm1Op "expm1" "rivet.expm1" 1 Elementwise Elementwise Pure Direct [];
            Asin AsinOp "asin" "rivet.asin" 1 Elementwise Elementwise Pure Direct [];
            Acos AcosOp "acos" "rivet.acos" 1 Elementwise Elementwise Pure Direct [];
            Atan AtanOp "atan" "rivet.atan" 1 Elementwise Elementwise Pure Direct [];
            Sinh SinhOp "sinh" "rivet.sinh" 1 Elementwise Elementwise Pure Direct [];
            Cosh CoshOp "cosh" "rivet.cosh" 1 Elementwise Elementwise Pure Direct [];
            Asinh AsinhOp "asinh" "rivet.asinh" 1 Elementwise Elementwise Pure Direct [];
            Acosh AcoshOp "acosh" "rivet.acosh" 1 Elementwise Elementwise Pure Direct [];
            Atanh AtanhOp "atanh" "rivet.atanh" 1 Elementwise Elementwise Pure Direct [];
            Deg2Rad Deg2RadOp "deg2rad" "rivet.deg2rad" 1 Elementwise Elementwise Pure Direct [];
            Rad2Deg Rad2DegOp "rad2deg" "rivet.rad2deg" 1 Elementwise Elementwise Pure Direct [];
            Softplus SoftplusOp "softplus" "rivet.softplus" 1 NeuralNetwork NeuralNetwork Pure Direct [];
            Neg NegOp "neg" "rivet.neg" 1 Elementwise Unary Pure Direct [];
            Sin SinOp "sin" "rivet.sin" 1 Elementwise Elementwise Pure Direct [SameOperandsType,SameResultsType,SameOperandsAndResultType];
            Cos CosOp "cos" "rivet.cos" 1 Elementwise Elementwise Pure Direct [SameOperandsType,SameResultsType,SameOperandsAndResultType];
            Exp ExpOp "exp" "rivet.exp" 1 Elementwise Elementwise Pure Direct [];
            Log LogOp "log" "rivet.log" 1 Elementwise Elementwise Pure Direct [];
            Tanh TanhOp "tanh" "rivet.tanh" 1 Elementwise Elementwise Pure Direct [];
            Sqrt SqrtOp "sqrt" "rivet.sqrt" 1 Elementwise Elementwise Pure Direct [];
            Sigmoid SigmoidOp "sigmoid" "rivet.sigmoid" 1 Elementwise Elementwise Pure Direct [];
            #[doc = "Nonzero numeric predicates select the second operand, zero the third."]
            WhereCond WhereCondOp "where_cond" "rivet.where_cond" 3 Elementwise Elementwise Pure Direct [];
        }
    } } };
}
