macro_rules! unary {
    ($next:ident $($rest:tt)*) => { $next! { $($rest)* {
        plain {
            Floor FloorOp "floor" "rivet.floor" 1 Elementwise Elementwise Pure Direct [] => 10 "math/floor.rs";
            Copy CopyOp "copy" "rivet.copy" 1 Transfer DataMovement Pure Direct [] => 54 "shape/copy.rs";
            Contiguous ContiguousOp "contiguous" "rivet.contiguous" 1 Shape DataMovement Pure Direct [] => 53 "shape/contiguous.rs";
            ForceContiguous ForceContiguousOp "force_contiguous" "rivet.force_contiguous" 1 Shape DataMovement Pure Direct [] => 52 "shape/force_contiguous.rs";
            Log1p Log1pOp "log1p" "rivet.log1p" 1 Elementwise Elementwise Pure Direct [] => 14 "math/log1p.rs";
            Expm1 Expm1Op "expm1" "rivet.expm1" 1 Elementwise Elementwise Pure Direct [] => 15 "math/expm1.rs";
            Asin AsinOp "asin" "rivet.asin" 1 Elementwise Elementwise Pure Direct [] => 16 "math/asin.rs";
            Acos AcosOp "acos" "rivet.acos" 1 Elementwise Elementwise Pure Direct [] => 17 "math/acos.rs";
            Atan AtanOp "atan" "rivet.atan" 1 Elementwise Elementwise Pure Direct [] => 18 "math/atan.rs";
            Sinh SinhOp "sinh" "rivet.sinh" 1 Elementwise Elementwise Pure Direct [] => 19 "math/sinh.rs";
            Cosh CoshOp "cosh" "rivet.cosh" 1 Elementwise Elementwise Pure Direct [] => 20 "math/cosh.rs";
            Asinh AsinhOp "asinh" "rivet.asinh" 1 Elementwise Elementwise Pure Direct [] => 21 "math/asinh.rs";
            Acosh AcoshOp "acosh" "rivet.acosh" 1 Elementwise Elementwise Pure Direct [] => 22 "math/acosh.rs";
            Atanh AtanhOp "atanh" "rivet.atanh" 1 Elementwise Elementwise Pure Direct [] => 23 "math/atanh.rs";
            Deg2Rad Deg2RadOp "deg2rad" "rivet.deg2rad" 1 Elementwise Elementwise Pure Direct [] => 24 "math/deg2rad.rs";
            Rad2Deg Rad2DegOp "rad2deg" "rivet.rad2deg" 1 Elementwise Elementwise Pure Direct [] => 25 "math/rad2deg.rs";
            Softplus SoftplusOp "softplus" "rivet.softplus" 1 NeuralNetwork NeuralNetwork Pure Direct [] => 26 "math/softplus.rs";
            Neg NegOp "neg" "rivet.neg" 1 Elementwise Unary Pure Direct [] => 9 "arithmetic/neg.rs";
            Sin SinOp "sin" "rivet.sin" 1 Elementwise Elementwise Pure Direct [SameOperandsType,SameResultsType,SameOperandsAndResultType] => 13 "math/sin.rs";
            Cos CosOp "cos" "rivet.cos" 1 Elementwise Elementwise Pure Direct [SameOperandsType,SameResultsType,SameOperandsAndResultType] => 27 "math/cos.rs";
            Exp ExpOp "exp" "rivet.exp" 1 Elementwise Elementwise Pure Direct [] => 28 "math/exp.rs";
            Log LogOp "log" "rivet.log" 1 Elementwise Elementwise Pure Direct [] => 29 "math/log.rs";
            Tanh TanhOp "tanh" "rivet.tanh" 1 Elementwise Elementwise Pure Direct [] => 30 "math/tanh.rs";
            Sqrt SqrtOp "sqrt" "rivet.sqrt" 1 Elementwise Elementwise Pure Direct [] => 31 "math/sqrt.rs";
            Sigmoid SigmoidOp "sigmoid" "rivet.sigmoid" 1 Elementwise Elementwise Pure Direct [] => 32 "math/sigmoid.rs";
            #[doc = "Nonzero numeric predicates select the second operand, zero the third."]
            WhereCond WhereCondOp "where_cond" "rivet.where_cond" 3 Elementwise Elementwise Pure Direct [] => 38 "comparison/where_cond.rs";
        }
    } } };
}
