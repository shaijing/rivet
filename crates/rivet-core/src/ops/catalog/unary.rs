macro_rules! unary {
    ($next:ident $($rest:tt)*) => { $next! { $($rest)* {
        plain {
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
