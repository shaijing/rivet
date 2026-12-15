macro_rules! packed {
    ($next:ident $($rest:tt)*) => { $next! { $($rest)* {
        packed {
            Special SpecialOp "rivet.special" 1 (crate::Special) kinds special;
            #[doc = "Fixed gather/index_select or its zero-base additive transpose."]
            Index IndexOp "rivet.index" 1 (IndexAction) kinds [IndexSelect, Gather, IndexAdd, ScatterAdd];
            #[doc = "Add a transposed index map into an explicit base."]
            IndexedAdd IndexedAddOp "rivet.indexed_add" 2 (IndexAction) kinds [IndexAdd, ScatterAdd];
            #[doc = "An explicit key and shape. No draw occurs during tracing."]
            Random RandomOp "rivet.random" 0 (RandomDraw) kinds [RandomUniform, RandomNormal];
        }
        semantic {
            IndexSelect "index_select" "rivet.index" Indexing Index Pure Direct, N(1), N(1);
            Gather "gather" "rivet.index" Indexing Index Pure Direct, N(1), N(1);
            IndexAdd "index_add" "rivet.indexed_add" Indexing Index Pure Direct, Range(1,2), N(1);
            ScatterAdd "scatter_add" "rivet.indexed_add" Indexing Index Pure Direct, Range(1,2), N(1);
            RandomUniform "random_uniform" "rivet.random" Random Random Random Internal, N(0), N(1);
            RandomNormal "random_normal" "rivet.random" Random Random Random Internal, N(0), N(1);
        }
    } } };
}
