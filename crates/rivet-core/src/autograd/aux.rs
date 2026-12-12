//! Auxiliary values are outside the differentiated output. Traverse each
//! container explicitly so a returned diagnostic cannot retain a forward graph.
use crate::Tensor;
use std::collections::BTreeMap;

/// Remove tensor histories from auxiliary results. Implementations for custom
/// records must detach every tensor field, including those in nested values.
pub trait DetachAux {
    #[must_use]
    fn detach_aux(self) -> Self;
}

impl DetachAux for Tensor {
    fn detach_aux(self) -> Self {
        if self.requires_grad() {
            self.detach()
        } else {
            self
        }
    }
}

impl<T: DetachAux> DetachAux for Option<T> {
    fn detach_aux(self) -> Self {
        self.map(DetachAux::detach_aux)
    }
}

impl<T: DetachAux> DetachAux for Vec<T> {
    fn detach_aux(self) -> Self {
        self.into_iter().map(DetachAux::detach_aux).collect()
    }
}

impl<T: DetachAux, const N: usize> DetachAux for [T; N] {
    fn detach_aux(self) -> Self {
        self.map(DetachAux::detach_aux)
    }
}

impl<T: DetachAux> DetachAux for BTreeMap<String, T> {
    fn detach_aux(self) -> Self {
        self.into_iter()
            .map(|(key, v)| (key, v.detach_aux()))
            .collect()
    }
}

macro_rules! scalar_aux {
    ($($ty:ty),*) => {$(
        impl DetachAux for $ty {
            fn detach_aux(self) -> Self { self }
        }
    )*};
}
scalar_aux!(
    (),
    bool,
    String,
    f32,
    f64,
    i8,
    i16,
    i32,
    i64,
    i128,
    isize,
    u8,
    u16,
    u32,
    u64,
    u128,
    usize
);
impl DetachAux for &str {
    fn detach_aux(self) -> Self {
        self
    }
}

macro_rules! tuple_aux {
    ($($ty:ident $index:tt),+) => {
        impl<$($ty: DetachAux),+> DetachAux for ($($ty,)+) {
            fn detach_aux(self) -> Self { ($(self.$index.detach_aux(),)+) }
        }
    };
}
tuple_aux!(A 0);
tuple_aux!(A 0, B 1);
tuple_aux!(A 0, B 1, C 2);
tuple_aux!(A 0, B 1, C 2, D 3);
