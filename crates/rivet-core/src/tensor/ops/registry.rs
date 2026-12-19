use crate::tensor::ops::*;
use crate::{Error, Result};

// Each family contributes its own stable numeric IDs. Duplicate slots are
// rejected by the enum and gaps cause a const array bounds error.
macro_rules! register_ops {
    ([$family:ident $(, $rest:ident)*] $rows:tt) => {
        $family::defs::collect!(register_ops, ($family [$($rest),*] $rows));
    };
    (($family:ident $rest:tt [$($rows:tt)*]) $($slot:literal: $id:ident [$($alias:literal),*],)+) => {
        register_ops! { $rest [$($rows)* $($slot: $id => $family [$($alias),*],)+] }
    };
    ([] [$($slot:literal: $id:ident => $family:ident [$($alias:literal),*],)+]) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[non_exhaustive]
        #[repr(u16)]
        pub enum OpId { $($id = $slot),+ }

        /// Zero-sized typed operations for [`crate::bind`].
        pub mod primitives {
            $(
                #[derive(Clone, Copy, Debug)]
                pub struct $id;
                impl crate::PrimitiveId for $id {
                    fn id(&self) -> crate::OpId { crate::OpId::$id }
                }
                impl<I, P> crate::PrimitiveOp<I, P> for $id
                where
                    I: super::PrimitiveInputs,
                    Self: crate::tensor::transform::Stage<I, P> + crate::tensor::batch::BatchRule<I, P>,
                    Self: crate::backend::dispatch::Execute<I, P>,
                    <Self as crate::tensor::ad::JetRegistration>::Jet: crate::tensor::ad::JetRule<Self, I, P>,
                    <Self as crate::tensor::ad::JvpRegistration>::Rule: crate::tensor::ad::JvpRule<Self, I, P>,
                {
                    type Output = <Self as super::Eager<I, P>>::Output;

                    #[inline]
                    fn eager(self, inputs: I, params: P) -> crate::Result<Self::Output> {
                        inputs.check(None)?;
                        crate::backend::dispatch::Execute::execute(self, inputs, params)
                    }

                    #[inline]
                    fn dispatch(self, inputs: I, params: P) -> crate::Result<Self::Output> {
                        // Stateful calls may have no traced operand (notably RNG factories).
                        if crate::OpId::$id.primitive().ir_kind == crate::IrKind::Effectful
                            && crate::TransformContext::forbids_effects()
                        {
                            return Err(crate::Error::Ir(format!("{} has side effects", crate::OpId::$id.name())));
                        }
                        // A closed branch may use only lexical captures. Stage
                        // it even when all those tensors are already concrete.
                        if crate::OpId::$id.primitive().ir_kind == crate::IrKind::Direct
                            && crate::TransformContext::is_region()
                        {
                            return crate::tensor::transform::dispatch(self, inputs, params);
                        }
                        match inputs.check(None) {
                            Ok(_) => crate::backend::dispatch::Execute::execute(self, inputs, params),
                            Err(crate::Error::UnresolvedTracer(_)) => {
                                crate::tensor::transform::dispatch(self, inputs, params)
                            }
                            Err(error) => Err(error),
                        }
                    }
                }
            )+
        }

        const COUNT: usize = [$(stringify!($id)),+].len();
        pub static PRIMITIVES: [Primitive; COUNT] = {
            let declarations = [$($family::defs::$id),+];
            let mut ordered = declarations;
            let mut i = 0;
            while i < COUNT {
                let def = declarations[i];
                ordered[def.id as usize] = def;
                i += 1;
            }
            ordered
        };

        impl OpId {
            pub const ALL: &'static [Self] = &{
                let mut ids = [$(Self::$id),+];
                let mut i = 0;
                while i < COUNT {
                    ids[i] = PRIMITIVES[i].id;
                    i += 1;
                }
                ids
            };

            pub const fn all() -> &'static [Self] {
                Self::ALL
            }

            pub const fn primitive(self) -> &'static Primitive {
                &PRIMITIVES[self as usize]
            }

            pub const fn name(self) -> &'static str {
                self.primitive().name
            }
        }

        impl std::str::FromStr for OpId {
            type Err = Error;

            #[deny(unreachable_patterns)]
            fn from_str(name: &str) -> Result<Self> {
                // Constant patterns also reject duplicate public keys at compile time.
                #[allow(non_upper_case_globals)]
                mod keys {
                    use $crate::tensor::ops::*;
                    $(pub(super) const $id: &str = $family::defs::$id.name;)+
                }
                match name {
                    $(keys::$id $(| $alias)* => Ok(Self::$id),)+
                    _ => Err(Error::UnknownOpId(name.to_owned())),
                }
            }
        }
    };
}

impl std::fmt::Display for OpId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

register_ops! {
    [
        access, advanced, basic, construction, contractions,
        convert, counts, elementwise, factories, index,
        join, linalg, linear, masks, matmul,
        numerics, ordering, padding, quantization, reductions,
        sampling, sequence, slice, spatial, spectral,
        view
    ] []
}
