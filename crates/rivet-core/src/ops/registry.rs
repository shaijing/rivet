//! Preserve the device API spellings and stable iteration order while
//! sharing semantic identities and schemas with the tensor dialect.
use crate::{Error, Result};
use rivet_ops::{Arity, OpKind, OpSchema};

macro_rules! backend_ops {
    ($($( [$extra:ident,$($metadata:tt)*] )?
       $($api:ident => $target:ident $(as $alias:literal)?)? ;)+) => {
        #[derive(Debug,Clone,Copy,PartialEq,Eq,Hash)]
        #[non_exhaustive]
        pub enum BackendOp{$($($extra,)? $($api,)?) +}

        impl BackendOp{
            pub const ALL:&'static [Self]=&[$($(Self::$extra,)? $(Self::$api,)?) +];
            pub const fn kind(self)->OpKind{
                match self{$($(Self::$extra=>OpKind::$extra,)? $(Self::$api=>OpKind::$target,)?) +}
            }
            pub const fn schema(self)->OpSchema{self.kind().schema()}
            pub const fn name(self)->&'static str{
                match self{$($($(Self::$api=>$alias,)?)?)+ _=>self.kind().name()}
            }
        }
        // Constants in patterns retain static string dispatch without
        // duplicating any of the spellings in the catalogue.
        #[allow(non_upper_case_globals)]
        mod names{
            $($(pub(super) const $extra:&str=super::BackendOp::$extra.name();)?
              $(pub(super) const $api:&str=super::BackendOp::$api.name();)?) +
        }
        impl std::str::FromStr for BackendOp{
            type Err=Error;
            fn from_str(name:&str)->Result<Self>{
                match name{
                    $($(names::$extra=>Ok(Self::$extra),)? $(names::$api=>Ok(Self::$api),)?) +
                    _=>Err(Error::UnknownBackendOp(name.to_owned()))
                }
            }
        }
    };
}
rivet_ops::device_operations!(backend_ops);

impl BackendOp {
    /// Device calls supply index arrays as tensors. Staged index maps
    /// capture those arrays as attributes.
    pub const fn tensor_arity(self) -> Arity {
        match self {
            Self::IndexSelect | Self::Gather => Arity::Fixed(2),
            Self::IndexAdd | Self::ScatterAdd => Arity::Fixed(3),
            _ => self.schema().operands,
        }
    }
}
