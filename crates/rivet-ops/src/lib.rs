//! Static operation metadata shared by the device API and tensor dialect.
//! No Tensor, device, AD or Pliron dependency. Numeric discriminants are
//! private implementation details. Use canonical names for persistence.
mod catalog;
mod device;
mod schema;
mod semantics;
pub use schema::*;
pub use semantics::*;

use Arity::{Fixed as N, Range, Variadic as V};

// The device list supplies additional runtime and composite kinds, without
// creating a second semantic identity for each alias.
macro_rules! collect_device {
    ($($rows:tt)*) => { staged_operations!(define, {$($rows)*}); };
}
macro_rules! implementation {
    (Direct,$k:ident)=>{Implementation::Primitive(OpKind::$k)};
    (Internal,$k:ident)=>{Implementation::IrOnly};
    (Runtime,$k:ident)=>{Implementation::RuntimeOnly};
    ([$($part:ident),+],$k:ident)=>{Implementation::Composite(&[$(OpKind::$part),+])};
}
macro_rules! define {
    ({
        $($( [$d:ident,$dn:literal,$dc:ident,$dk:ident,$da:expr,$dr:expr,$de:ident,$di:tt] )?
          $($api:ident => $canonical:ident $(as $alias:literal)?)? ;)*
    }
    plain { $( $u:ident $pl:ident $un:literal $uw:literal $ua:literal $uc:ident $uk:ident $ue:ident $ui:ident $interfaces:tt;)* }
    typed { $( $t:ident $tpl:ident $tn:literal $tw:literal $ta:literal $tc:ident $tk:ident $te:ident $ti:ident;)* }
    packed { $( $f:ident $fpl:ident $fw:literal $fa:literal;)* }
    semantic { $( $m:ident $mn:literal $mw:literal $mc:ident $mk:ident $me:ident $mi:ident, $ma:expr,$mr:expr;)* }
    composites { $( $x:ident $xn:literal $xc:ident $xa:literal $deps:tt;)* }
    special { $( $s:ident $sn:literal $si:ident $form:ident;)* }
    )=>{
        #[derive(Clone,Copy,Debug,Eq,PartialEq,Hash,Ord,PartialOrd)]
        pub enum OpKind { $($u,)* $($t,)* $($m,)* $($s,)* $($x,)* $($($d,)?) * }
        impl OpKind{
            pub const ALL:&'static [Self]=&[$(Self::$u,)* $(Self::$t,)* $(Self::$m,)* $(Self::$s,)* $(Self::$x,)* $($(Self::$d,)?) *];
            pub const ALIASES:&'static [(&'static str,Self)] = &[$($($(($alias,Self::$canonical),)?)?)*];
            pub const fn has_device_api(self)->bool {
                const DEVICE: [bool; OpKind::ALL.len()] = {
                    let mut api = [false; OpKind::ALL.len()];
                    $($(api[OpKind::$d as usize] = true;)? $(api[OpKind::$canonical as usize] = true;)?)*
                    api
                };
                DEVICE[self as usize]
            }
            pub const fn dialect_forms(self)->&'static [DialectForm] {
                match self {
                    $(Self::$u=>forms!($u,$uw,N($ua)),)*
                    $(Self::$t=>forms!($t,$tw,N($ta)),)*
                    $(Self::$m=>forms!($m,$mw,$ma),)*
                    $(Self::$s=>forms!($s,"rivet.special",N(1)),)*
                    _=>&[],
                }
            }
            pub const fn schema(self)->OpSchema { *self.schema_ref() }
            pub const fn schema_ref(self)->&'static OpSchema {
                static SCHEMAS: [OpSchema; OpKind::ALL.len()] = [
                    $(schema!($u,$un,Some($uw),$uc,$uk,N($ua),N(1),$ue,$ui),)*
                    $(schema!($t,$tn,Some($tw),$tc,$tk,N($ta),N(1),$te,$ti),)*
                    $(schema!($m,$mn,Some($mw),$mc,$mk,$ma,$mr,$me,$mi),)*
                    $(schema!($s,$sn,Some("rivet.special"),Special,Elementwise,N(1),N(1),Pure,$si),)*
                    $(schema!($x,$xn,None,$xc,Composite,N($xa),N(1),Pure,$deps),)*
                    $($(schema!($d,$dn,None,$dc,$dk,$da,$dr,$de,$di),)?)*
                ];
                &SCHEMAS[self as usize]
            }
            pub const fn name(self)->&'static str{match self{
                    $(Self::$u=>$un,)* $(Self::$t=>$tn,)* $(Self::$m=>$mn,)* $(Self::$s=>$sn,)* $(Self::$x=>$xn,)* $($(Self::$d=>$dn,)?)*
                }}
            #[deny(unreachable_patterns)]
            pub fn from_name(name:&str)->Option<Self>{
                match name{
                    $($un=>Some(Self::$u),)* $($tn=>Some(Self::$t),)* $($mn=>Some(Self::$m),)* $($sn=>Some(Self::$s),)* $($xn=>Some(Self::$x),)*
                    $($($dn=>Some(Self::$d),)? $($($alias=>Some(Self::$canonical),)?)? )*
                    _=>None,
                }
            }
        }
        pub const SPECIAL_KINDS:&[OpKind]=&[$(OpKind::$s),*];
        pub const SPECIAL_NAMES:&[&str]=&[$($sn),*];
    }
}
macro_rules! forms {
    (IndexAdd,$name:literal,$arity:expr) => {
        forms!(ScatterAdd, $name, $arity)
    };
    (ScatterAdd,$name:literal,$arity:expr) => {
        &[
            DialectForm {
                name: "rivet.index",
                operands: N(1),
            },
            DialectForm {
                name: $name,
                operands: N(2),
            },
        ]
    };
    ($kind:ident,$name:literal,$arity:expr) => {
        &[DialectForm {
            name: $name,
            operands: $arity,
        }]
    };
}
macro_rules! schema {
    ($k:ident,$name:literal,$wire:expr,$cat:ident,$kernel:ident,$arity:expr,$results:expr,$effects:ident,$route:tt) => {
        OpSchema {
            kind: OpKind::$k,
            name: $name,
            dialect: $wire,
            category: Category::$cat,
            kernel: KernelFamily::$kernel,
            operands: $arity,
            results: $results,
            effects: Effects::$effects,
            implementation: implementation!($route, $k),
        }
    };
}
device_operations!(collect_device);

impl std::str::FromStr for OpKind {
    type Err = UnknownOperation;
    fn from_str(name: &str) -> Result<Self, Self::Err> {
        Self::from_name(name).ok_or_else(|| UnknownOperation(name.to_owned()))
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownOperation(pub String);
impl std::fmt::Display for UnknownOperation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "unknown operation {:?}", self.0)
    }
}
impl std::error::Error for UnknownOperation {}

impl OpKind {
    pub const fn index(select: bool, transpose: bool) -> Self {
        match (select, transpose) {
            (true, false) => Self::IndexSelect,
            (false, false) => Self::Gather,
            (true, true) => Self::IndexAdd,
            (false, true) => Self::ScatterAdd,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn canonical_names_roundtrip_and_dependencies_are_staged() {
        let mut names = HashSet::new();
        for &kind in OpKind::ALL {
            let s = kind.schema();
            assert_eq!(kind, s.kind);
            assert_eq!(kind.name(), s.name);
            assert!(names.insert(s.name));
            assert_eq!(s.name.parse::<OpKind>(), Ok(kind));
            match s.implementation {
                Implementation::Primitive(k) => {
                    assert_eq!(k, kind);
                    assert!(s.dialect.is_some());
                }
                Implementation::IrOnly => assert!(s.dialect.is_some()),
                Implementation::RuntimeOnly => assert!(kind.leaves().is_empty()),
                Implementation::Composite(_) => {
                    let leaves = kind.leaves();
                    assert!(!leaves.is_empty());
                    assert!(leaves.iter().all(|k| k.schema().dialect.is_some()));
                    assert_eq!(leaves.iter().collect::<HashSet<_>>().len(), leaves.len());
                }
            }
        }
        assert!("no_such_operation".parse::<OpKind>().is_err());
    }

    #[test]
    fn signatures_distinguish_arity_and_representation() {
        assert_eq!(OpKind::from_name("broadcast_add"), Some(OpKind::Add));
        assert_eq!(OpKind::AddScalar.kernel_kind(), Some(OpKind::Add));
        assert_eq!(OpKind::IndexAdd.dialect_for(1), Some("rivet.index"));
        assert_eq!(OpKind::IndexAdd.dialect_for(2), Some("rivet.indexed_add"));
        assert_eq!(OpKind::IndexAdd.dialect_for(3), None);
        assert!(OpKind::Call.schema().accepts(0, 0));
        assert!(OpKind::Scan.schema().accepts(3, 2));
        assert!(!OpKind::Scan.schema().accepts(3, 3));
        assert!(OpKind::Conv2d.schema().accepts(3, 1));
        assert!(OpKind::Svd.schema().accepts(1, 3));
        assert!(OpKind::CartesianGrid.leaves().contains(&OpKind::Broadcast));
    }
}
