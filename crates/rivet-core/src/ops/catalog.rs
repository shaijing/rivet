//! Each domain appends one token group and forwards to the next macro.
//! The dialect receives wire schemas. The primitive enum receives the
//! payload types and semantic names. Transform rules live in operator modules.
// Pass a literal dollar through to the generated callback macros.
macro_rules! project {
    ($d:tt $({
        $(plain { $( $(#[$ud:meta])* $u:ident $pl:ident $un:literal $uw:literal $ua:literal $uc:ident $uk:ident $ue:ident $ui:ident $iface:tt;)* })?
        $(typed { $( $(#[$td:meta])* $t:ident $tpl:ident $tn:literal $tw:literal $ta:literal $tc:ident $tk:ident $te:ident $ti:ident $fields:tt;)* })?
        $(packed { $( $(#[$fd:meta])* $f:ident $fpl:ident $fw:literal $fa:literal $payload:tt kinds $kinds:tt;)* })?
        $(semantic { $($semantic:tt)* })?
        $(region { $( $family:ident $v:ident $arg:tt $(kinds $members:tt)? arity $arity:expr;)* })?
        $(composites $composites:tt)?
        $(special $special:tt)?
    })+) => {
        macro_rules! staged_operations {
            ($d apply:ident $d(,$d context:tt)?) => { $d apply! {
                $d($d context)?
                plain { $($($( $u $pl $un $uw $ua $uc $uk $ue $ui $iface; )*)?)+ }
                typed { $($($( $t $tpl $tn $tw $ta $tc $tk $te $ti; )*)?)+ }
                packed { $($($( $f $fpl $fw $fa; )*)?)+ }
                semantic { $($($($semantic)*)?)+ }
                $($(composites $composites)?)+
                $($(special $special)?)+
            } };
        }
        macro_rules! primitive_declarations {
            ($d apply:ident) => { $d apply! {
                $(
                    $($( $(#[$ud])* $u $u arity Some($ua); )*)?
                    $($( $(#[$td])* $t $t $fields arity Some($ta); )*)?
                    $($( $(#[$fd])* $f $f $payload kinds $kinds arity Some($fa); )*)?
                    $($( $family $v $arg $(kinds $members)? arity $arity; )*)?
                )+
            } };
        }
    };
}

// Explicit manifest. Order within each wire category determines OpKind order.
macro_rules! domains {
    ($first:ident $(, $next:ident)* $(,)?) => {
        #[macro_use]
        mod $first;
        $(
            #[macro_use]
            mod $next;
        )*
        $first! { $($next)* project $ }
    };
}

domains!(
    arithmetic, unary, predicates, attributes, packed, regions, composites, special
);

pub(crate) use {primitive_declarations, staged_operations};
