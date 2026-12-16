//! Primitive rules describe operations on primal values. The enclosing
//! transform supplies the interpreter, including access to the existing
//! result. Reads are lazy so an inactive input requires no saved tensor.
use crate::{
    Result,
    ir::{Primitive, TensorSpec},
};

#[derive(Clone, Copy, Debug)]
pub(crate) enum Source {
    Input(usize),
    Output,
}

pub(crate) trait Trace {
    type Value;

    fn read(&self, source: Source) -> Result<Self::Value>;
    fn bind(&mut self, op: Primitive, args: &[&Self::Value]) -> Result<Self::Value>;
}

/// Metadata for one active operand. Coefficient rules have no access to tangents.
#[derive(Clone, Copy)]
pub(crate) struct Operand<'a> {
    pub op: &'a Primitive,
    pub position: usize,
    pub input: &'a TensorSpec,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Partial<'a> {
    Zero,
    Identity,
    Scale,
    Mask,
    SumThenScale(&'a [usize], bool),
    ScaleThenSum(&'a [usize], bool),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DType, Device, ir::linear::nonlinear};

    // A third value type exercises the same rule without SSA IDs or tensors.
    struct Expressions;

    impl Trace for Expressions {
        type Value = String;

        fn read(&self, source: Source) -> Result<String> {
            Ok(match source {
                Source::Input(i) => format!("x{i}"),
                Source::Output => "y".into(),
            })
        }

        fn bind(&mut self, op: Primitive, args: &[&String]) -> Result<String> {
            let args = args.iter().map(|s| s.as_str()).collect::<Vec<_>>();
            Ok(format!("{}({})", op.name(), args.join(", ")))
        }
    }

    #[test]
    fn generic_rules_read_inputs_or_reuse_the_primal_result() -> Result<()> {
        let spec = TensorSpec::new((), DType::F64, Device::Cpu)?;
        let slope = |op, pos| nonlinear::coefficient(&mut Expressions, &op, pos, &spec);
        assert_eq!(slope(Primitive::Sin, 0)?, "cos(x0)");
        assert_eq!(slope(Primitive::Cos, 0)?, "neg(sin(x0))");
        assert_eq!(slope(Primitive::Exp, 0)?, "y");
        assert_eq!(slope(Primitive::Div, 1)?, "div(neg(y), x1)");
        assert!(slope(Primitive::Sin, 1).is_err());
        Ok(())
    }
}
