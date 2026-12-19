//! Flatten only tensor leaves. Keep index positions and absent optional slots
//! in the instruction so replay never has to guess from operand counts.

use crate::ir::rules::*;

pub(crate) trait Operands {
    fn with_args<R>(self, params: OpParams, f: impl FnOnce(&[&Tensor], OpParams) -> R) -> R;
}

impl<const N: usize> Operands for [&Tensor; N] {
    fn with_args<R>(self, p: OpParams, f: impl FnOnce(&[&Tensor], OpParams) -> R) -> R {
        f(&self, p)
    }
}

impl<T: std::borrow::Borrow<Tensor>> Operands for &[T] {
    fn with_args<R>(self, p: OpParams, f: impl FnOnce(&[&Tensor], OpParams) -> R) -> R {
        f(&self.iter().map(|x| x.borrow()).collect::<Vec<_>>(), p)
    }
}

impl Operands for (&Tensor, Option<&Tensor>) {
    fn with_args<R>(self, p: OpParams, f: impl FnOnce(&[&Tensor], OpParams) -> R) -> R {
        match self.1 {
            Some(y) => f(&[self.0, y], p),
            None => f(&[self.0], p),
        }
    }
}

impl Operands for (&Tensor, &Tensor, Option<&Tensor>) {
    fn with_args<R>(self, p: OpParams, f: impl FnOnce(&[&Tensor], OpParams) -> R) -> R {
        match self.2 {
            Some(b) => f(&[self.0, self.1, b], p),
            None => f(&[self.0, self.1], p),
        }
    }
}

impl Operands for (&Tensor, Option<&Tensor>, Option<&Tensor>) {
    fn with_args<R>(self, mut p: OpParams, f: impl FnOnce(&[&Tensor], OpParams) -> R) -> R {
        match self {
            (x, Some(w), Some(b)) => f(&[x, w, b], p),
            (x, Some(w), None) => f(&[x, w], p),
            (x, None, Some(b)) => {
                if let OpParams::FeatureNorm { bias_only, .. } = &mut p {
                    *bias_only = true;
                }
                f(&[x, b], p)
            }
            (x, None, None) => f(&[x], p),
        }
    }
}

impl Operands for (&Tensor, &[crate::AdvancedIndex<'_>]) {
    fn with_args<R>(self, _: OpParams, f: impl FnOnce(&[&Tensor], OpParams) -> R) -> R {
        let mut args = vec![self.0];
        let mut indices = vec![];
        let mut array_positions = vec![];
        for (pos, index) in self.1.iter().enumerate() {
            match index {
                crate::AdvancedIndex::Basic(i) => indices.push(*i),
                crate::AdvancedIndex::Tensor(t) => {
                    args.push(*t);
                    array_positions.push(pos);
                }
            }
        }
        f(
            &args,
            OpParams::Advanced {
                indices,
                array_positions,
            },
        )
    }
}

pub(crate) fn advanced<'a>(
    args: &[&'a Tensor],
    p: &OpParams,
) -> Result<Vec<crate::AdvancedIndex<'a>>> {
    let OpParams::Advanced {
        indices,
        array_positions,
    } = p
    else {
        return Err(invalid("expected advanced indices"));
    };
    let mut out: Vec<_> = indices
        .iter()
        .copied()
        .map(crate::AdvancedIndex::Basic)
        .collect();
    if array_positions.len() != args.len() {
        return Err(invalid("wrong number of index operands"));
    }
    for (&pos, &t) in array_positions.iter().zip(args) {
        if pos > out.len() {
            return Err(invalid("invalid tensor index position"));
        }
        out.insert(pos, crate::AdvancedIndex::Tensor(t));
    }
    Ok(out)
}
