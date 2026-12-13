//! Observable interpreter operations. Paths alternate instruction position
//! and region number, ending with an instruction in the innermost program.
use super::{Primitive, Program};
use crate::RandomKey;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramEffect {
    pub path: Vec<usize>,
    pub op: &'static str,
    pub key: Option<RandomKey>,
    pub batch_rank: usize,
}

impl Program {
    pub fn effects(&self) -> Vec<ProgramEffect> {
        fn walk(p: &Program, path: &mut Vec<usize>, out: &mut Vec<ProgramEffect>) {
            for (i, step) in p.body.steps.iter().enumerate() {
                path.push(i);
                match &step.op {
                    Primitive::Remat(body) => {
                        out.push(ProgramEffect {
                            path: path.clone(),
                            op: "checkpoint",
                            key: None,
                            batch_rank: 0,
                        });
                        path.push(0);
                        walk(body, path, out);
                        path.pop();
                    }
                    Primitive::Branch(branch) => {
                        for (index, arm) in branch.branches().iter().enumerate() {
                            path.push(index);
                            walk(arm, path, out);
                            path.pop();
                        }
                    }
                    op => {
                        if let Some(effect) = op.local_effect(path) {
                            out.push(effect);
                        }
                    }
                }
                path.pop();
            }
        }
        let mut out = vec![];
        walk(self, &mut vec![], &mut out);
        out
    }
}

impl Primitive {
    pub(super) fn local_effect(&self, path: &[usize]) -> Option<ProgramEffect> {
        let (key, batch_rank) = match self {
            Self::Random(draw) => (Some(draw.key()), draw.batch_rank()),
            Self::LoopIndex | Self::LoopGuard => (None, 0),
            _ => return None,
        };
        Some(ProgramEffect {
            path: path.to_vec(),
            op: self.name(),
            key,
            batch_rank,
        })
    }
}
