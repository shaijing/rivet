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
        let mut out = vec![];
        self.walk(&mut vec![], &mut out);
        out
    }
    fn walk(&self, path: &mut Vec<usize>, out: &mut Vec<ProgramEffect>) {
        for (i, step) in self.body.steps.iter().enumerate() {
            path.push(i);
            step.op.collect_effects(path, out);
            path.pop();
        }
    }
}
impl Primitive {
    pub(super) fn collect_effects(&self, path: &mut Vec<usize>, out: &mut Vec<ProgramEffect>) {
        match self {
            Primitive::Remat(body) => {
                out.push(ProgramEffect {
                    path: path.clone(),
                    op: "checkpoint",
                    key: None,
                    batch_rank: 0,
                });
                path.push(0);
                body.walk(path, out);
                path.pop();
            }
            Primitive::Branch(branch) => {
                for (index, arm) in branch.branches().iter().enumerate() {
                    path.push(index);
                    arm.walk(path, out);
                    path.pop();
                }
            }
            op => {
                if let Some(effect) = op.local_effect(path) {
                    out.push(effect);
                }
            }
        }
    }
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

impl Primitive {
    pub(super) fn has_random(&self) -> bool {
        let draws = |p: &Program| p.instructions().iter().any(|s| s.op.has_random());
        match self {
            Self::Random(_) => true,
            Self::Remat(p) => draws(p),
            Self::Branch(b) => b.branches().iter().any(draws),
            _ => false,
        }
    }
    pub(super) fn observable(&self) -> bool {
        match self {
            Self::LoopIndex | Self::LoopGuard | Self::Random(_) | Self::Remat(_) => true,
            Self::Branch(b) => {
                !b.conditional
                    || b.branches()
                        .iter()
                        .any(|p| p.instructions().iter().any(|s| s.op.observable()))
            }
            _ => false,
        }
    }
}
