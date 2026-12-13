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

impl ProgramEffect {
    /// Type of the explicit key or the ordering token carried by the effect.
    pub fn value_type(&self) -> super::ValueType {
        if self.key.is_some() {
            super::ValueType::RandomKey("default".into())
        } else {
            super::ValueType::Token(self.op.into())
        }
    }
}
impl Program {
    pub fn effects(&self) -> Vec<ProgramEffect> {
        let mut out = vec![];
        self.walk(&mut vec![], &mut out);
        out
    }
    fn walk(&self, path: &mut Vec<usize>, out: &mut Vec<ProgramEffect>) {
        for (i, group) in self.groups().enumerate() {
            path.push(i);
            group[0].op.collect_effects(path, out);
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
            Primitive::Loop(l) => {
                if !l.fixed() {
                    out.push(ProgramEffect {
                        path: path.clone(),
                        op: "loop_guard",
                        key: None,
                        batch_rank: l.info.batch_rank,
                    });
                }
                let start = out.len();
                for (i, p) in l.regions.iter().enumerate() {
                    path.push(i);
                    p.walk(path, out);
                    path.pop();
                }
                for e in &mut out[start..] {
                    if e.key.is_some() {
                        e.batch_rank += l.info.streams.count_ones() as usize;
                    }
                }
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
        let draws = |p: &Program| p.body.steps.iter().any(|s| s.op.has_random());
        match self {
            Self::Random(_) => true,
            Self::Remat(p) => draws(p),
            Self::Loop(l) => l.regions.iter().any(draws),
            Self::Branch(b) => b.branches().iter().any(draws),
            _ => false,
        }
    }
    pub(super) fn observable(&self) -> bool {
        match self {
            Self::LoopIndex | Self::LoopGuard | Self::Random(_) | Self::Remat(_) => true,
            Self::Loop(l) => {
                !l.fixed()
                    || l.regions
                        .iter()
                        .any(|p| p.body.steps.iter().any(|s| s.op.observable()))
            }
            Self::Branch(b) => {
                !b.conditional
                    || b.branches()
                        .iter()
                        .any(|p| p.body.steps.iter().any(|s| s.op.observable()))
            }
            _ => false,
        }
    }
}
