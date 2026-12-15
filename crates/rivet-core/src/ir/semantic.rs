//! Cache identity for portable definitions. These plans (including nested
//! regions) use input and instruction order for references, never reused
//! interpreter slots. Keep diagnostics and allocation decisions on the plan.
use crate::ir::portable::{ExecutionPlan, Op, RegionKind, TensorType};
use std::hash::{Hash, Hasher};

#[derive(Clone, Copy)]
pub(super) struct SemanticKey<'a>(pub &'a ExecutionPlan);

#[derive(PartialEq, Eq, Hash)]
enum Operation<'a> {
    Leaf(&'a Op),
    Region(RegionKind, Vec<SemanticKey<'a>>),
}

impl<'a> SemanticKey<'a> {
    fn signature(
        self,
    ) -> (
        &'a [TensorType],
        &'a [TensorType],
        &'a [usize],
        &'a [crate::ir::portable::ValueInfo],
    ) {
        let p = self.0;
        (&p.inputs, &p.outputs, &p.returns, &p.values)
    }

    fn steps(self) -> impl Iterator<Item = (Operation<'a>, &'a [usize], &'a [usize])> {
        self.0.steps.iter().map(|step| {
            let op = match &step.op {
                Op::Region(kind, bodies) => {
                    Operation::Region(*kind, bodies.iter().map(SemanticKey).collect())
                }
                op => Operation::Leaf(op),
            };
            (op, step.operands.as_slice(), step.results.as_slice())
        })
    }
}

impl PartialEq for SemanticKey<'_> {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
            || (self.signature() == other.signature() && self.steps().eq(other.steps()))
    }
}
impl Eq for SemanticKey<'_> {}

impl Hash for SemanticKey<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.signature().hash(state);
        for step in self.steps() {
            step.hash(state);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::portable::{Builder, Element};
    use std::hash::DefaultHasher;

    #[test]
    fn nested_sources_are_diagnostic_but_operations_are_semantic() {
        let build = |source, op| {
            let t = TensorType {
                dims: vec![],
                element: Element::F64,
            };
            let mut arm = Builder::new(vec![t.clone()], vec![t.clone()]);
            arm.push(source, op, &[0], t.clone()).unwrap();
            let body = arm.finish(&[1]).unwrap().definitions().unwrap();
            let mut outer = Builder::new(vec![t.clone()], vec![t.clone()]);
            outer
                .push(0, Op::Region(RegionKind::Checkpoint, vec![body]), &[0], t)
                .unwrap();
            outer.finish(&[1]).unwrap().definitions().unwrap()
        };
        let a = build(1, Op::Sin);
        let b = build(7, Op::Sin);
        let c = build(7, Op::Cos);
        assert_ne!(a, b);
        assert!(SemanticKey(&a) == SemanticKey(&b));
        assert!(SemanticKey(&a) != SemanticKey(&c));
        let hash = |p| {
            let mut h = DefaultHasher::new();
            SemanticKey(p).hash(&mut h);
            h.finish()
        };
        assert_eq!(hash(&a), hash(&b));
    }
}
