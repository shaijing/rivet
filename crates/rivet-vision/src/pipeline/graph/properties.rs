use std::collections::HashMap;

use crate::pipeline::graph::*;

/// Domain supplied property inference hook. `inputs` follow the node's ordered
/// input edges; source nodes receive an empty slice.
pub trait PropertyInference: Send + Sync {
    fn infer_node(
        &self,
        node: &ImageNode,
        inputs: &[ValueProperties],
    ) -> Result<ValueProperties, String>;
}

/// Results of a logical plan property inference pass.
#[derive(Clone, Debug, Default)]
pub struct PropertyAnnotations {
    pub(crate) values: HashMap<NodeId, ValueProperties>,
    pub(crate) revision: Option<super::PlanRevision>,
    pub(crate) node_id_revision: Option<super::PlanRevision>,
}

impl PropertyAnnotations {
    pub fn revision(&self) -> Option<super::PlanRevision> {
        self.revision
    }

    pub fn is_valid_for(&self, plan: &super::ImageGraph) -> bool {
        self.revision == Some(plan.revision())
    }

    /// Explicit proof obligation for a pass that updated all affected facts.
    /// Returns false and clears facts after compaction or for incomplete results.
    /// Compaction requires full inference; do not certify old NodeId mappings.
    pub fn certify_preserved(&mut self, plan: &super::ImageGraph) -> bool {
        if self
            .node_id_revision
            .is_some_and(|revision| revision != plan.node_id_revision)
            || plan.topological_order().map_or(true, |order| {
                order.iter().any(|id| !self.values.contains_key(id))
            })
        {
            *self = Self::default();
            return false;
        }
        self.node_id_revision = Some(plan.node_id_revision);
        self.revision = Some(plan.revision());
        true
    }

    pub fn get(&self, id: NodeId) -> Option<&ValueProperties> {
        self.values.get(&id)
    }

    pub fn iter(&self) -> impl Iterator<Item = (NodeId, &ValueProperties)> {
        self.values.iter().map(|(id, properties)| (*id, properties))
    }

    pub fn insert(&mut self, id: NodeId, properties: ValueProperties) -> Option<ValueProperties> {
        self.revision = None;
        self.values.insert(id, properties)
    }

    pub fn remove(&mut self, id: NodeId) -> Option<ValueProperties> {
        self.revision = None;
        self.values.remove(&id)
    }
}

#[derive(Debug, Error)]
pub enum InferenceError {
    #[error("invalid logical plan: {0}")]
    InvalidPlan(#[from] PlanError),
    #[error("property inference failed at node %{}: {message}", .node.index())]
    Node { node: NodeId, message: String },
    #[error("property inference found a cycle at node %{}", .0.index())]
    Cycle(NodeId),
}

#[cfg(test)]
mod tests {
    use crate::pipeline::graph::properties::*;

    struct PassThrough;

    impl PropertyInference for PassThrough {
        fn infer_node(
            &self,
            _node: &ImageNode,
            inputs: &[ValueProperties],
        ) -> Result<ValueProperties, String> {
            Ok(inputs.first().cloned().unwrap_or_else(|| ValueProperties {
                representation: Some(Representation::Image),
                granularity: Some(ValueGranularity::Sample),
                ..ValueProperties::unknown()
            }))
        }
    }

    #[test]
    fn inference_walks_dependencies_before_consumers() {
        let mut plan = ImageGraph::new();
        let source = plan.add_node(ImageNode::new(NodeKind::Source, [], None));
        let op = plan.add_node(ImageNode::new(NodeKind::Op, [source], None));
        let sink = plan.add_node(ImageNode::new(NodeKind::Sink, [op], None));
        plan.set_root(sink).unwrap();

        let properties = plan.infer_properties(&PassThrough).unwrap();
        assert_eq!(
            properties.get(source).unwrap().representation,
            Some(Representation::Image)
        );
        assert_eq!(
            properties.get(sink).unwrap().granularity,
            Some(ValueGranularity::Sample)
        );
        assert_eq!(properties.iter().count(), 3);
    }
}
