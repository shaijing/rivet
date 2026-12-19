//! Reuse properties only when certified for the current plan revision.

use std::sync::Arc;

use crate::pipeline::graph::{
    ImageGraph, OptimizerContext, OptimizerPass, PassResult, PropertyInference,
};

pub(crate) struct CachedInferProperties(pub(crate) Arc<dyn PropertyInference>);

impl OptimizerPass for CachedInferProperties {
    fn name(&self) -> &'static str {
        "property-inference-validation"
    }

    fn run(
        &self,
        plan: &mut ImageGraph,
        context: &mut OptimizerContext,
    ) -> Result<PassResult, String> {
        context.synchronize(plan);
        if context.annotations().is_valid_for(plan) {
            return Ok(PassResult::unchanged());
        }
        let properties = plan
            .infer_properties(self.0.as_ref())
            .map_err(|error| error.to_string())?;
        context.set_annotations(properties);
        Ok(PassResult::unchanged())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use rivet_core::{DType, Device, Tensor};

    use crate::cache::DecodedImageMemoryDataset;
    use crate::pipeline::builder::ImagePipeline;
    use crate::pipeline::graph::{AxisOrder, DataType, ImageNode, NodeKind, ValueProperties};
    use crate::pipeline::op::ImageOp;
    use crate::pipeline::planning::cached_inference::*;
    use crate::pipeline::planning::inference::VisionPropertyInference;
    use crate::sample::image::DecodedSample;
    use crate::source::ImageSource;

    struct CountingVisionInference(Arc<AtomicUsize>);

    impl PropertyInference for CountingVisionInference {
        fn infer_node(
            &self,
            node: &ImageNode,
            inputs: &[ValueProperties],
        ) -> Result<ValueProperties, String> {
            self.0.fetch_add(1, Ordering::Relaxed);
            VisionPropertyInference::default().infer_node(node, inputs)
        }
    }

    fn fixture() -> (ImageGraph, CachedInferProperties, Arc<AtomicUsize>) {
        let source = ImageSource::from_decoded(Arc::new(DecodedImageMemoryDataset::new(vec![
            DecodedSample {
                image: Tensor::from_vec(vec![1u8, 2, 3], [1, 1, 3], &Device::Cpu).unwrap(),
                label: 7,
            },
        ])));
        let plan = ImagePipeline::from_source(source)
            .normalize(vec![0.5; 3], vec![0.5; 3])
            .to_graph();
        let calls = Arc::new(AtomicUsize::new(0));
        let pass = CachedInferProperties(Arc::new(CountingVisionInference(calls.clone())));
        (plan, pass, calls)
    }

    #[test]
    fn unchanged_plan_reuses_properties_and_cached_placement() {
        let (mut plan, pass, calls) = fixture();
        let mut context = OptimizerContext::default();
        pass.run(&mut plan, &mut context).unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), plan.nodes().len());
        context.set_placement(crate::pipeline::graph::PlacementPlan {
            revision: Some(plan.revision()),
            ..Default::default()
        });
        pass.run(&mut plan, &mut context).unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), plan.nodes().len());
        assert!(context.placement().is_some());
        assert_eq!(
            context
                .annotations()
                .get(plan.root().unwrap())
                .unwrap()
                .dtype,
            Some(DataType::F32)
        );
    }

    #[test]
    fn appended_node_forces_inference_without_explicit_invalidation() {
        let (mut plan, pass, calls) = fixture();
        let mut context = OptimizerContext::default();
        pass.run(&mut plan, &mut context).unwrap();
        let previous_calls = calls.load(Ordering::Relaxed);
        let layout = plan.add_node(ImageNode::new(
            NodeKind::Op,
            [plan.root().unwrap()],
            Some(crate::pipeline::graph::ImagePayload::shared(
                ImageOp::hwc_to_chw(),
            )),
        ));
        plan.set_root(layout).unwrap();
        pass.run(&mut plan, &mut context).unwrap();
        assert_eq!(
            calls.load(Ordering::Relaxed),
            previous_calls + plan.nodes().len()
        );
        assert_eq!(
            context.annotations().get(layout).unwrap().axis_order,
            Some(AxisOrder::Chw)
        );
    }

    #[test]
    fn invalidated_same_size_rewrite_updates_dtype_and_layout() {
        let (mut plan, pass, calls) = fixture();
        let mut context = OptimizerContext::default();
        pass.run(&mut plan, &mut context).unwrap();
        let old_calls = calls.load(Ordering::Relaxed);
        let normalize = plan
            .nodes()
            .find(|(_, node)| matches!(node.payload_as::<ImageOp>(), Some(ImageOp::Normalize(_))))
            .unwrap()
            .0;
        let source = plan.node(normalize).unwrap().inputs().get(0).unwrap();
        plan.replace_node(
            normalize,
            ImageNode::new(
                NodeKind::Op,
                [source],
                Some(crate::pipeline::graph::ImagePayload::shared(
                    ImageOp::hwc_to_chw(),
                )),
            ),
        )
        .unwrap();
        pass.run(&mut plan, &mut context).unwrap();
        assert_eq!(
            calls.load(Ordering::Relaxed),
            old_calls + plan.nodes().len()
        );
        let output = context.annotations().get(plan.root().unwrap()).unwrap();
        assert_eq!(output.dtype, Some(DataType::U8));
        assert_eq!(output.axis_order, Some(AxisOrder::Chw));
    }

    #[test]
    fn invalidated_rewrite_preserves_semantic_validation_errors() {
        let (mut plan, pass, calls) = fixture();
        let mut context = OptimizerContext::default();
        pass.run(&mut plan, &mut context).unwrap();
        let old_calls = calls.load(Ordering::Relaxed);
        let normalize = plan
            .nodes()
            .find(|(_, node)| matches!(node.payload_as::<ImageOp>(), Some(ImageOp::Normalize(_))))
            .unwrap()
            .0;
        let source = plan.node(normalize).unwrap().inputs().get(0).unwrap();
        plan.replace_node(
            normalize,
            ImageNode::new(
                NodeKind::Op,
                [source],
                Some(crate::pipeline::graph::ImagePayload::shared(
                    ImageOp::convert_image_dtype(DType::I64),
                )),
            ),
        )
        .unwrap();
        context.clear_annotations();
        let error = pass.run(&mut plan, &mut context).unwrap_err();
        assert!(
            error.contains("image dtype conversion supports uint8 and float32"),
            "{error}"
        );
        assert!(calls.load(Ordering::Relaxed) > old_calls);
    }
}
