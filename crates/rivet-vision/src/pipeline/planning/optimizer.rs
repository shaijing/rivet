//! Explicit vision domain hooks for Rivet's generic planner.

use std::sync::Arc;

use crate::pipeline::graph::{
    AxisOrder, Contiguity, DeviceClass, FusionCandidate, ImageGraph, ImageNode, KernelCapabilities,
    KernelCapability, KernelClass, KernelRequirements, MachineProfile, NodeId, NodeKind,
    OperatorStage, OptimizerContext, OptimizerPass, PassResult, PropertyAnnotations,
    PropertyInference, ValueProperties,
};

use super::cached_inference::CachedInferProperties as InferProperties;
use super::inference::VisionPropertyInference;
use super::logical::FusionGroupPayload;
use super::options::ImageOptimizationOptions;
use crate::errors::invalid_pipeline;
#[cfg(test)]
use crate::pipeline::op::SourceOp;
use crate::pipeline::op::{ImageOp, IndexOp};
use crate::sample::image::ImageAxisOrder;

#[cfg(test)]
pub(crate) fn optimize_vision_plan(
    plan: &mut ImageGraph,
    workers: usize,
) -> Result<OptimizerContext, crate::errors::VisionError> {
    optimize_vision_plan_with_placement(plan, workers).map(|(context, _)| context)
}

#[cfg(test)]
pub(crate) fn optimize_vision_plan_with_placement(
    plan: &mut ImageGraph,
    workers: usize,
) -> Result<(OptimizerContext, crate::pipeline::graph::PlacementPlan), crate::errors::VisionError> {
    optimize_vision_plan_with_options(plan, workers, ImageOptimizationOptions::default())
}

pub(crate) fn optimize_vision_plan_with_options(
    plan: &mut ImageGraph,
    workers: usize,
    options: ImageOptimizationOptions,
) -> Result<(OptimizerContext, crate::pipeline::graph::PlacementPlan), crate::errors::VisionError> {
    optimize_vision_plan_impl(plan, workers, options, false, true)
}

pub(crate) fn optimize_vision_plan_for_execution(
    plan: &mut ImageGraph,
    workers: usize,
    options: ImageOptimizationOptions,
) -> Result<(OptimizerContext, crate::pipeline::graph::PlacementPlan), crate::errors::VisionError> {
    optimize_vision_plan_impl(plan, workers, options, true, false)
}

fn optimize_vision_plan_impl(
    plan: &mut ImageGraph,
    workers: usize,
    options: ImageOptimizationOptions,
    prepare_execution: bool,
    collect_placement_explain: bool,
) -> Result<(OptimizerContext, crate::pipeline::graph::PlacementPlan), crate::errors::VisionError> {
    let machine = vision_machine_profile(workers);
    let passes = ImagePasses {
        workers,
        machine: machine.clone(),
        options,
        prepare_execution,
        collect_placement_explain,
    }
    .build();
    let mut context = crate::pipeline::graph::optimize(
        plan,
        &passes,
        &VisionPropertyInference::new(workers),
        crate::pipeline::graph::OptimizerOptions {
            record_snapshots: options.record_snapshots,
        },
    )
    .map_err(|error| invalid_pipeline(format!("logical optimizer failed: {error}")))?;
    let placement = context
        .take_placement()
        .ok_or_else(|| invalid_pipeline("optimizer did not produce placement"))?;
    Ok((context, placement))
}
fn vision_machine_profile(workers: usize) -> MachineProfile {
    MachineProfile {
        cpu_threads: workers.max(1),
        ..MachineProfile::default()
    }
}

impl crate::pipeline::builder::ImagePipeline {
    /// Explain declared and optimized logical graphs using configurable rules.
    pub fn optimization_explain(
        &self,
        options: ImageOptimizationOptions,
    ) -> Result<String, crate::errors::VisionError> {
        if self
            .batch_mix_boundary
            .is_some_and(|(steps, ops, indices, batched)| {
                !batched
                    || steps != self.steps.len()
                    || ops != self.ops.len()
                    || indices != self.index_ops.len()
            })
        {
            return Err(invalid_pipeline(
                "MixUp/CutMix must follow an explicit batch and all image/index operations",
            ));
        }
        for config in &self.batch_mixing {
            config.validate()?;
        }
        let mut plan = self.to_graph();
        super::logical::assign_missing_random_identities(&mut plan)?;
        let original = plan
            .explain()
            .map_err(|error| invalid_pipeline(error.to_string()))?;
        let (context, placement) =
            optimize_vision_plan_with_options(&mut plan, self.runtime.num_workers, options)?;
        let optimized = plan
            .explain()
            .map_err(|error| invalid_pipeline(error.to_string()))?;
        let mut explanation =
            format!("Declared logical graph:\n{original}\nOptimized logical graph:\n{optimized}\n");
        explanation.push_str(
            &placement
                .explain(&plan, context.annotations())
                .map_err(|error| invalid_pipeline(error.to_string()))?,
        );
        for diagnostic in &context.diagnostics {
            if diagnostic.code != "placement.explain" {
                explanation.push_str(&format!("  {}: {}\n", diagnostic.code, diagnostic.message));
            }
        }
        for (pass, snapshot) in context.snapshots {
            explanation.push_str(&format!("\nSnapshot {pass}:\n{snapshot}"));
        }
        for config in &self.batch_mixing {
            explanation.push_str(&format!(
                "\nTerminal batch output: {} alpha={} num_classes={:?}\n",
                config.name(),
                config.alpha,
                config.num_classes
            ));
        }
        Ok(explanation)
    }
    /// Produce a deterministic placement explanation for this pipeline on the
    /// supplied machine profile. Only registered implementations are eligible.
    pub fn placement_explain(
        &self,
        mut machine: MachineProfile,
    ) -> Result<String, crate::errors::VisionError> {
        if !self.device_cuts.is_empty() {
            return Err(invalid_pipeline(
                "DeviceCut placement validation is not implemented yet",
            ));
        }
        // A backend's registered capabilities describe what could execute on
        // that device; they do not opt a pipeline into device execution.
        machine.available_devices = vec![DeviceClass::Cpu];
        let mut plan = self.to_graph();
        let passes = ImagePasses {
            workers: self.runtime.num_workers,
            machine,
            options: ImageOptimizationOptions::default(),
            prepare_execution: false,
            collect_placement_explain: true,
        }
        .build();
        let context = crate::pipeline::graph::optimize(
            &mut plan,
            &passes,
            &VisionPropertyInference::new(self.runtime.num_workers),
            Default::default(),
        )
        .map_err(|error| invalid_pipeline(format!("logical optimizer failed: {error}")))?;
        let mut explanation = context
            .diagnostics
            .iter()
            .find(|diagnostic| diagnostic.code == "placement.explain")
            .map(|diagnostic| diagnostic.message.clone())
            .ok_or_else(|| invalid_pipeline("optimizer did not produce placement explanation"))?;
        let placement = context
            .placement()
            .ok_or_else(|| invalid_pipeline("optimizer did not produce placement"))?;
        for candidate in &placement.candidates {
            explanation.push_str(&format!(
                "  physical candidate %{}: {} device={:?}\n",
                candidate.node.index(),
                candidate.kernel,
                candidate.device,
            ));
        }
        Ok(explanation)
    }
}

struct ImagePasses {
    workers: usize,
    machine: MachineProfile,
    options: ImageOptimizationOptions,
    prepare_execution: bool,
    collect_placement_explain: bool,
}
impl ImagePasses {
    fn build(&self) -> Vec<Arc<dyn OptimizerPass>> {
        let inference: Arc<dyn PropertyInference> =
            Arc::new(VisionPropertyInference::new(self.workers));
        let mut passes: Vec<Arc<dyn OptimizerPass>> = vec![
            Arc::new(Canonicalize),
            Arc::new(InferProperties(inference)),
            Arc::new(EliminateIdentityLayout),
            Arc::new(InferProperties(Arc::new(VisionPropertyInference::new(
                self.workers,
            )))),
            Arc::new(SemanticRewrite {
                allow_float_reassociation: self.options.allow_float_reassociation,
            }),
            Arc::new(EliminateDeadNodes),
            Arc::new(InferProperties(Arc::new(VisionPropertyInference::new(
                self.workers,
            )))),
            Arc::new(IndexSourcePushdown {
                workers: self.workers,
            }),
            Arc::new(super::canonicalize::CanonicalizeSelectionsLayouts {
                selections: self.options.canonicalize_selections,
                layouts: self.options.canonicalize_layouts,
            }),
            Arc::new(EliminateDeadNodes),
            Arc::new(InferProperties(Arc::new(VisionPropertyInference::new(
                self.workers,
            )))),
        ];
        if self.options.common_subplan_elimination {
            passes.push(Arc::new(super::cse::Cse));
            passes.push(Arc::new(InferProperties(Arc::new(
                VisionPropertyInference::new(self.workers),
            ))));
        }
        let mut physical_passes: Vec<Arc<dyn OptimizerPass>> = vec![
            Arc::new(FusionDiscovery),
            Arc::new(EliminateDeadNodes),
            Arc::new(InferProperties(Arc::new(VisionPropertyInference::new(
                self.workers,
            )))),
        ];
        if self.prepare_execution {
            physical_passes.push(Arc::new(PrepareExecution {
                workers: self.workers,
            }));
            physical_passes.push(Arc::new(InferProperties(Arc::new(
                VisionPropertyInference::new(self.workers),
            ))));
        }
        physical_passes.push(Arc::new(PlacementBoundary {
            capabilities: vision_kernel_capabilities(),
            machine: self.machine.clone(),
            collect_explain: self.collect_placement_explain,
            execution_workers: self.prepare_execution.then_some(self.workers),
        }));
        passes.extend(physical_passes);
        passes
    }
}

struct EliminateDeadNodes;
impl OptimizerPass for EliminateDeadNodes {
    fn name(&self) -> &'static str {
        "dead-node-elimination"
    }
    fn run(
        &self,
        plan: &mut ImageGraph,
        context: &mut OptimizerContext,
    ) -> Result<PassResult, String> {
        let mapping = plan
            .prune_unreachable()
            .map_err(|error| error.to_string())?;
        let changed = mapping.iter().any(Option::is_none)
            || mapping
                .iter()
                .enumerate()
                .any(|(old, new)| new.is_some_and(|new| new.index() != old));
        if changed {
            context.clear_annotations();
        }
        Ok(PassResult {
            changed,
            diagnostics: Vec::new(),
            ..PassResult::default()
        })
    }
}

struct SemanticRewrite {
    allow_float_reassociation: bool,
}
impl OptimizerPass for SemanticRewrite {
    fn requires_properties(&self) -> bool {
        true
    }
    fn name(&self) -> &'static str {
        "semantic-rewrite"
    }
    fn run(
        &self,
        plan: &mut ImageGraph,
        context: &mut OptimizerContext,
    ) -> Result<PassResult, String> {
        let mut changed = false;
        let order = plan.preorder().map_err(|error| error.to_string())?;
        for id in order {
            let node = plan.node(id).map_err(|error| error.to_string())?;
            let Some(input_id) = node.inputs().get(0) else {
                continue;
            };
            if let Some(crop) = node.payload_as::<ImageOp>() {
                let input_properties = context.annotations().get(input_id);
                if input_properties.is_some_and(|properties| is_identity_crop(crop, properties)) {
                    plan.redirect_uses(id, input_id)
                        .map_err(|error| error.to_string())?;
                    context.diagnostics.push(crate::pipeline::graph::Diagnostic {
                        code: "rewrite.identity-crop",
                        message: format!(
                            "removed full-image crop at node %{} using known input shape; values, layout, dtype, and randomness are unchanged",
                            id.index()
                        ),
                    });
                    changed = true;
                    continue;
                }
            }
            let Some(ImageOp::ConvertImageDtype(config)) = node.payload_as::<ImageOp>() else {
                continue;
            };
            let Some(input_properties) = context.annotations().get(input_id) else {
                continue;
            };

            // A conversion that preserves dtype is a semantic no-op. Dtype is
            // the only changed property for this operation; shape, layout,
            // ordering, randomness, and values are unchanged.
            let target_dtype = match config.dtype {
                rivet_core::DType::U8 => crate::pipeline::graph::DataType::U8,
                rivet_core::DType::F32 => crate::pipeline::graph::DataType::F32,
                _ => continue,
            };
            if input_properties.dtype == Some(target_dtype) {
                plan.redirect_uses(id, input_id)
                    .map_err(|error| error.to_string())?;
                context
                    .diagnostics
                    .push(crate::pipeline::graph::Diagnostic {
                        code: "rewrite.identity-dtype",
                        message: format!(
                            "removed identity ConvertImageDtype at node %{}",
                            id.index()
                        ),
                    });
                changed = true;
                continue;
            }

            // U8 -> F32 conversion followed by Normalize has the same real
            // arithmetic as Normalize's U8 kernel, with different rounding.
            // Require the conversion to feed only this Normalize so bypassing
            // it cannot alter a sibling consumer that expects F32 values.
            if config.dtype != rivet_core::DType::F32
                || input_properties.dtype != Some(crate::pipeline::graph::DataType::U8)
            {
                continue;
            }
            // Reassociation can change floating-point rounding even when the
            // mathematical expression agrees. Require an explicit opt-in.
            if !self.allow_float_reassociation {
                continue;
            }
            let children = plan.children(id).map_err(|error| error.to_string())?;
            let [normalize_id] = children.as_slice() else {
                continue;
            };
            let normalize = plan
                .node(*normalize_id)
                .map_err(|error| error.to_string())?;
            if !matches!(
                normalize.payload_as::<ImageOp>(),
                Some(ImageOp::Normalize(_))
            ) || normalize.inputs().get(0) != Some(id)
            {
                continue;
            }
            plan.redirect_uses(id, input_id)
                .map_err(|error| error.to_string())?;
            context.diagnostics.push(crate::pipeline::graph::Diagnostic {
                code: "rewrite.dtype-late-promotion",
                message: format!(
                    "bypassed U8->F32 conversion at node %{} before Normalize with explicit float reassociation permission; preserves HWC/CHW order but may change low floating-point bits",
                    id.index()
                ),
            });
            changed = true;
        }
        if changed {
            context.clear_annotations();
        }
        Ok(PassResult {
            changed,
            diagnostics: Vec::new(),
            ..PassResult::default()
        })
    }
}

struct Canonicalize;
impl OptimizerPass for Canonicalize {
    fn name(&self) -> &'static str {
        "canonicalization"
    }
    fn run(
        &self,
        plan: &mut ImageGraph,
        context: &mut OptimizerContext,
    ) -> Result<PassResult, String> {
        let mapping = plan.canonicalize().map_err(|error| error.to_string())?;
        let changed = mapping.iter().any(Option::is_none)
            || mapping
                .iter()
                .enumerate()
                .any(|(old, new)| new.is_some_and(|new| new.index() != old));
        if changed {
            context.clear_annotations();
        }
        Ok(PassResult {
            changed,
            diagnostics: Vec::new(),
            ..PassResult::default()
        })
    }
}

struct EliminateIdentityLayout;
impl OptimizerPass for EliminateIdentityLayout {
    fn requires_properties(&self) -> bool {
        true
    }
    fn name(&self) -> &'static str {
        "simplify-identity-layout"
    }
    fn run(
        &self,
        plan: &mut ImageGraph,
        context: &mut OptimizerContext,
    ) -> Result<PassResult, String> {
        let order = plan.preorder().map_err(|error| error.to_string())?;
        let mut changed = false;
        for id in order {
            let node = plan.node(id).map_err(|error| error.to_string())?;
            let Some(ImageOp::Layout(config)) = node.payload_as::<ImageOp>() else {
                continue;
            };
            let Some(input) = node.inputs().get(0) else {
                continue;
            };
            let same_order =
                context.annotations().get(input).and_then(axis_order) == Some(config.axis_order);
            if same_order {
                plan.redirect_uses(id, input)
                    .map_err(|error| error.to_string())?;
                context
                    .diagnostics
                    .push(crate::pipeline::graph::Diagnostic {
                        code: "rewrite.identity-layout",
                        message: format!("removed redundant Layout at node %{}", id.index()),
                    });
                changed = true;
            }
        }
        if changed {
            context.clear_annotations();
        }
        Ok(PassResult {
            changed,
            diagnostics: Vec::new(),
            ..PassResult::default()
        })
    }
}

/// Push selection toward source reads using approved, adjacent IR rewrites.
/// Index order and image order are each preserved. Unknown operators remain
/// barriers, following the rule-local approach of Polars SlicePushDown.
struct IndexSourcePushdown {
    workers: usize,
}
impl OptimizerPass for IndexSourcePushdown {
    fn requires_properties(&self) -> bool {
        true
    }
    fn name(&self) -> &'static str {
        "source-index-pushdown"
    }
    fn run(
        &self,
        plan: &mut ImageGraph,
        context: &mut OptimizerContext,
    ) -> Result<PassResult, String> {
        let order = plan
            .topological_order()
            .map_err(|error| error.to_string())?;
        // Maintain consumer edges through adjacent swaps instead of traversing
        // the entire graph again to decide whether each producer is shared.
        let mut consumers = std::collections::HashMap::<
            crate::pipeline::graph::NodeId,
            Vec<crate::pipeline::graph::NodeId>,
        >::new();
        for &consumer in &order {
            for input in plan
                .node(consumer)
                .map_err(|error| error.to_string())?
                .inputs()
                .iter()
            {
                consumers.entry(input).or_default().push(consumer);
            }
        }
        let mut changed = false;
        let mut moved = 0usize;
        let mut index_count = 0usize;
        for id in order {
            if plan.node(id).map_err(|error| error.to_string())?.kind() != NodeKind::Index {
                continue;
            }
            index_count += 1;
            loop {
                let index = plan.node(id).map_err(|error| error.to_string())?.clone();
                if index.payload_as::<IndexOp>().is_none() || index.inputs().len() != 1 {
                    return Err(format!(
                        "index node %{} must carry a unary vision IndexOp",
                        id.index()
                    ));
                }
                let input_id = index.inputs().get(0).expect("unary index");
                let input = plan
                    .node(input_id)
                    .map_err(|error| error.to_string())?
                    .clone();
                if matches!(input.kind(), NodeKind::Source | NodeKind::Index) {
                    // Adjacent indexes are intentionally never commuted: e.g.
                    // Shuffle -> Take selects different samples from Take -> Shuffle.
                    break;
                }
                let rejection = if input.inputs().len() != 1 {
                    Some("multi-input operation is a selection pushdown barrier")
                } else {
                    if consumers.get(&input_id).map_or(0, Vec::len) != 1
                        || plan.root().ok() == Some(input_id)
                    {
                        Some("shared operation is a selection pushdown barrier")
                    } else {
                        super::semantics::allows_index_pushdown(
                            &input,
                            input
                                .inputs()
                                .get(0)
                                .and_then(|upstream| context.annotations().get(upstream)),
                        )
                        .err()
                    }
                };
                if let Some(reason) = rejection {
                    let diagnostic = crate::pipeline::graph::Diagnostic {
                        code: "rewrite.index-pushdown-blocked",
                        message: format!(
                            "retained index %{} after %{}: {reason}",
                            id.index(),
                            input_id.index()
                        ),
                    };
                    if !context.diagnostics.contains(&diagnostic) {
                        context.diagnostics.push(diagnostic);
                    }
                    break;
                }
                let upstream = input.inputs().get(0).expect("checked unary image");
                let old_output = context.annotations().get(id).cloned();
                let downstream = consumers.get(&id).cloned().unwrap_or_default();
                // Rewire only affected consumers, preserving repeated input
                // ports and semantic IDs. The producer has a sole consumer.
                for consumer in &downstream {
                    let node = plan
                        .node(*consumer)
                        .map_err(|error| error.to_string())?
                        .clone();
                    let inputs = node
                        .inputs()
                        .iter()
                        .map(|input| if input == id { input_id } else { input })
                        .collect::<Vec<_>>();
                    plan.replace_node(*consumer, node.with_inputs(inputs))
                        .map_err(|error| error.to_string())?;
                }
                if plan.root().ok() == Some(id) {
                    plan.set_root(input_id).map_err(|error| error.to_string())?;
                }
                plan.replace_node(id, index.with_inputs([upstream]))
                    .map_err(|error| error.to_string())?;
                plan.replace_node(input_id, input.with_inputs([id]))
                    .map_err(|error| error.to_string())?;
                if let Some(upstream_consumers) = consumers.get_mut(&upstream) {
                    for consumer in upstream_consumers {
                        if *consumer == input_id {
                            *consumer = id;
                        }
                    }
                }
                consumers.insert(input_id, downstream);
                consumers.insert(id, vec![input_id]);
                context.take_placement();
                plan.validate().map_err(|error| error.to_string())?;
                let inference = VisionPropertyInference::new(self.workers);
                let upstream_properties = context
                    .annotations()
                    .get(upstream)
                    .cloned()
                    .ok_or_else(|| "selection rewrite lost upstream properties".to_owned())?;
                let selected = inference.infer_node(
                    plan.node(id).map_err(|error| error.to_string())?,
                    &[upstream_properties],
                )?;
                let image = inference.infer_node(
                    plan.node(input_id).map_err(|error| error.to_string())?,
                    std::slice::from_ref(&selected),
                )?;
                if old_output.as_ref() == Some(&image) {
                    // Consumers see the same properties; only the two swapped
                    // nodes need updating. Fall back if a domain fact changes.
                    context.annotations_mut().insert(id, selected);
                    context.annotations_mut().insert(input_id, image);
                    context.annotations_mut().certify_preserved(plan);
                } else {
                    let annotations = plan
                        .infer_properties(&inference)
                        .map_err(|error| error.to_string())?;
                    context.set_annotations(annotations);
                }
                changed = true;
                moved += 1;
            }
        }
        let mut result = PassResult {
            changed,
            ..PassResult::default()
        };
        if moved > 0 {
            result = result.diagnostic(
                "rewrite.index-source-pushdown",
                format!("moved selection across {moved} independent image operation(s); image order, index order, and stable source-sample random streams are preserved; unselected sample errors are not evaluated"),
            );
        } else if index_count > 0 {
            // Keep an explanation for plans already built with a source prefix.
            let diagnostic = crate::pipeline::graph::Diagnostic {
                code: "rewrite.index-source-prefix",
                message: format!(
                    "{index_count} index operation(s) retain declared order; only a contiguous source prefix is eligible for sampler lowering"
                ),
            };
            if !context.diagnostics.contains(&diagnostic) {
                context.diagnostics.push(diagnostic);
            }
        }
        Ok(result)
    }
}

fn axis_order(properties: &ValueProperties) -> Option<ImageAxisOrder> {
    match properties.axis_order.as_ref()? {
        AxisOrder::Hwc | AxisOrder::Nhwc => Some(ImageAxisOrder::Hwc),
        AxisOrder::Chw | AxisOrder::Nchw => Some(ImageAxisOrder::Chw),
        AxisOrder::Other(_) => None,
    }
}

fn is_identity_crop(op: &ImageOp, properties: &ValueProperties) -> bool {
    let Some(shape) = properties.shape.as_ref() else {
        return false;
    };
    let dims = shape.dims();
    if dims.len() != 3 {
        return false;
    }
    let spatial_dims = match axis_order(properties) {
        Some(ImageAxisOrder::Hwc) => (dims[0], dims[1]),
        Some(ImageAxisOrder::Chw) => (dims[1], dims[2]),
        None => return false,
    };
    let (
        crate::pipeline::graph::ShapeDim::Known(height),
        crate::pipeline::graph::ShapeDim::Known(width),
    ) = spatial_dims
    else {
        return false;
    };
    match op {
        ImageOp::Crop(config) => {
            config.x == 0
                && config.y == 0
                && config.width as usize == width
                && config.height as usize == height
        }
        ImageOp::CenterCrop(config) => {
            config.width as usize == width && config.height as usize == height
        }
        _ => false,
    }
}

/// Discover normalize-layout fusions after property inference.
struct FusionDiscovery;
impl OptimizerPass for FusionDiscovery {
    fn requires_properties(&self) -> bool {
        true
    }
    fn name(&self) -> &'static str {
        "fusion-discovery"
    }
    fn is_fusion_discovery(&self) -> bool {
        true
    }
    fn run(
        &self,
        _plan: &mut ImageGraph,
        _context: &mut OptimizerContext,
    ) -> Result<PassResult, String> {
        Ok(PassResult::unchanged())
    }
}

pub(crate) struct NormalizeLayoutFusion;
impl NormalizeLayoutFusion {
    pub(crate) fn name(&self) -> &'static str {
        "normalize-layout"
    }
    pub(crate) fn discover(
        &self,
        plan: &ImageGraph,
        annotations: &PropertyAnnotations,
    ) -> Result<Vec<FusionCandidate>, String> {
        let mut candidates = Vec::new();
        let order = plan.preorder().map_err(|error| error.to_string())?;
        let mut uses = std::collections::HashMap::<NodeId, usize>::new();
        for &id in &order {
            for input in plan
                .node(id)
                .map_err(|error| error.to_string())?
                .inputs()
                .iter()
            {
                *uses.entry(input).or_default() += 1;
            }
        }
        *uses
            .entry(plan.root().map_err(|error| error.to_string())?)
            .or_default() += 1;
        for id in order {
            let node = plan.node(id).map_err(|error| error.to_string())?;
            if let Some(ImageOp::Layout(layout_config)) = node.payload_as::<ImageOp>() {
                let Some(normalize_id) = node.inputs().get(0) else {
                    continue;
                };
                let normalize = plan.node(normalize_id).map_err(|error| error.to_string())?;
                let Some(normalize_op @ ImageOp::Normalize(_)) = normalize.payload_as::<ImageOp>()
                else {
                    continue;
                };
                let safe_to_fuse = super::semantics::image_semantics(normalize_op).allows_sharing()
                    && node
                        .payload_as::<ImageOp>()
                        .is_some_and(|op| super::semantics::image_semantics(op).allows_sharing());
                let Some(normalize_input) = normalize.inputs().get(0) else {
                    continue;
                };
                let props = annotations.get(normalize_input);
                let shared_normalize = uses.get(&normalize_id).copied() != Some(1);
                let legal = safe_to_fuse
                    && !shared_normalize
                    && props.is_some_and(|p| {
                        p.dtype == Some(crate::pipeline::graph::DataType::U8)
                            && axis_order(p) == Some(ImageAxisOrder::Hwc)
                            && layout_config.axis_order == ImageAxisOrder::Chw
                    });
                let reason = if shared_normalize {
                    "retains shared Normalize output to avoid duplicating normalization work"
                        .to_owned()
                } else if legal {
                    "requires U8 HWC input and CHW output; equivalent sample and batch fused kernels are available".to_owned()
                } else {
                    "requires U8 HWC input and CHW output; inferred properties do not satisfy the rule"
                        .to_owned()
                };
                let mut candidate = FusionCandidate::new(
                    plan,
                    annotations,
                    self.name(),
                    "NormalizeToChw",
                    vec![normalize_id, id],
                    vec![id],
                )?;
                candidate.legal = legal;
                candidate.reason = reason;
                candidates.push(candidate);
            }

            // Crop followed by resize cannot be reordered unchanged: crop
            // coordinates are in source pixels, while resize coordinates and
            // interpolation borders are relative to the cropped image.
            if matches!(node.payload_as::<ImageOp>(), Some(ImageOp::Resize(_))) {
                if let Some(crop_id) = node.inputs().get(0) {
                    let crop = plan.node(crop_id).map_err(|error| error.to_string())?;
                    if matches!(
                        crop.payload_as::<ImageOp>(),
                        Some(ImageOp::Crop(_) | ImageOp::CenterCrop(_))
                    ) {
                        let mut candidate = FusionCandidate::new(
                            plan,
                            annotations,
                            self.name(),
                            "CropResize",
                            vec![crop_id, id],
                            vec![id],
                        )?;
                        candidate.legal = false;
                        candidate.reason = "not safe to reorder without transforming the crop rectangle and preserving interpolation/border semantics; no crop-resize fused kernel is registered".to_owned();
                        candidates.push(candidate);
                    }
                }
            }

            // A horizontal flip commutes with per-channel affine normalization
            // for the same HWC image values, but the available implementation
            // crosses sample and batch stages, so it remains unfused.
            if matches!(node.payload_as::<ImageOp>(), Some(ImageOp::Normalize(_))) {
                if let Some(flip_id) = node.inputs().get(0) {
                    let flip = plan.node(flip_id).map_err(|error| error.to_string())?;
                    if matches!(flip.payload_as::<ImageOp>(), Some(ImageOp::Flip(_))) {
                        let input_id = flip.inputs().get(0);
                        let props = input_id.and_then(|input| annotations.get(input));
                        let semantic_commute = props.is_some_and(|p| {
                            p.dtype == Some(crate::pipeline::graph::DataType::U8)
                                && axis_order(p) == Some(ImageAxisOrder::Hwc)
                        });
                        let mut candidate = FusionCandidate::new(
                            plan,
                            annotations,
                            self.name(),
                            "FlipNormalize",
                            vec![flip_id, id],
                            vec![id],
                        )?;
                        candidate.legal = false;
                        candidate.reason = if semantic_commute {
                            "spatial flip commutes with per-channel affine normalization for U8 HWC values, but sample-to-batch stage movement changes worker execution and no cross-stage fused kernel is registered".to_owned()
                        } else {
                            "requires known U8 HWC input to establish commutation; properties are insufficient".to_owned()
                        };
                        candidates.push(candidate);
                    }
                }
            }
        }
        Ok(candidates)
    }

    pub(crate) fn validate(
        &self,
        plan: &ImageGraph,
        candidate: &FusionCandidate,
        annotations: &PropertyAnnotations,
    ) -> Result<(), String> {
        if candidate.name != "NormalizeToChw"
            || !self.discover(plan, annotations)?.iter().any(|fresh| {
                fresh.legal
                    && fresh.name == candidate.name
                    && fresh.nodes == candidate.nodes
                    && fresh.outputs == candidate.outputs
            })
        {
            return Err("NormalizeToChw no longer satisfies dtype, layout, adjacency or exclusive-use prerequisites".into());
        }
        Ok(())
    }

    pub(crate) fn apply(
        &self,
        plan: &mut ImageGraph,
        candidate: &FusionCandidate,
        context: &mut OptimizerContext,
    ) -> Result<PassResult, String> {
        candidate.validate(plan, context.annotations())?;
        self.validate(plan, candidate, context.annotations())?;
        let [normalize_id, layout_id] = candidate.nodes.as_slice() else {
            return Err("NormalizeToChw fusion requires two node ids".to_owned());
        };
        let normalize_node = plan
            .node(*normalize_id)
            .map_err(|error| error.to_string())?;
        let layout_node = plan.node(*layout_id).map_err(|error| error.to_string())?;
        let Some(ImageOp::Normalize(normalize)) = normalize_node.payload_as::<ImageOp>() else {
            return Err("NormalizeToChw fusion lost its Normalize node".to_owned());
        };
        let Some(ImageOp::Layout(layout)) = layout_node.payload_as::<ImageOp>() else {
            return Err("NormalizeToChw fusion lost its Layout node".to_owned());
        };
        let input = normalize_node
            .inputs()
            .get(0)
            .ok_or_else(|| "Normalize node has no input".to_owned())?;
        let ops = vec![
            ImageOp::Normalize(normalize.clone()),
            ImageOp::Layout(*layout),
        ];
        let fused = plan.add_node(ImageNode::new(
            NodeKind::Op,
            [input],
            Some(crate::pipeline::graph::ImagePayload::shared(
                FusionGroupPayload {
                    name: "NormalizeToChw",
                    ops,
                },
            )),
        ));
        plan.redirect_uses(*layout_id, fused)
            .map_err(|error| error.to_string())?;
        context.clear_annotations();
        Ok(PassResult::changed().diagnostic(
            "fusion.applied",
            format!(
                "replaced Normalize %{} + Layout %{} with NormalizeToChw FusionGroup %{}",
                normalize_id.index(),
                layout_id.index(),
                fused.index()
            ),
        ))
    }
}

/// Selection currently executes only as a contiguous, unbranched source
/// prefix. Keep residual selections in the IR and report the unsupported
/// runtime capability before placement emits an unrelated kernel error.
fn validate_source_index_prefix(plan: &ImageGraph) -> Result<(), String> {
    for id in plan
        .topological_order()
        .map_err(|error| error.to_string())?
    {
        if plan.node(id).map_err(|error| error.to_string())?.kind() != NodeKind::Index {
            continue;
        }
        let mut current = id;
        let legal = loop {
            let node = plan.node(current).map_err(|error| error.to_string())?;
            if node.kind() != NodeKind::Index || node.inputs().len() != 1 {
                break false;
            }
            let input = node.inputs().get(0).expect("unary index");
            let children = plan.children(input).map_err(|error| error.to_string())?;
            if children.as_slice() != [current] {
                break false;
            }
            match plan.node(input).map_err(|error| error.to_string())?.kind() {
                NodeKind::Source => break true,
                NodeKind::Index => current = input,
                _ => break false,
            }
        };
        if !legal {
            return Err(format!(
                "index operation at node %{} remains outside the shared source prefix: branch-local or post-barrier index execution is not implemented; the optimizer retained its declared position",
                id.index()
            ));
        }
    }
    Ok(())
}

/// Concrete implementation selection happens once after semantic convergence.
/// A later logical fusion pass must not fold the prepared kernel chain again.
struct PrepareExecution {
    workers: usize,
}
impl OptimizerPass for PrepareExecution {
    fn requires_properties(&self) -> bool {
        true
    }
    fn name(&self) -> &'static str {
        "prepare-vision-execution"
    }
    fn is_placement_boundary(&self) -> bool {
        true
    }
    fn run(
        &self,
        plan: &mut ImageGraph,
        context: &mut OptimizerContext,
    ) -> Result<PassResult, String> {
        if crate::pipeline::execution::fuse_terminal_tensor_conversion(
            plan,
            context.annotations(),
            self.workers,
        )
        .map_err(|error| error.to_string())?
        {
            context.clear_annotations();
            return Ok(PassResult::changed().diagnostic(
                "fusion.execution-selected",
                "fuse terminal ToTensor and Normalize on sample workers",
            ));
        }
        if let Some(reason) = crate::pipeline::execution::select_terminal_normalize_layout(
            plan,
            context.annotations(),
            self.workers,
        )
        .map_err(|error| error.to_string())?
        {
            context.clear_annotations();
            Ok(PassResult::changed().diagnostic("fusion.execution-split", reason))
        } else {
            Ok(PassResult::unchanged())
        }
    }
}

struct PlacementBoundary {
    capabilities: KernelCapabilities,
    machine: MachineProfile,
    collect_explain: bool,
    execution_workers: Option<usize>,
}

impl OptimizerPass for PlacementBoundary {
    fn requires_properties(&self) -> bool {
        true
    }
    fn name(&self) -> &'static str {
        "placement-boundary"
    }
    fn is_placement_boundary(&self) -> bool {
        true
    }
    fn run(
        &self,
        plan: &mut ImageGraph,
        context: &mut OptimizerContext,
    ) -> Result<PassResult, String> {
        validate_source_index_prefix(plan)?;
        let mut capabilities = self.capabilities.clone();
        if let Some(workers) = self.execution_workers {
            crate::pipeline::execution::register_execution_kernels(
                &mut capabilities,
                plan,
                context.annotations(),
                workers,
            )
            .map_err(|error| error.to_string())?;
        }
        let placement = crate::pipeline::graph::place(
            plan,
            context.annotations(),
            &capabilities,
            &self.machine,
        )
        .map_err(|error| error.to_string())?;
        if !self.collect_explain {
            context.set_placement(placement);
            return Ok(PassResult::unchanged());
        }
        let mut explanation = placement
            .explain(plan, context.annotations())
            .map_err(|error| error.to_string())?;
        for diagnostic in context.diagnostics.iter().filter(|diagnostic| {
            diagnostic.code.starts_with("fusion.") || diagnostic.code.starts_with("rewrite.")
        }) {
            explanation.push_str(&format!("  {}: {}\n", diagnostic.code, diagnostic.message));
        }
        if let Some(source) = plan
            .nodes()
            .find_map(|(_, node)| node.payload_as::<crate::pipeline::op::SourceOp>())
        {
            let capability = source.capabilities();
            explanation.push_str(&format!(
                "  source access={:?} batched={} zero_copy={} parallel={} async={} read_device={:?}\n",
                capability.access_pattern,
                capability.batched_reads,
                capability.zero_copy,
                capability.parallel_reads,
                capability.async_reads,
                capability.read_device,
            ));
        }
        context.set_placement(placement);
        Ok(PassResult::unchanged().diagnostic("placement.explain", explanation))
    }
}

pub(super) fn vision_kernel_capabilities() -> KernelCapabilities {
    use crate::pipeline::graph::NodeKind;

    let mut caps = KernelCapabilities::default();
    let cpu = DeviceClass::Cpu;
    let cpu_alignment = rivet_core::HOST_STORAGE_ALIGNMENT;
    let mut register = |operator: &str,
                        node_kind,
                        class,
                        stage,
                        parallel,
                        in_place,
                        contiguity,
                        fusion_tags: &[&str]| {
        let display_operator = operator
            .strip_suffix("::*")
            .map(|domain| format!("{domain}::ImageOp"))
            .unwrap_or_else(|| operator.to_owned());
        caps.register(KernelCapability {
            name: format!("{display_operator}-cpu-{stage:?}"),
            operator: operator.to_owned(),
            node_kind,
            device: cpu.clone(),
            class,
            requirements: KernelRequirements {
                output_stage: Some(stage),
                ..KernelRequirements::default()
            },
            fusion_tags: fusion_tags.iter().map(|tag| (*tag).to_owned()).collect(),
            alignment_bytes: cpu_alignment,
            contiguity,
            temporary_bytes: 0,
            cost_hint: crate::pipeline::graph::KernelCostHint::default(),
            in_place,
            parallel,
        });
    };
    register(
        "vision::Source",
        NodeKind::Source,
        KernelClass::Source,
        OperatorStage::Source,
        false,
        true,
        Contiguity::Unknown,
        &[],
    );
    register(
        "vision::IndexOp",
        NodeKind::Index,
        KernelClass::Source,
        OperatorStage::Source,
        false,
        true,
        Contiguity::Unknown,
        &[],
    );
    register(
        "vision::*",
        NodeKind::Op,
        KernelClass::Sample,
        OperatorStage::Sample,
        true,
        false,
        Contiguity::Unknown,
        &[],
    );
    register(
        "vision::*",
        NodeKind::Op,
        KernelClass::Batch,
        OperatorStage::Batch,
        false,
        false,
        Contiguity::Unknown,
        &["Normalize", "Layout"],
    );
    register(
        "vision::*",
        NodeKind::Op,
        KernelClass::Sample,
        OperatorStage::Source,
        false,
        true,
        Contiguity::Unknown,
        &[],
    );
    register(
        "vision::BatchConfig",
        NodeKind::Batch,
        KernelClass::Batch,
        OperatorStage::Batch,
        false,
        false,
        Contiguity::Contiguous,
        &[],
    );
    for stage in [
        OperatorStage::Source,
        OperatorStage::Sample,
        OperatorStage::Batch,
    ] {
        register(
            "rivet::Sink",
            NodeKind::Sink,
            KernelClass::Sink,
            stage,
            false,
            true,
            Contiguity::Unknown,
            &[],
        );
    }
    drop(register);
    caps.register(KernelCapability {
        name: "vision::NormalizeToChw-cpu-Fused".to_owned(),
        operator: "vision::FusionGroup".to_owned(),
        node_kind: NodeKind::Op,
        device: cpu,
        class: KernelClass::Fused,
        requirements: KernelRequirements {
            input_representation: Some(crate::pipeline::graph::Representation::Image),
            input_dtype: Some(crate::pipeline::graph::DataType::U8),
            input_axis_order: Some(AxisOrder::Hwc),
            input_granularity: Some(crate::pipeline::graph::ValueGranularity::Sample),
            input_residency: Some(crate::pipeline::graph::Residency::Host),
            output_representation: Some(crate::pipeline::graph::Representation::Image),
            output_dtype: Some(crate::pipeline::graph::DataType::F32),
            output_axis_order: Some(AxisOrder::Chw),
            output_granularity: Some(crate::pipeline::graph::ValueGranularity::Sample),
            output_residency: Some(crate::pipeline::graph::Residency::Host),
            // Logical fusion preserves values; the physical implementation
            // chooses between a contiguous writer and a layout view.
            output_stage: Some(OperatorStage::Sample),
            ..KernelRequirements::default()
        },
        fusion_tags: vec!["NormalizeToChw".to_owned()],
        alignment_bytes: cpu_alignment,
        contiguity: Contiguity::Contiguous,
        temporary_bytes: 0,
        cost_hint: crate::pipeline::graph::KernelCostHint::default(),
        in_place: false,
        parallel: false,
    });
    let mut batch_fused = caps
        .iter()
        .find(|capability| capability.name == "vision::NormalizeToChw-cpu-Fused")
        .expect("registered CPU fusion")
        .clone();
    batch_fused.name = "vision::NormalizeToChw-cpu-BatchFused".to_owned();
    batch_fused.requirements.input_granularity =
        Some(crate::pipeline::graph::ValueGranularity::Batch);
    batch_fused.requirements.output_granularity =
        Some(crate::pipeline::graph::ValueGranularity::Batch);
    batch_fused.requirements.input_axis_order = Some(AxisOrder::Nhwc);
    batch_fused.requirements.output_axis_order = Some(AxisOrder::Nchw);
    batch_fused.requirements.output_stage = Some(OperatorStage::Batch);
    caps.register(batch_fused);
    caps
}

#[cfg(test)]
mod device_cut_tests {
    use super::*;
    use crate::pipeline::graph::{DeviceCut, DeviceTarget, ImageNode};
    use crate::pipeline::op::ImageOp;

    #[test]
    fn normalize_layout_fusion_does_not_cross_a_device_cut() {
        let mut plan = ImageGraph::new();
        let source = plan.add_node(ImageNode::new(NodeKind::Source, [], None));
        let normalize = plan.add_node(ImageNode::new(
            NodeKind::Op,
            [source],
            Some(crate::pipeline::graph::ImagePayload::shared(
                ImageOp::normalize(vec![0.5; 3], vec![0.5; 3]),
            )),
        ));
        let cut = plan.add_node(ImageNode::new(
            NodeKind::DeviceCut,
            [normalize],
            Some(crate::pipeline::graph::ImagePayload::shared(
                DeviceCut::new(DeviceTarget::metal(0)),
            )),
        ));
        let layout = plan.add_node(ImageNode::new(
            NodeKind::Op,
            [cut],
            Some(crate::pipeline::graph::ImagePayload::shared(
                ImageOp::hwc_to_chw(),
            )),
        ));
        let sink = plan.add_node(ImageNode::new(NodeKind::Sink, [layout], None));
        plan.set_root(sink).unwrap();

        let candidates = NormalizeLayoutFusion
            .discover(&plan, &PropertyAnnotations::default())
            .unwrap();
        assert!(candidates.is_empty());
        assert!(plan.validate().is_ok());
    }
}

#[cfg(test)]
mod index_pushdown_tests {
    use super::*;
    use crate::sample::image::DecodedSample;
    use crate::source::ImageSource;
    use rivet_data::dataset::Dataset;

    struct UnreadDataset;
    impl Dataset for UnreadDataset {
        type Item = DecodedSample;
        fn len(&self) -> usize {
            10
        }
        fn get_many(&self, _: &[usize]) -> rivet_data::DataResult<Vec<Self::Item>> {
            panic!("IR optimization must not read source data")
        }
    }

    fn source(plan: &mut ImageGraph) -> crate::pipeline::graph::NodeId {
        plan.add_node(ImageNode::new(
            NodeKind::Source,
            [],
            Some(crate::pipeline::graph::ImagePayload::shared(SourceOp::new(
                ImageSource::from_decoded(Arc::new(UnreadDataset)),
            ))),
        ))
    }
    fn inferred_context(plan: &ImageGraph) -> OptimizerContext {
        let mut context = OptimizerContext::default();
        context.set_annotations(
            plan.infer_properties(&VisionPropertyInference::new(0))
                .unwrap(),
        );
        context
    }

    #[test]
    fn adjacent_rewrites_preserve_both_sequences_and_random_identity() {
        let mut plan = ImageGraph::new();
        let source = source(&mut plan);
        let crop = plan.add_node(
            ImageNode::new(
                NodeKind::Op,
                [source],
                Some(crate::pipeline::graph::ImagePayload::shared(
                    ImageOp::random_crop(2, 2, 4),
                )),
            )
            .with_semantic_identity(44),
        );
        let normalize = plan.add_node(ImageNode::new(
            NodeKind::Op,
            [crop],
            Some(crate::pipeline::graph::ImagePayload::shared(
                ImageOp::normalize(vec![0.5; 3], vec![0.5; 3]),
            )),
        ));
        let take = plan.add_node(ImageNode::new(
            NodeKind::Index,
            [normalize],
            Some(crate::pipeline::graph::ImagePayload::shared(
                IndexOp::Take { count: 4 },
            )),
        ));
        let shuffle = plan.add_node(ImageNode::new(
            NodeKind::Index,
            [take],
            Some(crate::pipeline::graph::ImagePayload::shared(
                IndexOp::Shuffle { seed: 11 },
            )),
        ));
        let batch = plan.add_node(ImageNode::new(
            NodeKind::Batch,
            [shuffle],
            Some(crate::pipeline::graph::ImagePayload::shared(
                crate::pipeline::op::BatchConfig::new(4, false),
            )),
        ));
        plan.set_root(batch).unwrap();
        let mut context = inferred_context(&plan);
        let pass = IndexSourcePushdown { workers: 0 };
        assert!(pass.run(&mut plan, &mut context).unwrap().changed);
        assert_eq!(
            plan.topological_order().unwrap(),
            [source, take, shuffle, crop, normalize, batch]
        );
        assert_eq!(plan.node(crop).unwrap().semantic_identity(), Some(44));
        assert!(plan.validate().is_ok());
        assert!(!pass.run(&mut plan, &mut context).unwrap().changed);
        assert!(context.annotations().get(crop).is_some());
    }

    #[test]
    fn random_operation_without_stable_identity_stops_selection() {
        let mut plan = ImageGraph::new();
        let source = source(&mut plan);
        let crop = plan.add_node(ImageNode::new(
            NodeKind::Op,
            [source],
            Some(crate::pipeline::graph::ImagePayload::shared(
                ImageOp::random_crop(2, 2, 4),
            )),
        ));
        let take = plan.add_node(ImageNode::new(
            NodeKind::Index,
            [crop],
            Some(crate::pipeline::graph::ImagePayload::shared(
                IndexOp::Take { count: 4 },
            )),
        ));
        plan.set_root(take).unwrap();
        let mut context = inferred_context(&plan);
        assert!(
            !IndexSourcePushdown { workers: 0 }
                .run(&mut plan, &mut context)
                .unwrap()
                .changed
        );
        assert_eq!(plan.node(take).unwrap().inputs().get(0), Some(crop));
        assert!(
            context
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.message.contains("stable semantic identity"))
        );
    }

    #[test]
    fn shared_transform_and_batch_are_pushdown_barriers() {
        let mut plan = ImageGraph::new();
        let source = source(&mut plan);
        let image = plan.add_node(ImageNode::new(
            NodeKind::Op,
            [source],
            Some(crate::pipeline::graph::ImagePayload::shared(
                ImageOp::invert(),
            )),
        ));
        let take = plan.add_node(ImageNode::new(
            NodeKind::Index,
            [image],
            Some(crate::pipeline::graph::ImagePayload::shared(
                IndexOp::Take { count: 4 },
            )),
        ));
        let join = plan.add_node(ImageNode::new(
            NodeKind::Op,
            [take, image],
            Some(crate::pipeline::graph::ImagePayload::shared(
                crate::pipeline::ImageConcat { axis: 2 },
            )),
        ));
        plan.set_root(join).unwrap();
        let mut context = inferred_context(&plan);
        assert!(
            !IndexSourcePushdown { workers: 0 }
                .run(&mut plan, &mut context)
                .unwrap()
                .changed
        );
        assert!(
            context
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.message.contains("shared operation"))
        );
        let batch = plan.add_node(ImageNode::new(
            NodeKind::Batch,
            [image],
            Some(crate::pipeline::graph::ImagePayload::shared(
                crate::pipeline::op::BatchConfig::new(4, false),
            )),
        ));
        let take_batch = plan.add_node(ImageNode::new(
            NodeKind::Index,
            [batch],
            Some(crate::pipeline::graph::ImagePayload::shared(
                IndexOp::Take { count: 1 },
            )),
        ));
        plan.set_root(take_batch).unwrap();
        let mut context = inferred_context(&plan);
        assert!(
            !IndexSourcePushdown { workers: 0 }
                .run(&mut plan, &mut context)
                .unwrap()
                .changed
        );
        assert_eq!(plan.node(take_batch).unwrap().inputs().get(0), Some(batch));
    }

    #[test]
    fn unknown_unary_payload_is_not_inferred_to_be_pure() {
        let mut plan = ImageGraph::new();
        let source = source(&mut plan);
        let unknown = plan.add_node(ImageNode::new(NodeKind::Op, [source], None));
        let take = plan.add_node(ImageNode::new(
            NodeKind::Index,
            [unknown],
            Some(crate::pipeline::graph::ImagePayload::shared(
                IndexOp::Take { count: 4 },
            )),
        ));
        plan.set_root(take).unwrap();
        let mut context = OptimizerContext::default();
        assert!(
            !IndexSourcePushdown { workers: 0 }
                .run(&mut plan, &mut context)
                .unwrap()
                .changed
        );
        assert_eq!(plan.node(take).unwrap().inputs().get(0), Some(unknown));
        assert!(
            context
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.message.contains("unknown or multi-input"))
        );
    }
}
