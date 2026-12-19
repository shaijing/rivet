//! Image rewrite driver. Run the ordered image passes to convergence
//! before assigning worker stages. Recheck shared edges after each edit.
use super::*;
use crate::pipeline::planning::{
    inference::VisionPropertyInference, optimizer::NormalizeLayoutFusion,
};
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PassResult {
    /// A hint for direct callers; the driver derives actual IR change from revision.
    pub changed: bool,
    pub diagnostics: Vec<Diagnostic>,
    /// Descriptive change scope; revision tracking remains authoritative.
    pub changed_nodes: Vec<NodeId>,
    pub topology_changed: bool,
    /// Explicit proof that all affected annotations were updated. Default:
    /// conservatively invalidate all analyses after an IR mutation.
    pub preserves_properties: Option<&'static str>,
}

impl PassResult {
    pub fn unchanged() -> Self {
        Self::default()
    }
    pub fn changed() -> Self {
        Self {
            changed: true,
            diagnostics: Vec::new(),
            ..Self::default()
        }
    }
    pub fn diagnostic(mut self, code: &'static str, message: impl Into<String>) -> Self {
        self.diagnostics.push(Diagnostic {
            code,
            message: message.into(),
        });
        self
    }
}

#[derive(Debug, Error)]
pub enum OptimizerError {
    #[error("optimizer pass `{pass}` failed: {message}")]
    Pass { pass: String, message: String },
    #[error(
        "optimizer did not converge after {iterations} iterations; last changing pass={last_pass:?}; {summary}"
    )]
    NonConvergent {
        iterations: usize,
        last_pass: Option<String>,
        summary: String,
    },
}

/// Shared state is deliberately supplied to every pass so passes can inspect
/// and update inferred properties without coupling the core IR to a domain.
#[derive(Clone, Default)]
pub struct OptimizerContext {
    annotations: PropertyAnnotations,
    placement: Option<PlacementPlan>,
    pub diagnostics: Vec<Diagnostic>,
    pub snapshots: Vec<(String, String)>,
    last_changing_pass: Option<String>,
}

impl OptimizerContext {
    /// Call before consuming analysis outside the optimizer driver too.
    pub fn synchronize(&mut self, plan: &ImageGraph) {
        if !self.annotations.is_valid_for(plan) {
            self.clear_annotations();
        }
        if self
            .placement
            .as_ref()
            .is_some_and(|p| !p.is_valid_for(plan))
        {
            self.placement = None;
        }
    }

    fn finish_change(
        &mut self,
        plan: &ImageGraph,
        before: PlanRevision,
        result: &mut PassResult,
        pass: &str,
    ) {
        result.changed = before != plan.revision();
        if result.changed {
            self.last_changing_pass = Some(pass.to_owned());
            // A freshly inferred result already carries the new revision.
            if result.preserves_properties.is_some() {
                self.annotations.certify_preserved(plan);
            }
            self.synchronize(plan);
        }
    }

    pub fn annotations(&self) -> &PropertyAnnotations {
        &self.annotations
    }
    pub fn annotations_mut(&mut self) -> &mut PropertyAnnotations {
        self.placement = None;
        &mut self.annotations
    }
    pub fn set_annotations(&mut self, annotations: PropertyAnnotations) {
        self.annotations = annotations;
        self.placement = None;
    }
    pub fn clear_annotations(&mut self) {
        self.annotations = PropertyAnnotations::default();
        self.placement = None;
    }
    pub fn set_placement(&mut self, placement: PlacementPlan) {
        self.placement = Some(placement);
    }
    pub fn placement(&self) -> Option<&PlacementPlan> {
        self.placement.as_ref()
    }
    pub fn take_placement(&mut self) -> Option<PlacementPlan> {
        self.placement.take()
    }
}

/// Plan snapshots are optional; validation always runs after each pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OptimizerOptions {
    pub record_snapshots: bool,
}

pub trait OptimizerPass: Send + Sync {
    fn requires_properties(&self) -> bool {
        false
    }

    fn name(&self) -> &'static str;
    /// Marks the point where the normalize-layout fusion is discovered.
    fn is_fusion_discovery(&self) -> bool {
        false
    }
    /// Marks the first placement or later physical-planning pass. Earlier
    /// passes are iterated to a semantic fixed point before this boundary.
    fn is_placement_boundary(&self) -> bool {
        false
    }
    fn run(
        &self,
        plan: &mut ImageGraph,
        context: &mut OptimizerContext,
    ) -> Result<PassResult, String>;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusionCandidate {
    /// Exact input-port snapshots for the nodes participating in the match.
    pub inputs: Vec<(NodeId, Vec<NodeId>)>,
    /// Facts used by the match, including its immediate boundary inputs.
    pub properties: Vec<(NodeId, ValueProperties)>,
    /// Only these outputs may be redirected to the fused implementation.
    pub outputs: Vec<NodeId>,
    pub revision: PlanRevision,
    pub rule: &'static str,
    pub nodes: Vec<NodeId>,
    pub name: String,
    pub legal: bool,
    pub reason: String,
}

impl FusionCandidate {
    /// Capture the complete match boundary using current, immutable analysis.
    pub fn new(
        plan: &ImageGraph,
        annotations: &PropertyAnnotations,
        rule: &'static str,
        name: &str,
        nodes: Vec<NodeId>,
        outputs: Vec<NodeId>,
    ) -> Result<Self, String> {
        if !annotations.is_valid_for(plan) {
            return Err("fusion discovery requires current properties".into());
        }
        let inputs = nodes
            .iter()
            .map(|&id| {
                Ok((
                    id,
                    plan.node(id)
                        .map_err(|e| e.to_string())?
                        .inputs()
                        .iter()
                        .collect::<Vec<_>>(),
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut dependencies = nodes.clone();
        dependencies.extend(inputs.iter().flat_map(|(_, inputs)| inputs.iter().copied()));
        dependencies.sort_unstable();
        dependencies.dedup();
        let properties = dependencies
            .into_iter()
            .map(|id| {
                annotations
                    .get(id)
                    .cloned()
                    .map(|properties| (id, properties))
                    .ok_or_else(|| format!("fusion match lacks properties for %{}", id.index()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            revision: plan.revision(),
            rule,
            name: name.to_owned(),
            nodes,
            inputs,
            properties,
            outputs,
            legal: true,
            reason: String::new(),
        })
    }

    /// Structural/property preconditions are checked again immediately before apply.
    pub fn validate(
        &self,
        plan: &ImageGraph,
        annotations: &PropertyAnnotations,
    ) -> Result<(), String> {
        if self.revision != plan.revision() || !annotations.is_valid_for(plan) {
            return Err("candidate or properties belong to a stale plan revision".into());
        }
        let mut nodes = self.nodes.clone();
        nodes.sort_unstable();
        nodes.dedup();
        if nodes.is_empty()
            || nodes.len() != self.nodes.len()
            || self.outputs.is_empty()
            || self.outputs.iter().any(|id| !nodes.contains(id))
        {
            return Err(
                "fusion requires distinct matched nodes and declared outputs within the match"
                    .into(),
            );
        }
        let current = Self::new(
            plan,
            annotations,
            self.rule,
            &self.name,
            self.nodes.clone(),
            self.outputs.clone(),
        )?;
        if self.inputs != current.inputs {
            return Err("candidate input edges changed".into());
        }
        if self.properties != current.properties {
            return Err("candidate property prerequisites changed".into());
        }
        let order = plan.topological_order().map_err(|e| e.to_string())?;
        if self.nodes.iter().any(|id| !order.contains(id)) {
            return Err("candidate contains unreachable nodes".into());
        }
        {
            for &id in &self.nodes {
                if self.outputs.contains(&id) {
                    continue;
                }
                if plan.root().ok() == Some(id)
                    || order.iter().any(|consumer| {
                        !self.nodes.contains(consumer)
                            && plan
                                .node(*consumer)
                                .is_ok_and(|node| node.inputs().iter().any(|input| input == id))
                    })
                {
                    return Err(format!(
                        "shared intermediate %{} has consumers outside the fusion",
                        id.index()
                    ));
                }
            }
        }
        Ok(())
    }
}

pub(crate) fn optimize(
    plan: &mut ImageGraph,
    passes: &[Arc<dyn OptimizerPass>],
    inference: &VisionPropertyInference,
    options: OptimizerOptions,
) -> Result<OptimizerContext, OptimizerError> {
    let mut context = OptimizerContext::default();
    run_passes(plan, passes, inference, options, &mut context)?;
    Ok(context)
}
fn run_passes(
    plan: &mut ImageGraph,
    passes: &[Arc<dyn OptimizerPass>],
    inference: &VisionPropertyInference,
    options: OptimizerOptions,
    context: &mut OptimizerContext,
) -> Result<(), OptimizerError> {
    const MAX_SEMANTIC_ITERATIONS: usize = 32;
    let placement_boundary = passes
        .iter()
        .position(|p| p.is_placement_boundary())
        .unwrap_or(passes.len());
    let (semantic_passes, placement_passes) = passes.split_at(placement_boundary);

    context.synchronize(plan);
    for _ in 0..MAX_SEMANTIC_ITERATIONS {
        let mut changed = false;
        for pass in semantic_passes {
            changed |=
                run_optimizer_pass(plan, inference, pass.as_ref(), context, options)?.changed;
        }
        if !changed {
            for pass in placement_passes {
                run_optimizer_pass(plan, inference, pass.as_ref(), context, options)?;
            }
            return Ok(());
        }
    }
    Err(non_convergent(plan, context, MAX_SEMANTIC_ITERATIONS))
}

fn ensure_properties(
    plan: &ImageGraph,
    inference: &VisionPropertyInference,
    context: &mut OptimizerContext,
    pass_name: &str,
) -> Result<(), OptimizerError> {
    if !context.annotations().is_valid_for(plan) {
        let properties = plan
            .infer_properties(inference)
            .map_err(|e| OptimizerError::Pass {
                pass: pass_name.into(),
                message: e.to_string(),
            })?;
        context.set_annotations(properties);
    }
    Ok(())
}

/// Validate the write boundary before committing. Compaction is a separate pass:
/// transaction checks deliberately retain the original NodeId mapping.
fn validate_fusion_edit(
    before: &ImageGraph,
    after: &ImageGraph,
    candidate: &FusionCandidate,
) -> Result<(), String> {
    after.validate().map_err(|e| e.to_string())?;
    if before.node_id_revision != after.node_id_revision {
        return Err("fusion must defer compaction to a separate pass".into());
    }
    if !match (&before.context, &after.context) {
        (None, None) => true,
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        _ => false,
    } {
        return Err("fusion changed plan context".into());
    }
    let reachable = after.topological_order().map_err(|e| e.to_string())?;
    let original_order = before.topological_order().map_err(|e| e.to_string())?;
    for (id, original) in before.nodes() {
        if candidate.nodes.contains(&id) {
            // A shared intermediate may be read across a match boundary, but
            // must remain available with its original definition and identity.
            if !candidate.outputs.contains(&id)
                && before
                    .children(id)
                    .map_err(|e| e.to_string())?
                    .iter()
                    .any(|consumer| {
                        original_order.contains(consumer) && !candidate.nodes.contains(consumer)
                    })
            {
                if !reachable.contains(&id)
                    || !original.same_definition(after.node(id).map_err(|e| e.to_string())?)
                {
                    return Err(format!(
                        "fusion changed shared intermediate %{}",
                        id.index()
                    ));
                }
            }
            continue;
        }
        let original = before.node(id).map_err(|e| e.to_string())?;
        let edited = after.node(id).map_err(|e| e.to_string())?;
        let original_inputs = original.inputs().iter().collect::<Vec<_>>();
        let edited_inputs = edited.inputs().iter().collect::<Vec<_>>();
        // Replacing output uses is allowed; all other ports and all outside
        // payloads (including random semantic identities) remain immutable.
        if !original
            .clone()
            .with_inputs(edited_inputs.clone())
            .same_definition(edited)
            || original_inputs.len() != edited_inputs.len()
            || original_inputs
                .iter()
                .zip(&edited_inputs)
                .any(|(old, new)| old != new && !candidate.outputs.contains(old))
            || (original_order.contains(&id) && !reachable.contains(&id))
        {
            return Err(format!(
                "fusion changed undeclared boundary node %{}",
                id.index()
            ));
        }
    }
    let original_root = before.root().map_err(|e| e.to_string())?;
    if original_root != after.root().map_err(|e| e.to_string())?
        && !candidate.outputs.contains(&original_root)
    {
        return Err("fusion changed an undeclared root output".into());
    }
    Ok(())
}

fn run_fusion_rules(
    plan: &mut ImageGraph,
    inference: &VisionPropertyInference,
    context: &mut OptimizerContext,
    snapshots: &mut String,
    options: OptimizerOptions,
) -> Result<PassResult, OptimizerError> {
    let rule = NormalizeLayoutFusion;
    let mut result = PassResult::unchanged();
    const MAX_FUSION_REWRITES: usize = 1024;
    for iteration in 0..=MAX_FUSION_REWRITES {
        ensure_properties(plan, inference, context, "fusion-discovery")?;
        let mut candidates = rule
            .discover(plan, context.annotations())
            .map_err(|message| OptimizerError::Pass {
                pass: rule.name().into(),
                message,
            })?;
        candidates.sort_by(|a, b| a.nodes.cmp(&b.nodes).then_with(|| a.name.cmp(&b.name)));
        let mut committed = false;
        for candidate in candidates {
            let reject = |context: &mut OptimizerContext, code, reason: String| {
                context.diagnostics.push(Diagnostic {
                    code,
                    message: format!("{}: {} ({reason})", rule.name(), candidate.name),
                })
            };
            if candidate.revision != plan.revision() {
                reject(
                    context,
                    "fusion.stale-revision",
                    "candidate revision changed".into(),
                );
                continue;
            }
            if candidate.rule != rule.name() {
                reject(
                    context,
                    "fusion.rejected",
                    "candidate belongs to a different rule".into(),
                );
                continue;
            }
            if options.record_snapshots {
                snapshots.push_str(&format!(
                    "  FusionCandidate {} {:?} {}: {} ({})\n",
                    candidate.rule,
                    candidate.nodes,
                    candidate.name,
                    if candidate.legal { "legal" } else { "illegal" },
                    candidate.reason
                ));
            }
            reject(
                context,
                if candidate.legal {
                    "fusion.legal"
                } else {
                    "fusion.illegal"
                },
                candidate.reason.clone(),
            );
            if !candidate.legal {
                continue;
            }
            if let Err(reason) = candidate
                .validate(plan, context.annotations())
                .and_then(|()| rule.validate(plan, &candidate, context.annotations()))
            {
                reject(context, "fusion.rejected", reason);
                continue;
            }
            let mut trial = plan.clone();
            let mut trial_context = context.clone();
            let before = trial.revision();
            let mut applied = rule
                .apply(&mut trial, &candidate, &mut trial_context)
                .map_err(|message| OptimizerError::Pass {
                    pass: rule.name().into(),
                    message,
                })?;
            if let Err(reason) = validate_fusion_edit(plan, &trial, &candidate) {
                reject(context, "fusion.rejected", reason);
                continue;
            }
            if trial.revision() == before {
                reject(context, "fusion.unchanged", "rule made no IR change".into());
                continue;
            }
            if iteration == MAX_FUSION_REWRITES {
                return Err(non_convergent(plan, context, MAX_FUSION_REWRITES));
            }
            trial_context.finish_change(&trial, before, &mut applied, rule.name());
            // Semantic inference must succeed before publishing the edit too.
            ensure_properties(&trial, inference, &mut trial_context, rule.name())?;
            trial_context.diagnostics.extend(applied.diagnostics);
            *plan = trial;
            *context = trial_context;
            result.changed = true;
            committed = true;
            // No candidate survives a commit: refresh facts and rediscover all
            // competing rules against the new graph, including overlaps.
            break;
        }
        if !committed {
            return Ok(result);
        }
    }
    unreachable!()
}

fn run_optimizer_pass(
    plan: &mut ImageGraph,
    inference: &VisionPropertyInference,
    pass: &dyn OptimizerPass,
    context: &mut OptimizerContext,
    options: OptimizerOptions,
) -> Result<PassResult, OptimizerError> {
    context.synchronize(plan);
    if pass.requires_properties() {
        ensure_properties(plan, inference, context, pass.name())?;
    }
    let before = plan.revision();
    let mut result = pass.run(plan, context).map_err(|message| {
        context.synchronize(plan);
        OptimizerError::Pass {
            pass: pass.name().into(),
            message,
        }
    })?;
    context.finish_change(plan, before, &mut result, pass.name());
    let mut fusion_snapshot = String::new();
    if pass.is_fusion_discovery() {
        let applied = run_fusion_rules(plan, inference, context, &mut fusion_snapshot, options)?;
        result.changed |= applied.changed;
    }
    plan.validate().map_err(|error| OptimizerError::Pass {
        pass: pass.name().into(),
        message: error.to_string(),
    })?;
    context
        .diagnostics
        .extend(result.diagnostics.iter().cloned());
    if options.record_snapshots {
        let mut snapshot = plan.explain().map_err(|error| OptimizerError::Pass {
            pass: pass.name().into(),
            message: error.to_string(),
        })?;
        snapshot.push_str(&fusion_snapshot);
        for diagnostic in &context.diagnostics {
            snapshot.push_str(&format!(
                "  Diagnostic {}: {}\n",
                diagnostic.code, diagnostic.message
            ));
        }
        context.snapshots.push((pass.name().to_string(), snapshot));
    }
    Ok(result)
}

fn non_convergent(
    plan: &ImageGraph,
    context: &OptimizerContext,
    iterations: usize,
) -> OptimizerError {
    OptimizerError::NonConvergent {
        iterations,
        last_pass: context.last_changing_pass.clone(),
        summary: format!(
            "revision={:?}, nodes={}, root={:?}",
            plan.revision(),
            plan.nodes().len(),
            plan.root().ok()
        ),
    }
}
