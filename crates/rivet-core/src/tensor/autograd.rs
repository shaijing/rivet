//! Attach history at the logical tensor boundary, leaving storage immutable.
use super::{Tensor, Tensor_, TensorId};
use crate::autograd::graph::{
    Inputs, Node, NodeKind, ProductOp, SavedLayout, SavedTensor, VjpRule,
};
use crate::autograd::mode::Layer;
use crate::autograd::{AutogradError, AutogradErrorKind, TapeFragment, is_grad_enabled};
use crate::{DType, Error, Result};
use std::sync::{Arc, Mutex, MutexGuard};

impl Tensor {
    fn grad_error(&self, kind: AutogradErrorKind, op: &'static str, reason: &'static str) -> Error {
        Error::Autograd(AutogradError {
            kind,
            op,
            dtype: self.dtype(),
            reason: reason.into(),
        })
    }

    fn alias_with_history(&self, kind: Option<NodeKind>) -> Self {
        let id = TensorId::new();
        Self(Arc::new(Tensor_ {
            id,
            storage: Arc::clone(&self.0.storage),
            layout: self.layout().clone(),
            dtype: self.dtype(),
            device: self.device().clone(),
            history: kind.map(|kind| Arc::new(Node::new(id, kind))),
        }))
    }

    /// Return a leaf sharing this value's storage. Keep the returned handle.
    /// Calling this on an existing leaf preserves its identity and gradient.
    /// Call [`Self::detach`] first to start a new graph from an operation result.
    pub fn require_grad(&self) -> Result<Self> {
        if self.is_leaf() {
            return Ok(self.clone());
        }
        let invalid =
            |reason| self.grad_error(AutogradErrorKind::InvalidLeaf, "require_grad", reason);
        if self.requires_grad() {
            return Err(invalid(
                "detach the non-leaf tensor before starting a new graph",
            ));
        }
        self.validate_leaf("require_grad")?;
        Ok(self.alias_with_history(Some(NodeKind::Leaf {
            slot: Some(Mutex::new(None)),
        })))
    }

    fn validate_leaf(&self, op: &'static str) -> Result<()> {
        let invalid = |reason| self.grad_error(AutogradErrorKind::InvalidLeaf, op, reason);
        if !matches!(self.dtype(), DType::F32 | DType::F64) {
            return Err(invalid("gradient tracking requires float32 or float64"));
        }
        if !self.0.storage.can_transfer_exclusively() {
            return Err(invalid("gradient tracking requires Rivet-owned storage"));
        }
        Ok(())
    }

    pub(crate) fn temporary_leaf(&self, op: &'static str, layer: Layer) -> Result<Self> {
        self.validate_leaf(op)?;
        let outer = Node::project(&self.0.history, &layer.outer);
        let node = Arc::new(Node {
            id: TensorId::new(),
            extras: Default::default(),
            kind: NodeKind::Leaf { slot: None },
            layer,
            outer,
        });
        Ok(self.with_history(Some(node)))
    }

    // Reuse the node's identity so a saved value joins the correct outer
    // edges. This never mutates the original handle or backing allocation.
    pub(crate) fn with_history(&self, history: Option<Arc<Node>>) -> Self {
        Self(Arc::new(Tensor_ {
            id: history.as_ref().map_or_else(TensorId::new, |n| n.id),
            storage: Arc::clone(&self.0.storage),
            layout: self.layout().clone(),
            dtype: self.dtype(),
            device: self.device().clone(),
            history,
        }))
    }

    pub(crate) fn history(&self) -> Option<&Arc<Node>> {
        self.0.history.as_ref()
    }

    // Selection offsets are relative to a dense logical input, even when the
    // outer cotangent is a broadcast, transpose or contiguous subview.
    pub(crate) fn read_selection(&self, positions: &crate::Layout) -> Result<Self> {
        let dense = self.contiguous()?;
        let layout = crate::Layout::new(
            positions.shape().clone(),
            positions.stride().to_vec(),
            dense.layout().start_offset() + positions.start_offset(),
        )?;
        dense
            .with_shared_storage(layout)?
            .record_selection(&dense, |_| Ok((positions.clone(), Vec::new())))
    }

    pub(crate) fn from_saved(saved: &SavedTensor) -> Result<Self> {
        if let SavedLayout::Constant(value) = &saved.layout {
            return Ok(value.clone());
        }
        Self::from_parts_checked(
            Arc::clone(&saved.storage),
            saved.layout.clone(),
            saved.storage.dtype(),
            saved.storage.device(),
        )
    }

    /// Accumulate this scalar's derivatives into reachable leaf slots.
    /// Success consumes the output record. For explicit reuse, see
    /// [crate::autograd::backward_retain]. Failure leaves it available.
    pub fn backward(&self) -> Result<()> {
        crate::autograd::backward(self, None)
    }

    /// Accumulate a vector-Jacobian product. The seed must have the same
    /// shape, dtype and device as this output. Its history is ignored.
    /// Only a successful commit consumes this output record.
    pub fn backward_with(&self, seed: &Self) -> Result<()> {
        crate::autograd::backward(self, Some(seed))
    }

    /// Whether this value carries history, independent of the recording mode.
    pub fn requires_grad(&self) -> bool {
        self.0.history.is_some()
    }

    /// Whether this value is tracked and has no producing operation.
    pub fn is_leaf(&self) -> bool {
        matches!(
            self.0.history.as_deref(),
            Some(Node {
                kind: NodeKind::Leaf { .. },
                ..
            })
        )
    }

    /// Share the storage and layout with a new, history-free logical tensor.
    #[must_use]
    pub fn detach(&self) -> Self {
        if let Some(node) = self.history() {
            node.layer.mark_opaque();
        }
        self.alias_with_history(None)
    }

    fn grad_slot(&self, op: &'static str) -> Result<Option<MutexGuard<'_, Option<Self>>>> {
        let Some(slot) = self.history().and_then(|n| n.retained()) else {
            return Ok(None);
        };
        slot.lock().map(Some).map_err(|_| {
            self.grad_error(
                AutogradErrorKind::LockPoisoned,
                op,
                "leaf gradient lock was poisoned",
            )
        })
    }

    /// Read an immutable snapshot of a leaf or retained gradient, if one has accumulated.
    pub fn grad(&self) -> Result<Option<Self>> {
        Ok(self.grad_slot("grad")?.and_then(|slot| slot.clone()))
    }

    /// Clear this leaf's gradient. Previously returned snapshots remain valid.
    /// Values without a gradient slot are unchanged.
    pub fn zero_grad(&self) -> Result<()> {
        if let Some(mut slot) = self.grad_slot("zero_grad")? {
            *slot = None;
        }
        Ok(())
    }

    pub(crate) fn save_value(&self, op: &'static str) -> Result<Arc<SavedTensor>> {
        self.snapshot(op, || SavedLayout::Owned(self.layout().clone()))
    }

    pub(crate) fn save_product_operand(
        &self,
        op: &'static str,
        other: Option<&Arc<SavedTensor>>,
    ) -> Result<Arc<SavedTensor>> {
        self.snapshot(op, || {
            if !self.requires_grad() {
                SavedLayout::Constant(self.clone())
            } else if let Some(other) = other
                && self.layout() == &*other.layout
            {
                SavedLayout::SameAs(other.clone())
            } else {
                SavedLayout::Owned(self.layout().clone())
            }
        })
    }

    fn snapshot(
        &self,
        op: &'static str,
        layout: impl FnOnce() -> SavedLayout,
    ) -> Result<Arc<SavedTensor>> {
        if !self.0.storage.can_transfer_exclusively() {
            return Err(self.grad_error(
                AutogradErrorKind::BackwardUnsupported,
                op,
                "saving a value for backward requires Rivet-owned storage",
            ));
        }
        Ok(Arc::new(SavedTensor {
            storage: Arc::clone(&self.0.storage),
            layout: layout(),
        }))
    }

    #[inline]
    #[track_caller]
    pub(crate) fn record<const N: usize>(
        self,
        inputs: [&Self; N],
        rule: impl FnOnce() -> Result<VjpRule>,
    ) -> Result<Self> {
        self.record_with_output(inputs, |_| rule())
    }

    #[inline]
    #[track_caller]
    pub(crate) fn record_with_output<const N: usize>(
        self,
        inputs: [&Self; N],
        rule: impl FnOnce(&Self) -> Result<VjpRule>,
    ) -> Result<Self> {
        self.record_inputs(inputs.into_iter().map(Some), rule)
    }

    #[inline]
    #[track_caller]
    pub(crate) fn record_optional<const N: usize>(
        self,
        inputs: [Option<&Self>; N],
        rule: impl FnOnce() -> Result<VjpRule>,
    ) -> Result<Self> {
        self.record_inputs(inputs.into_iter(), |_| rule())
    }

    #[inline]
    #[track_caller]
    pub(crate) fn record_inputs<'a>(
        mut self,
        inputs: impl ExactSizeIterator<Item = Option<&'a Self>> + Clone,
        rule: impl FnOnce(&Self) -> Result<VjpRule>,
    ) -> Result<Self> {
        if !inputs.clone().flatten().any(|t| t.requires_grad()) {
            return Ok(self);
        }
        let projected = crate::autograd::checkpoint::check_capture(inputs.clone().flatten())?;
        if !is_grad_enabled() {
            for node in inputs.flatten().filter_map(|t| t.history()) {
                node.layer.mark_opaque();
            }
            return Ok(self);
        }
        let trace = if crate::autograd::debug::enabled() {
            Some(crate::autograd::debug::capture(
                &self,
                inputs.clone().flatten(),
            ))
        } else {
            None
        };
        // Independent temporary graphs cannot be combined as if one were
        // the parent of the other. Persistent values may be captured freely.
        let mut active = Layer::default();
        for node in inputs.clone().flatten().filter_map(|t| t.history()) {
            let layer = &node.layer;
            if active.contains(layer) {
                continue;
            }
            if !layer.contains(&active) {
                return Err(crate::autograd::higher_order("record", self.dtype()));
            }
            active = layer.clone();
        }
        if active.closed() {
            return Err(crate::autograd::higher_order("record", self.dtype()));
        }
        let mut rule = rule(&self)?;
        if active.tracing_tangents() {
            rule = VjpRule::Linearized(Arc::new((rule, self.shape().clone(), self.dtype())));
        }
        let kind = NodeKind::Op {
            inputs: Inputs::new(inputs.map(|t| t.and_then(|x| x.0.history.clone()))),
            rule,
        };
        // Fresh backend outputs already have a unique id and handle. A future
        // identity shortcut may return an alias and must leave the source alone.
        if let Some(result) = Arc::get_mut(&mut self.0) {
            result.history = Some(Arc::new(Node::in_layer(result.id, kind, active)));
        } else {
            self = self.alias_with_history(Some(kind));
        }
        if let Some(trace) = trace {
            self.history().expect("recorded result").attach_trace(trace);
        }
        if projected {
            crate::autograd::checkpoint::record_projection(self.id());
        }
        Ok(self)
    }

    #[track_caller]
    pub(crate) fn record_add(self, lhs: &Self, rhs: &Self) -> Result<Self> {
        self.record([lhs, rhs], || Ok(VjpRule::Direct(TapeFragment::Add)))
    }

    pub(super) fn record_mul(self, lhs: &Self, rhs: &Self) -> Result<Self> {
        self.record([lhs, rhs], || {
            let step = TapeFragment::product(
                [lhs.requires_grad(), rhs.requires_grad()],
                Arc::ptr_eq(&lhs.0, &rhs.0),
                |i, other| [lhs, rhs][i].save_product_operand("mul", other),
            )?;
            Ok(VjpRule::Direct(step))
        })
    }

    pub(super) fn record_product(self, lhs: &Self, rhs: &Self, op: ProductOp) -> Result<Self> {
        self.record([lhs, rhs], || {
            // A repeated operand has two edges but only needs one snapshot.
            let saved_lhs = rhs
                .requires_grad()
                .then(|| lhs.save_product_operand(op.name(), None))
                .transpose()?;
            let saved_rhs = if Arc::ptr_eq(&lhs.0, &rhs.0) {
                saved_lhs.clone()
            } else {
                lhs.requires_grad()
                    .then(|| rhs.save_product_operand(op.name(), saved_lhs.as_ref()))
                    .transpose()?
            };
            Ok(VjpRule::Product {
                lhs: saved_lhs,
                rhs: saved_rhs,
                op,
            })
        })
    }

    pub(crate) fn record_sum_all(self, input: &Self) -> Result<Self> {
        self.record([input], || {
            Ok(VjpRule::Direct(TapeFragment::SumAll {
                input: input.shape().clone(),
            }))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, Shape};
    use std::thread;

    const CPU: Device = Device::Cpu;

    fn node(t: &Tensor) -> &Arc<Node> {
        let history = t.0.history.as_ref().expect("tracked value");
        assert_eq!(history.id, t.id());
        history
    }

    #[test]
    fn leaves_share_only_the_value_with_their_source() -> Result<()> {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Tensor>();
        for dtype in [DType::F32, DType::F64] {
            let source = Tensor::ones([3, 4], dtype, &CPU)?;
            let view = source.narrow(1, 1, 2)?;
            let x = view.require_grad()?;
            let y = view.require_grad()?;
            assert!(!view.requires_grad() && !view.is_leaf());
            assert!(x.requires_grad() && x.is_leaf());
            assert_eq!(x.layout(), view.layout());
            assert_ne!(view.id(), source.id());
            assert_ne!(x.id(), view.id());
            assert_ne!(x.id(), y.id());
            assert!(x.same_storage(&source) && x.same_storage(&y));
            assert_eq!(x.id(), x.clone().require_grad()?.id());

            let out = x.add(&y)?;
            assert!(out.requires_grad() && !out.is_leaf());
            assert!(matches!(
                out.require_grad(),
                Err(Error::Autograd(AutogradError {
                    kind: AutogradErrorKind::InvalidLeaf,
                    ..
                }))
            ));
            let stopped = out.detach();
            assert!(out.requires_grad() && !stopped.requires_grad());
            assert_ne!(out.id(), stopped.id());
            assert!(stopped.same_storage(&out));
            assert!(stopped.require_grad()?.is_leaf());
            for t in [&view, &x, &out, &stopped] {
                t.zero_grad()?;
                assert!(t.grad()?.is_none());
            }
        }
        for dtype in [DType::F16, DType::BF16, DType::U8, DType::I64] {
            assert!(matches!(
                Tensor::ones([1], dtype, &CPU)?.require_grad(),
                Err(Error::Autograd(AutogradError { kind: AutogradErrorKind::InvalidLeaf, dtype: actual, .. })) if actual == dtype
            ));
        }
        Ok(())
    }

    #[test]
    fn old_gradient_snapshots_outlive_slot_replacement_and_clear() -> Result<()> {
        let x = Tensor::full(2f32, (), &CPU)?.require_grad()?;
        // Seed the slot directly until the reverse executor commits gradients.
        *x.grad_slot("test")?.expect("leaf slot") = Some(x.square()?.detach());
        let snapshot = x.clone().grad()?.expect("populated");
        assert!(!snapshot.requires_grad());
        *x.grad_slot("test")?.expect("leaf slot") = Some(Tensor::full(8f32, (), &CPU)?);
        assert_eq!(x.grad()?.expect("populated").to_scalar::<f32>()?, 8.);
        x.clone().zero_grad()?;
        assert!(x.grad()?.is_none());
        assert_eq!(snapshot.to_scalar::<f32>()?, 4.);
        Ok(())
    }

    #[test]
    fn poisoned_leaf_reports_structured_errors() -> Result<()> {
        let x = Tensor::full(2f32, (), &CPU)?.require_grad()?;
        let alias = x.clone();
        assert!(
            thread::spawn(move || {
                let _slot = alias.grad_slot("test").expect("lock").expect("leaf");
                panic!("simulate interrupted commit");
            })
            .join()
            .is_err()
        );
        for (op, error) in [
            ("grad", x.grad().unwrap_err()),
            ("zero_grad", x.zero_grad().unwrap_err()),
        ] {
            assert!(matches!(error, Error::Autograd(AutogradError {
                kind: AutogradErrorKind::LockPoisoned, op: failed, dtype: DType::F32, ..
            }) if failed == op));
        }
        Ok(())
    }

    #[test]
    fn add_and_sum_keep_edges_and_shape_without_data() -> Result<()> {
        let x = Tensor::ones([1, 2], DType::F64, &CPU)?.require_grad()?;
        let y = x.add(&x)?;
        let z = y.sum_all()?;
        let inputs = match &node(&y).kind {
            NodeKind::Op {
                inputs,
                rule: VjpRule::Direct(TapeFragment::Add),
            } => inputs,
            _ => panic!("expected add"),
        };
        assert_eq!(inputs.len(), 2);
        for edge in inputs {
            assert!(Arc::ptr_eq(edge.as_ref().expect("parent"), node(&x)));
        }
        match &node(&z).kind {
            NodeKind::Op {
                inputs,
                rule: VjpRule::Direct(TapeFragment::SumAll { input }),
            } => {
                assert_eq!(inputs.len(), 1);
                assert!(Arc::ptr_eq(inputs[0].as_ref().expect("parent"), node(&y)));
                assert_eq!(input, &Shape::from([1, 2]));
            }
            _ => panic!("expected sum_all"),
        }
        let x_data = x.weak_storage();
        let y_data = y.weak_storage();
        drop((x, y));
        assert!(x_data.upgrade().is_none() && y_data.upgrade().is_none());
        drop(z);
        Ok(())
    }

    #[test]
    fn multiply_saves_only_needed_values_across_forks() -> Result<()> {
        let x = Tensor::ones([2, 2], DType::F32, &CPU)?.require_grad()?;
        let k = Tensor::ones([2, 3], DType::F32, &CPU)?.narrow(1, 1, 2)?;
        let product = x.mul(&k)?;
        match &node(&product).kind {
            NodeKind::Op {
                inputs,
                rule:
                    VjpRule::Direct(TapeFragment::Product {
                        lhs: None,
                        rhs: Some(saved),
                    }),
            } => {
                assert!(inputs[0].is_some() && inputs[1].is_none());
                assert_eq!(&*saved.layout, k.layout());
                assert!(Arc::ptr_eq(&saved.storage, &k.0.storage));
            }
            _ => panic!("expected only rhs saved"),
        }
        let reverse = k.mul(&x)?;
        assert!(matches!(
            node(&reverse).kind,
            NodeKind::Op {
                rule: VjpRule::Direct(TapeFragment::Product {
                    lhs: Some(_),
                    rhs: None
                }),
                ..
            }
        ));
        drop(reverse);
        let data = k.weak_storage();
        let unsaved = x.weak_storage();
        let a = product.sum_all()?;
        let b = product.add(&product)?;
        drop((x, k, product));
        assert!(unsaved.upgrade().is_none());
        drop(a);
        assert!(data.upgrade().is_some());
        drop(b);
        assert!(data.upgrade().is_none());
        Ok(())
    }

    #[test]
    fn square_keeps_two_edges_and_one_value_but_views_remain_distinct() -> Result<()> {
        let source = Tensor::ones([2, 2], DType::F32, &CPU)?;
        let x = source.require_grad()?;
        let y = source.t()?.require_grad()?;
        for (out, same) in [(x.square()?, true), (x.mul(&y)?, false)] {
            let NodeKind::Op {
                inputs,
                rule:
                    VjpRule::Direct(TapeFragment::Product {
                        lhs: Some(a),
                        rhs: Some(b),
                    }),
            } = &node(&out).kind
            else {
                panic!("expected both input positions");
            };
            assert_eq!(inputs.len(), 2);
            let left = inputs[0].as_ref().expect("left operand");
            let right = inputs[1].as_ref().expect("right operand");
            assert_eq!(Arc::ptr_eq(left, right), same);
            assert_eq!(Arc::ptr_eq(a, b), same);
            assert!(Arc::ptr_eq(&a.storage, &b.storage));
            assert_eq!(*a.layout == *b.layout, same);
        }
        Ok(())
    }

    #[test]
    fn fixed_edges_and_dynamic_edges_preserve_positions() -> Result<()> {
        let x = Tensor::ones([2, 2], DType::F32, &CPU)?.require_grad()?;
        let k = Tensor::ones([2, 2], DType::F32, &CPU)?;
        let unary = x.sin()?;
        let binary = k.add(&x)?;
        let many = Tensor::cat(&[&x, &k, &x, &k], 0)?;
        let edges = |tensor: &Tensor| match &node(tensor).kind {
            NodeKind::Op { inputs, .. } => inputs
                .iter()
                .map(|p| p.as_ref().map(|n| n.id))
                .collect::<Vec<_>>(),
            _ => panic!("expected operation"),
        };
        assert_eq!(edges(&unary), [Some(x.id())]);
        assert_eq!(edges(&binary), [None, Some(x.id())]);
        assert_eq!(edges(&many), [Some(x.id()), None, Some(x.id()), None]);
        assert!(matches!(
            &node(&unary).kind,
            NodeKind::Op {
                inputs: Inputs::One(_),
                ..
            }
        ));
        assert!(matches!(
            &node(&binary).kind,
            NodeKind::Op {
                inputs: Inputs::Two(_),
                ..
            }
        ));
        assert!(matches!(
            &node(&many).kind,
            NodeKind::Op {
                inputs: Inputs::Many(_),
                ..
            }
        ));
        many.sum_all()?.backward()?;
        assert_eq!(x.grad()?.unwrap().to_vec::<f32>()?, [2.; 4]);
        Ok(())
    }

    #[test]
    fn product_snapshot_shares_only_identical_layouts_and_frozen_constants() -> Result<()> {
        let x = Tensor::arange(1f64, 5., &CPU)?
            .reshape([2, 2])?
            .require_grad()?;
        let y = Tensor::full(3f64, [2, 2], &CPU)?.require_grad()?;
        let product = x.mul(&y)?;
        let NodeKind::Op {
            rule:
                VjpRule::Direct(TapeFragment::Product {
                    lhs: Some(lhs),
                    rhs: Some(rhs),
                    ..
                }),
            ..
        } = &node(&product).kind
        else {
            panic!("expected two saved values");
        };
        assert!(std::ptr::eq(&*lhs.layout, &*rhs.layout));
        assert!(!Arc::ptr_eq(&lhs.storage, &rhs.storage));
        product.sum_all()?.backward()?;
        assert_eq!(x.grad()?.unwrap().to_vec::<f64>()?, [3.; 4]);
        assert_eq!(y.grad()?.unwrap().to_vec::<f64>()?, [1., 2., 3., 4.]);

        let constant = Tensor::arange(0f64, 4., &CPU)?.reshape([2, 2])?.t()?;
        let shared = x.mul(&constant)?;
        let NodeKind::Op {
            rule:
                VjpRule::Direct(TapeFragment::Product {
                    rhs: Some(snapshot),
                    ..
                }),
            ..
        } = &node(&shared).kind
        else {
            panic!("expected saved constant");
        };
        assert!(std::ptr::eq(&*snapshot.layout, constant.layout()));
        assert!(!Tensor::from_saved(snapshot)?.requires_grad());
        let constant = constant
            .try_into_exclusive()
            .expect_err("snapshot prevents exclusive access");
        thread::scope(|s| {
            s.spawn(move || drop(shared));
        });
        assert!(constant.try_into_exclusive().is_ok());
        Ok(())
    }

    #[test]
    fn saved_output_cannot_retain_its_own_node() -> Result<()> {
        let x = Tensor::full(2f64, (), &CPU)?.require_grad()?;
        let y = x.square()?;
        let saved = y.save_value("test")?;
        let history = Arc::downgrade(node(&y));
        let data = y.weak_storage();
        drop(y);
        assert!(history.upgrade().is_none());
        assert!(data.upgrade().is_some());
        drop(saved);
        assert!(data.upgrade().is_none());
        Ok(())
    }

    #[test]
    fn deep_shared_graph_has_bounded_debug_and_stack_usage() -> Result<()> {
        let mut x = Tensor::full(1f32, (), &CPU)?.require_grad()?;
        let first = Arc::downgrade(node(&x));
        for _ in 0..50_000 {
            x = x.add(&x)?;
        }
        let summary = format!("{:?}", node(&x));
        assert!(summary.len() < 150 && summary.contains("add"));
        assert!(first.upgrade().is_some());
        let other = x.sum_all()?;
        thread::scope(|scope| {
            scope.spawn(move || drop(other));
            scope.spawn(move || drop(x));
        });
        assert!(first.upgrade().is_none());
        Ok(())
    }
}
