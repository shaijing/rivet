//! A selection maps logical output positions to logical input positions.
//! Both the primal storage and the index arrays can be released after recording.
use crate::autograd::{VjpRule, no_grad};
use crate::{DType, Error, Layout, Result, Shape, Storage, Tensor, WithDType};
use std::sync::Arc;

// A logical index is always strictly less than the element count.
const SHADOWED: usize = usize::MAX;

#[derive(Clone, Debug)]
pub(crate) struct AdvancedRule {
    map: Arc<Map>,
    action: Action,
}

#[derive(Debug)]
struct Map {
    target: Shape,
    selected: Shape,
    positions: Positions,
}

#[derive(Debug)]
enum Positions {
    Indices(Box<[usize]>),
    Slice(Layout),
}

#[derive(Clone, Copy, Debug)]
enum Action {
    Gather,
    Scatter,
    Clear,
    Update { add: bool },
}

impl Tensor {
    pub(crate) fn record_advanced_read(
        self,
        input: &Self,
        offsets: impl FnOnce() -> Result<Vec<usize>>,
    ) -> Result<Self> {
        self.record_with_output([input], |output| {
            Ok(AdvancedRule::rule(
                input,
                output,
                Positions::Indices(offsets()?.into_boxed_slice()),
                Action::Scatter,
            ))
        })
    }

    pub(crate) fn record_advanced_slice(
        self,
        target: &Self,
        source: &Self,
        layout: Layout,
    ) -> Result<Self> {
        self.record([target, source], || {
            Ok(AdvancedRule::rule(
                target,
                source,
                Positions::Slice(layout),
                Action::Update { add: false },
            ))
        })
    }

    pub(crate) fn record_advanced_update(
        self,
        target: &Self,
        source: &Self,
        add: bool,
        offsets: impl Iterator<Item = Result<usize>>,
    ) -> Result<Self> {
        self.record([target, source], || {
            if add && !source.requires_grad() {
                return Ok(VjpRule::Add);
            }
            let mut indices = offsets.collect::<Result<Vec<_>>>()?;
            if !add && source.requires_grad() && indices.len() > 1 {
                // Reverse logical order selects the last writer. A bitset
                // needs one bit per destination and lives only during recording.
                let size = target.elem_count().div_ceil(64);
                let mut seen = Vec::new();
                seen.try_reserve_exact(size)
                    .map_err(|_| Error::AllocationFailed {
                        bytes: size * size_of::<u64>(),
                        alignment: align_of::<u64>(),
                    })?;
                seen.resize(size, 0u64);
                for pos in indices.iter_mut().rev() {
                    let word = &mut seen[*pos / 64];
                    let bit = 1u64 << (*pos % 64);
                    if *word & bit != 0 {
                        *pos = SHADOWED;
                    }
                    *word |= bit;
                }
            }
            Ok(AdvancedRule::rule(
                target,
                source,
                Positions::Indices(indices.into_boxed_slice()),
                Action::Update { add },
            ))
        })
    }
}

impl AdvancedRule {
    fn rule(target: &Tensor, selected: &Tensor, positions: Positions, action: Action) -> VjpRule {
        VjpRule::Advanced(Self {
            map: Arc::new(Map {
                target: target.shape().clone(),
                selected: selected.shape().clone(),
                positions,
            }),
            action,
        })
    }

    pub(in crate::autograd) fn push(
        &self,
        position: usize,
        d: &Tensor,
        _shape: &Shape,
    ) -> Result<Tensor> {
        self.transform(position, d, true)
    }

    pub(crate) fn apply(&self, position: usize, grad: &Tensor) -> Result<Tensor> {
        self.transform(position, grad, false)
    }

    // The saved action describes the pullback. Its transpose uses the
    // identical offsets, including the list of shadowed source positions.
    fn transform(&self, position: usize, grad: &Tensor, forward: bool) -> Result<Tensor> {
        let action = match (self.action, position) {
            (Action::Update { add: true }, 0) => return Ok(grad.clone()),
            (Action::Update { add: false }, 0) => Action::Clear,
            (Action::Update { .. }, _) => Action::Gather,
            (action, _) => action,
        };
        let action = if forward { action.transpose() } else { action };
        let output = match grad.dtype() {
            DType::F32 => self.map.typed::<f32>(action, grad)?,
            DType::F64 => self.map.typed::<f64>(action, grad)?,
            dtype => {
                return Err(Error::UnsupportedDTypeForOp {
                    op: "advanced_backward",
                    dtype,
                });
            }
        };
        output.record([grad], || {
            Ok(VjpRule::Advanced(Self {
                map: self.map.clone(),
                action: action.transpose(),
            }))
        })
    }
}

impl Action {
    fn transpose(self) -> Self {
        match self {
            Self::Gather => Self::Scatter,
            Self::Scatter => Self::Gather,
            Self::Clear => Self::Clear,
            Self::Update { .. } => unreachable!("updates resolve to one map per input"),
        }
    }
}

impl Map {
    fn typed<T: WithDType + Default + std::ops::AddAssign>(
        &self,
        action: Action,
        grad: &Tensor,
    ) -> Result<Tensor> {
        match &self.positions {
            Positions::Indices(offsets) => self.run::<T>(action, grad, offsets.iter().copied()),
            Positions::Slice(layout) => self.run::<T>(action, grad, layout.strided_index()),
        }
    }

    fn run<T: WithDType + Default + std::ops::AddAssign>(
        &self,
        action: Action,
        grad: &Tensor,
        offsets: impl ExactSizeIterator<Item = usize>,
    ) -> Result<Tensor> {
        if matches!(action, Action::Gather) {
            return grad.with_cpu_storage_inner(|data, layout| {
                let data = T::cpu_storage_ref_as_slice(data)?;
                let dense = layout.is_contiguous();
                Tensor::from_exact_iter(
                    offsets.map(|mut logical| {
                        if logical == SHADOWED {
                            return T::default();
                        }
                        let mut physical = layout.start_offset();
                        if dense {
                            physical += logical;
                        } else {
                            // Convert only the requested positions, avoiding a
                            // dense copy of a potentially much larger strided seed.
                            for (&dim, &stride) in layout.dims().iter().zip(layout.stride()).rev() {
                                physical += logical % dim * stride;
                                logical /= dim;
                            }
                        }
                        data[physical]
                    }),
                    &self.selected,
                    grad.device(),
                )
            });
        }
        let clear = matches!(action, Action::Clear);
        let buffer = if clear {
            no_grad(|| grad.force_contiguous())?
        } else {
            Tensor::zeros(&self.target, grad.dtype(), grad.device())?
        };
        let mut output = buffer
            .try_into_exclusive()
            .map_err(|_| Error::StorageAliasConflict {
                op: "advanced_backward",
            })?;
        let Storage::Cpu(storage) = &mut output.storage;
        let dst = T::cpu_storage_as_mut_slice(storage)?;
        if clear {
            for offset in offsets {
                if offset != SHADOWED {
                    dst[offset] = T::default();
                }
            }
        } else {
            grad.with_cpu_storage_inner(|data, layout| {
                let data = T::cpu_storage_ref_as_slice(data)?;
                for (offset, index) in offsets.zip(layout.strided_index()) {
                    if offset != SHADOWED {
                        dst[offset] += data[index];
                    }
                }
                Ok(())
            })?;
        }
        Ok(output.into_tensor())
    }
}

impl AdvancedRule {
    pub(in crate::autograd) fn inspection(&self) -> (&'static str, usize) {
        let op = match self.action {
            Action::Gather => "advanced_gather",
            Action::Scatter => "advanced_index",
            Action::Clear => "clear_selection",
            Action::Update { add: true } => "scatter_nd_add",
            Action::Update { add: false } => {
                if matches!(self.map.positions, Positions::Slice(_)) {
                    "slice_assign"
                } else {
                    "indexed_assign"
                }
            }
        };
        let bytes = match &self.map.positions {
            Positions::Indices(v) => std::mem::size_of_val(v.as_ref()),
            Positions::Slice(_) => 0,
        };
        (op, bytes)
    }
}
