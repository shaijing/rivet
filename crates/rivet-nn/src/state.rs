use std::collections::BTreeMap;

use rivet_core::{Error, Tensor};

use crate::{
    AdaptiveAvgPool2d, AdaptiveMaxPool2d, AvgPool2d, Conv1d, Conv2d, ConvTranspose1d,
    ConvTranspose2d, Dropout, Embedding, LayerNorm, Linear, MaxPool2d, ModuleT,
};

/// Named tensors in deterministic name order.
pub type StateDict = BTreeMap<String, Tensor>;

/// Keys present on only one side of a state load.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct IncompatibleKeys {
    pub missing_keys: Vec<String>,
    pub unexpected_keys: Vec<String>,
}

#[derive(Debug, thiserror::Error)]
pub enum LoadStateError {
    #[error("state keys differ: {0:?}")]
    Keys(IncompatibleKeys),
    #[error("state tensor {0:?} has a different shape or dtype")]
    TensorMismatch(String),
    #[error(transparent)]
    Tensor(#[from] Error),
}

/// State and training mode for a layer or a tree of layers.
pub trait StatefulModule: ModuleT {
    fn training(&self) -> bool;
    fn train(&mut self, training: bool);

    fn eval(&mut self) {
        self.train(false);
    }

    fn named_parameters(&self) -> StateDict;
    fn named_buffers(&self) -> StateDict {
        StateDict::new()
    }

    fn state_dict(&self) -> StateDict {
        self.named_parameters()
            .into_iter()
            .chain(self.named_buffers())
            .map(|(name, tensor)| (name, tensor.detach()))
            .collect()
    }

    /// Replace matching slots with detached copies on the destination device.
    /// Shapes, dtypes and strict key matching are validated before any replacement.
    /// Trainable destinations become new leaves, so callers should fetch parameters
    /// again after loading. Training mode is unaffected.
    fn load_state_dict(
        &mut self,
        state: &StateDict,
        strict: bool,
    ) -> std::result::Result<IncompatibleKeys, LoadStateError> {
        let current: StateDict = self
            .named_parameters()
            .into_iter()
            .chain(self.named_buffers())
            .collect();
        let keys = IncompatibleKeys {
            missing_keys: current
                .keys()
                .filter(|key| !state.contains_key(*key))
                .cloned()
                .collect(),
            unexpected_keys: state
                .keys()
                .filter(|key| !current.contains_key(*key))
                .cloned()
                .collect(),
        };
        if strict && (!keys.missing_keys.is_empty() || !keys.unexpected_keys.is_empty()) {
            return Err(LoadStateError::Keys(keys));
        }
        let mut replacements = StateDict::new();
        for (name, dst) in current {
            if let Some(src) = state.get(&name) {
                if src.shape() != dst.shape() || src.dtype() != dst.dtype() {
                    return Err(LoadStateError::TensorMismatch(name));
                }
                let value = src.detach().copy_to(dst.device())?;
                let value = if dst.requires_grad() {
                    value.require_grad()?
                } else {
                    value
                };
                replacements.insert(name, value);
            }
        }
        self.apply_state(replacements);
        Ok(keys)
    }

    /// Install already validated replacements. Implementors must update the same
    /// slots they expose in `named_parameters` and `named_buffers`.
    #[doc(hidden)]
    fn apply_state(&mut self, state: StateDict);
}

macro_rules! layer_state {
    ($layer:ty, [$($required:ident),*], [$($optional:ident),*]) => {
        impl StatefulModule for $layer {
            fn training(&self) -> bool { self.training }

            fn train(&mut self, training: bool) { self.training = training; }

            #[allow(unused_mut)]
            fn named_parameters(&self) -> StateDict {
                let mut values = StateDict::new();
                $(values.insert(stringify!($required).into(), self.$required.clone());)*
                $(if let Some(tensor) = &self.$optional {
                    values.insert(stringify!($optional).into(), tensor.clone());
                })*
                values
            }

            #[allow(unused_mut, unused_variables)]
            fn apply_state(&mut self, mut state: StateDict) {
                $(if let Some(value) = state.remove(stringify!($required)) {
                    self.$required = value;
                })*
                $(if let Some(value) = state.remove(stringify!($optional)) {
                    self.$optional = Some(value);
                })*
            }
        }
    };
}

layer_state!(Linear, [weight], [bias]);
layer_state!(Embedding, [weight], []);
layer_state!(LayerNorm, [], [weight, bias]);
layer_state!(Dropout, [], []);
layer_state!(AdaptiveMaxPool2d, [], []);
layer_state!(AdaptiveAvgPool2d, [], []);
layer_state!(AvgPool2d, [], []);
layer_state!(MaxPool2d, [], []);
layer_state!(ConvTranspose2d, [weight], [bias]);
layer_state!(ConvTranspose1d, [weight], [bias]);
layer_state!(Conv2d, [weight], [bias]);
layer_state!(Conv1d, [weight], [bias]);

pub(crate) use layer_state;
