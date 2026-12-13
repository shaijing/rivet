use std::collections::BTreeMap;

use rivet_core::{RandomKey, Result, Tensor};

use crate::{Activation, ModuleT, StateDict, StatefulModule, invalid, state::layer_state};

#[derive(Clone)]
struct ActivationLayer {
    activation: Activation,
    training: bool,
}

impl ModuleT for ActivationLayer {
    fn forward_t(&self, input: &Tensor, _: bool, _: RandomKey) -> Result<Tensor> {
        crate::Module::forward(&self.activation, input)
    }
}

layer_state!(ActivationLayer, [], []);

trait OwnedLayer: StatefulModule + Send + Sync {
    fn clone_box(&self) -> Box<dyn OwnedLayer>;
}

impl<T: StatefulModule + Clone + Send + Sync + 'static> OwnedLayer for T {
    fn clone_box(&self) -> Box<dyn OwnedLayer> {
        Box::new(self.clone())
    }
}

impl Clone for Box<dyn OwnedLayer> {
    fn clone(&self) -> Self {
        self.as_ref().clone_box()
    }
}

/// An ordered container of named layers. The container owns its children.
#[derive(Clone)]
pub struct Sequential {
    training: bool,
    layers: Vec<(String, Box<dyn OwnedLayer>)>,
    buffers: StateDict,
}

impl Default for Sequential {
    fn default() -> Self {
        Self::new()
    }
}

impl Sequential {
    pub fn new() -> Self {
        Self {
            training: true,
            layers: Vec::new(),
            buffers: StateDict::new(),
        }
    }

    fn validate_name(&self, name: &str) -> Result<()> {
        if name.is_empty() || name.contains('.') {
            return Err(invalid(
                "Sequential",
                "names must be nonempty and contain no dots",
            ));
        }
        if self.buffers.contains_key(name) || self.layers.iter().any(|(child, _)| child == name) {
            return Err(invalid("Sequential", "name is already registered"));
        }
        Ok(())
    }

    pub fn add(
        &mut self,
        name: impl Into<String>,
        mut layer: impl StatefulModule + Clone + Send + Sync + 'static,
    ) -> Result<()> {
        let name = name.into();
        self.validate_name(&name)?;
        layer.train(self.training);
        self.layers.push((name, Box::new(layer)));
        Ok(())
    }

    pub fn add_activation(
        &mut self,
        name: impl Into<String>,
        activation: Activation,
    ) -> Result<()> {
        self.add(
            name,
            ActivationLayer {
                activation,
                training: self.training,
            },
        )
    }

    /// Register a persistent tensor without gradient tracking.
    pub fn register_buffer(&mut self, name: impl Into<String>, value: &Tensor) -> Result<()> {
        let name = name.into();
        self.validate_name(&name)?;
        self.buffers.insert(name, value.detach());
        Ok(())
    }

    pub fn forward(&self, input: &Tensor, key: RandomKey) -> Result<Tensor> {
        self.forward_t(input, self.training, key)
    }

    fn named_children(&self, get: impl Fn(&dyn StatefulModule) -> StateDict) -> StateDict {
        self.layers
            .iter()
            .flat_map(|(name, layer)| {
                get(layer.as_ref())
                    .into_iter()
                    .map(move |(key, value)| (format!("{name}.{key}"), value))
            })
            .collect()
    }
}

impl ModuleT for Sequential {
    fn forward_t(&self, input: &Tensor, training: bool, key: RandomKey) -> Result<Tensor> {
        self.layers
            .iter()
            .enumerate()
            .try_fold(input.clone(), |value, (index, (_, layer))| {
                layer.forward_t(&value, training, key.fold_in(index as u64))
            })
    }
}

impl StatefulModule for Sequential {
    fn training(&self) -> bool {
        self.training
    }

    fn train(&mut self, training: bool) {
        self.training = training;
        for (_, layer) in &mut self.layers {
            layer.train(training);
        }
    }

    fn named_parameters(&self) -> StateDict {
        self.named_children(|layer| layer.named_parameters())
    }

    fn named_buffers(&self) -> StateDict {
        let mut buffers = self.named_children(|layer| layer.named_buffers());
        buffers.extend(self.buffers.clone());
        buffers
    }

    fn apply_state(&mut self, state: StateDict) {
        let mut children = BTreeMap::<String, StateDict>::new();
        for (key, tensor) in state {
            match key.split_once('.') {
                Some((child, name)) => {
                    children
                        .entry(child.into())
                        .or_default()
                        .insert(name.into(), tensor);
                }
                None => {
                    if let Some(buffer) = self.buffers.get_mut(&key) {
                        *buffer = tensor;
                    }
                }
            }
        }
        for (name, layer) in &mut self.layers {
            if let Some(state) = children.remove(name) {
                layer.apply_state(state);
            }
        }
    }
}

/// Add the output of a branch to either the input or a projected shortcut.
#[derive(Clone)]
pub struct Residual {
    branches: Sequential,
}

impl Residual {
    pub fn new(branch: Sequential, shortcut: Option<Sequential>) -> Result<Self> {
        let mut branches = Sequential::new();
        branches.add("branch", branch)?;
        if let Some(shortcut) = shortcut {
            branches.add("shortcut", shortcut)?;
        }
        Ok(Self { branches })
    }

    pub fn forward(&self, input: &Tensor, key: RandomKey) -> Result<Tensor> {
        self.forward_t(input, self.training(), key)
    }
}

impl ModuleT for Residual {
    fn forward_t(&self, input: &Tensor, training: bool, key: RandomKey) -> Result<Tensor> {
        let branch = self.branches.layers[0]
            .1
            .forward_t(input, training, key.fold_in(0))?;
        let shortcut = match self.branches.layers.get(1) {
            Some((_, layer)) => layer.forward_t(input, training, key.fold_in(1))?,
            None => input.clone(),
        };
        branch.add(&shortcut)
    }
}

impl StatefulModule for Residual {
    fn training(&self) -> bool {
        self.branches.training()
    }

    fn train(&mut self, training: bool) {
        self.branches.train(training);
    }

    fn named_parameters(&self) -> StateDict {
        self.branches.named_parameters()
    }

    fn named_buffers(&self) -> StateDict {
        self.branches.named_buffers()
    }

    fn apply_state(&mut self, state: StateDict) {
        self.branches.apply_state(state);
    }
}
