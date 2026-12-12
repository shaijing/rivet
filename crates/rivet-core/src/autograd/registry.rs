//! Type-directed custom container registration. Specs retain the original
//! codec. Registry locks are never held while executing or dropping user code.
use super::{Config, Tree};
use crate::{Error, Result};
use std::{
    any::{Any, TypeId, type_name},
    collections::HashMap,
    fmt,
    sync::{Arc, LazyLock, RwLock},
};

#[derive(Clone, Debug)]
pub struct PyTreeNode<K, M, C> {
    pub key: K,
    pub metadata: M,
    pub children: Vec<C>,
}

impl<K, M, C> PyTreeNode<K, M, C> {
    pub fn new(key: K, metadata: M, children: Vec<C>) -> Self {
        Self {
            key,
            metadata,
            children,
        }
    }
}

type Flatten<T> = dyn Fn(&T) -> Result<(Vec<Tree>, Config)> + Send + Sync;
type Restore<T> = dyn Fn(&Config, &[Tree]) -> Result<T> + Send + Sync;
struct Codec<T> {
    flatten: Box<Flatten<T>>,
    restore: Box<Restore<T>>,
}

/// Registration identity is independent of the name of a type. Re-registering
/// after removal does not change an existing linearization or output tree.
#[derive(Clone)]
pub struct PyTreeKey {
    name: &'static str,
    codec: Arc<dyn Any + Send + Sync>,
}

impl fmt::Debug for PyTreeKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name)
    }
}
impl PartialEq for PyTreeKey {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.codec, &other.codec)
    }
}
impl Eq for PyTreeKey {}

static REGISTRY: LazyLock<RwLock<HashMap<TypeId, PyTreeKey>>> = LazyLock::new(Default::default);

fn invalid(reason: &'static str) -> Error {
    Error::InvalidArgument {
        op: "pytree",
        reason,
    }
}

/// Register a Rust struct with ordered child trees and immutable configuration.
/// Call [Tree::from_custom] on a primal and [Tree::to_custom] on a result.
pub fn register_pytree_node<T: 'static>(
    flatten: impl Fn(&T) -> Result<(Vec<Tree>, Config)> + Send + Sync + 'static,
    unflatten: impl Fn(&Config, &[Tree]) -> Result<T> + Send + Sync + 'static,
) -> Result<()> {
    let key = PyTreeKey {
        name: type_name::<T>(),
        codec: Arc::new(Codec {
            flatten: Box::new(flatten),
            restore: Box::new(unflatten),
        }),
    };
    let mut map = REGISTRY.write().map_err(|_| invalid("registry poisoned"))?;
    let std::collections::hash_map::Entry::Vacant(entry) = map.entry(TypeId::of::<T>()) else {
        return Err(invalid("type already registered"));
    };
    entry.insert(key);
    Ok(())
}

/// Stop using this registration for new primals.
pub fn unregister_pytree_node<T: 'static>() -> Result<()> {
    let removed = REGISTRY
        .write()
        .map_err(|_| invalid("registry poisoned"))?
        .remove(&TypeId::of::<T>());
    removed.ok_or_else(|| invalid("unregistered type"))?;
    Ok(())
}

impl Tree {
    pub fn from_custom<T: 'static>(value: &T) -> Result<Self> {
        let key = REGISTRY
            .read()
            .map_err(|_| invalid("registry poisoned"))?
            .get(&TypeId::of::<T>())
            .cloned()
            .ok_or_else(|| invalid("unregistered type"))?;
        let codec = key
            .codec
            .downcast_ref::<Codec<T>>()
            .expect("keyed by concrete type");
        let (children, metadata) = (codec.flatten)(value)?;
        Ok(Self::Custom(PyTreeNode::new(key, metadata, children)))
    }

    pub fn to_custom<T: 'static>(&self) -> Result<T> {
        let Self::Custom(node) = self else {
            return Err(invalid("expected a custom node"));
        };
        let codec = node
            .key
            .codec
            .downcast_ref::<Codec<T>>()
            .ok_or_else(|| invalid("custom node type mismatch"))?;
        (codec.restore)(&node.metadata, &node.children)
    }
}
