//! Typed output trees. A reusable pullback retains the structure and the
//! reverse roots, never a second copy of the returned tensor handles.
use super::{MultiPullback, TransformError, core_error, try_vjp_many};
use crate::{Error, Result, Tensor};
use std::collections::BTreeMap;

/// A deterministic tensor traversal for structured function results.
///
/// Implementations must use the same leaf order in all three methods.
/// `Spec` carries container metadata such as lengths and keys, not the
/// tensors or their histories. Validate dynamic structure in `visit_tensors`
/// before accepting cotangents for the corresponding output.
pub trait TensorTree: Sized {
    /// Metadata needed to reconstruct this value from tensor leaves.
    type Spec: Send + Sync;
    /// Move leaves into the end of the buffer and return the structure.
    fn flatten(self, leaves: &mut Vec<Tensor>) -> Self::Spec;
    /// Consume exactly this subtree's leaves from the iterator.
    fn unflatten(spec: &Self::Spec, leaves: &mut impl Iterator<Item = Tensor>) -> Result<Self>;
    /// Visit borrowed leaves after matching this subtree to a saved structure.
    fn visit_tensors<'a>(
        &'a self,
        spec: &Self::Spec,
        visit: &mut impl FnMut(&'a Tensor),
    ) -> Result<()>;
}

fn mismatch(reason: &'static str) -> Error {
    Error::InvalidArgument {
        op: "tensor_tree",
        reason,
    }
}

impl TensorTree for Tensor {
    type Spec = ();
    fn flatten(self, leaves: &mut Vec<Tensor>) {
        leaves.push(self);
    }
    fn unflatten(_: &(), leaves: &mut impl Iterator<Item = Tensor>) -> Result<Self> {
        leaves.next().ok_or_else(|| mismatch("missing tensor leaf"))
    }
    fn visit_tensors<'a>(&'a self, _: &(), visit: &mut impl FnMut(&'a Tensor)) -> Result<()> {
        visit(self);
        Ok(())
    }
}

impl<T: TensorTree> TensorTree for Vec<T> {
    type Spec = Vec<T::Spec>;
    fn flatten(self, leaves: &mut Vec<Tensor>) -> Self::Spec {
        self.into_iter().map(|item| item.flatten(leaves)).collect()
    }
    fn unflatten(spec: &Self::Spec, leaves: &mut impl Iterator<Item = Tensor>) -> Result<Self> {
        spec.iter().map(|s| T::unflatten(s, leaves)).collect()
    }
    fn visit_tensors<'a>(
        &'a self,
        spec: &Self::Spec,
        visit: &mut impl FnMut(&'a Tensor),
    ) -> Result<()> {
        if self.len() != spec.len() {
            return Err(mismatch("vector lengths differ"));
        }
        for (item, s) in self.iter().zip(spec) {
            item.visit_tensors(s, visit)?;
        }
        Ok(())
    }
}

impl<T: TensorTree, const N: usize> TensorTree for [T; N] {
    type Spec = [T::Spec; N];
    fn flatten(self, leaves: &mut Vec<Tensor>) -> Self::Spec {
        self.map(|item| item.flatten(leaves))
    }
    fn unflatten(spec: &Self::Spec, leaves: &mut impl Iterator<Item = Tensor>) -> Result<Self> {
        spec.iter()
            .map(|s| T::unflatten(s, leaves))
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| mismatch("array lengths differ"))
    }
    fn visit_tensors<'a>(
        &'a self,
        spec: &Self::Spec,
        visit: &mut impl FnMut(&'a Tensor),
    ) -> Result<()> {
        for (item, s) in self.iter().zip(spec) {
            item.visit_tensors(s, visit)?;
        }
        Ok(())
    }
}

impl<T: TensorTree> TensorTree for Option<T> {
    type Spec = Option<T::Spec>;
    fn flatten(self, leaves: &mut Vec<Tensor>) -> Self::Spec {
        self.map(|item| item.flatten(leaves))
    }
    fn unflatten(spec: &Self::Spec, leaves: &mut impl Iterator<Item = Tensor>) -> Result<Self> {
        spec.as_ref().map(|s| T::unflatten(s, leaves)).transpose()
    }
    fn visit_tensors<'a>(
        &'a self,
        spec: &Self::Spec,
        visit: &mut impl FnMut(&'a Tensor),
    ) -> Result<()> {
        match (self, spec) {
            (Some(item), Some(s)) => item.visit_tensors(s, visit),
            (None, None) => Ok(()),
            _ => Err(mismatch("optional branches differ")),
        }
    }
}

impl<K: Ord + Clone + Send + Sync, T: TensorTree> TensorTree for BTreeMap<K, T> {
    type Spec = Vec<(K, T::Spec)>;
    fn flatten(self, leaves: &mut Vec<Tensor>) -> Self::Spec {
        self.into_iter()
            .map(|(key, item)| (key, item.flatten(leaves)))
            .collect()
    }
    fn unflatten(spec: &Self::Spec, leaves: &mut impl Iterator<Item = Tensor>) -> Result<Self> {
        spec.iter()
            .map(|(key, s)| Ok((key.clone(), T::unflatten(s, leaves)?)))
            .collect()
    }
    fn visit_tensors<'a>(
        &'a self,
        spec: &Self::Spec,
        visit: &mut impl FnMut(&'a Tensor),
    ) -> Result<()> {
        if self.len() != spec.len() {
            return Err(mismatch("map sizes differ"));
        }
        for ((key, item), (expected, s)) in self.iter().zip(spec) {
            if key != expected {
                return Err(mismatch("map keys differ"));
            }
            item.visit_tensors(s, visit)?;
        }
        Ok(())
    }
}

macro_rules! tuple_tree {
    ($($ty:ident $index:tt),+) => {
        impl<$($ty:TensorTree),+> TensorTree for ($($ty,)+) {
            type Spec=($($ty::Spec,)+);
            fn flatten(self,leaves:&mut Vec<Tensor>)->Self::Spec {
                ($(self.$index.flatten(leaves),)+)
            }
            fn unflatten(spec:&Self::Spec,leaves:&mut impl Iterator<Item=Tensor>)->Result<Self> {
                Ok(($($ty::unflatten(&spec.$index,leaves)?,)+))
            }
            fn visit_tensors<'a>(&'a self,spec:&Self::Spec,visit:&mut impl FnMut(&'a Tensor))->Result<()> {
                $(self.$index.visit_tensors(&spec.$index,visit)?;)+
                Ok(())
            }
        }
    };
}
tuple_tree!(A 0);
tuple_tree!(A 0,B 1);
tuple_tree!(A 0,B 1,C 2);
tuple_tree!(A 0,B 1,C 2,D 3);
tuple_tree!(A 0,B 1,C 2,D 3,E 4);
tuple_tree!(A 0,B 1,C 2,D 3,E 4,F 5);

/// A multi-input pullback whose cotangent type matches the output tree.
pub struct StructuredPullback<T: TensorTree> {
    flat: MultiPullback,
    spec: T::Spec,
}

impl<T: TensorTree> StructuredPullback<T> {
    pub fn apply_once(self, seeds: &T) -> Result<Vec<Tensor>> {
        self.apply(seeds)
    }
    /// Validate the container structure and apply all seeds together.
    pub fn apply(&self, seeds: &T) -> Result<Vec<Tensor>> {
        let mut flat = Vec::with_capacity(self.flat.outputs.len());
        self.visit_seeds(seeds, |seed| flat.push(Some(seed)))?;
        self.flat.run(&flat)
    }

    /// Add the same leading batch axis to every tensor in the seed tree.
    pub fn apply_batched(&self, seeds: &T, chunk_size: usize) -> Result<Vec<Tensor>> {
        let mut flat = Vec::with_capacity(self.flat.outputs.len());
        self.visit_seeds(seeds, |seed| flat.push(seed))?;
        self.flat.batched_refs(flat.into_iter(), chunk_size)
    }

    fn visit_seeds<'a>(&self, seeds: &'a T, mut visit: impl FnMut(&'a Tensor)) -> Result<()> {
        seeds.visit_tensors(&self.spec, &mut visit).map_err(|err| {
            self.flat
                .seed_error(format!("output seed structure mismatch: {err}"))
        })
    }
}

/// Variant of [`vjp_structured`] that preserves a callback's error type.
pub fn try_vjp_structured<F, T: TensorTree, E>(
    f: F,
    inputs: &[Tensor],
) -> std::result::Result<(T, StructuredPullback<T>), TransformError<E>>
where
    F: FnOnce(&[Tensor]) -> std::result::Result<T, E>,
{
    let mut spec = None;
    let (values, flat) = try_vjp_many(
        |args| {
            let mut leaves = Vec::new();
            spec = Some(f(args)?.flatten(&mut leaves));
            Ok(leaves)
        },
        inputs,
    )?;
    let spec = spec.expect("the successful forward evaluated the callback");
    let mut leaves = values.into_iter();
    let output = T::unflatten(&spec, &mut leaves)?;
    if leaves.len() != 0 {
        return Err(mismatch("unused tensor leaves after reconstruction").into());
    }
    Ok((output, StructuredPullback { flat, spec }))
}

/// Evaluate a tensor tree and return a reusable pullback with matching seeds.
/// Distinct vector lengths, map keys and optional branches are rejected even
/// if the two flattened trees would contain the same number of leaves.
///
/// ```
/// use rivet_core::{Device, Tensor, autograd::vjp_structured};
/// let x = Tensor::full(2f64, (), &Device::Cpu)?;
/// let (_, pb) = vjp_structured(|p| Ok((p[0].square()?, vec![p[0].clone()])),
///                              std::slice::from_ref(&x))?;
/// let dx = pb.apply(&(x.clone(), vec![x]))?;
/// assert_eq!(dx[0].to_scalar::<f64>()?, 10.);
/// # Ok::<(), rivet_core::Error>(())
/// ```
pub fn vjp_structured<F, T: TensorTree>(
    f: F,
    inputs: &[Tensor],
) -> Result<(T, StructuredPullback<T>)>
where
    F: FnOnce(&[Tensor]) -> Result<T>,
{
    try_vjp_structured(f, inputs).map_err(core_error)
}
