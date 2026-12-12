//! Explicit, immutable stream selection for replayable tensor sampling.
use super::Generator;
use crate::{DType, Device, Error, Result, Shape, Tensor};

/// A copyable key for a deterministic, non-cryptographic random stream.
///
/// Sampling starts at the key every time. Derive another key for each
/// independent draw. Child IDs match [Generator::fork], so a logical
/// sample can be replayed without visiting any preceding samples.
///
/// In eager vmap, `Same` reuses this key and `Different` folds in the
/// zero-based lane number. Nested maps do this from outermost to innermost.
/// The default random policy rejects sampling, as for a generator.
///
/// ```
/// use rivet_core::{DType, Device, RandomKey};
/// let key = RandomKey::new(7);
/// let children = key.split(2)?;
/// assert_eq!(children[1], key.fold_in(1));
/// let noise = children[1].normal([2, 3], DType::F32, &Device::Cpu)?;
/// assert_eq!(noise.dims(), [2, 3]);
/// # Ok::<(), rivet_core::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct RandomKey(u64);

impl RandomKey {
    /// Create a key from a seed or a saved generator state.
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Return the complete state needed to recreate this key.
    pub const fn state(self) -> u64 {
        self.0
    }

    /// Derive a child by its stable logical ID, leaving the parent unchanged.
    #[must_use]
    pub fn fold_in(self, stream: u64) -> Self {
        Self(Generator::new(self.0).fork(stream).state())
    }

    /// Return children numbered from zero. Increasing the count preserves
    /// the existing prefix. A count of zero returns an empty vector.
    pub fn split(self, count: usize) -> Result<Vec<Self>> {
        let mut keys = Vec::new();
        keys.try_reserve_exact(count)
            .map_err(|_| Error::ShapeElementCountOverflow)?;
        keys.extend((0..count).map(|index| self.fold_in(index as u64)));
        Ok(keys)
    }

    /// Draw floating-point values uniformly from [0, 1).
    pub fn uniform(self, shape: impl Into<Shape>, dtype: DType, device: &Device) -> Result<Tensor> {
        Tensor::rand(shape, dtype, device, &mut Generator::new(self.0))
    }

    /// Draw standard normal floating-point values.
    pub fn normal(self, shape: impl Into<Shape>, dtype: DType, device: &Device) -> Result<Tensor> {
        Tensor::randn(shape, dtype, device, &mut Generator::new(self.0))
    }
}
