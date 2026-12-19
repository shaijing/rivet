//! Caller-owned scratch storage. Each worker can keep its own allocation.

use crate::buffer::{Error, Result};

#[derive(Debug)]
pub struct Workspace<T> {
    pub(crate) values: Vec<T>,
}
impl<T> Default for Workspace<T> {
    fn default() -> Self {
        Self::new()
    }
}
impl<T> Workspace<T> {
    pub const fn new() -> Self {
        Self { values: Vec::new() }
    }
    pub fn capacity(&self) -> usize {
        self.values.capacity()
    }
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.values
    }
    pub fn clear(&mut self) {
        self.values.clear()
    }
    fn prepare(&mut self, len: usize) -> Result<()> {
        self.clear();
        self.values
            .try_reserve_exact(len)
            .map_err(|_| Error::AllocationFailed {
                bytes: len.saturating_mul(size_of::<T>()),
                alignment: align_of::<T>(),
            })
    }

    /// Reuse writable scratch for routines that overwrite a read-only input.
    pub fn copy_from_slice(&mut self, source: &[T]) -> Result<&mut [T]>
    where
        T: Copy,
    {
        self.prepare(source.len())?;
        self.values.extend_from_slice(source);
        Ok(self.as_mut_slice())
    }

    /// Reuse the allocation and reset every element, including an existing prefix.
    pub fn reset(&mut self, len: usize, value: T) -> Result<&mut [T]>
    where
        T: Clone,
    {
        self.prepare(len)?;
        self.values.resize(len, value);
        Ok(self.as_mut_slice())
    }
    pub fn filled(len: usize, value: T) -> Result<Self>
    where
        T: Clone,
    {
        let mut scratch = Self::new();
        scratch.reset(len, value)?;
        Ok(scratch)
    }
}
impl<T> std::ops::Deref for Workspace<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.values
    }
}
impl<T> std::ops::DerefMut for Workspace<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}
