//! Internal measurement helpers for the Criterion targets.
//!
//! This module is feature-gated so the low-level paths being compared do not
//! become part of Rivet's supported public API.

use crate::cpu_backend::buffer::{AlignedBuffer, AlignedBufferBuilder};
use crate::cpu_backend::linalg::{self, Input};
use crate::cpu_backend::utils::ValidatedValues;
use crate::storage::validate_layout_for_storage;
use crate::{Error, Layout, Result};

/// Builds an aligned buffer by writing one byte at a time.
pub fn builder_sequential(values: &[u8]) -> Result<usize> {
    let mut builder = AlignedBufferBuilder::new(values.len())?;
    for &value in values {
        builder.write_next(value)?;
    }
    let output = builder.finish()?;
    // Keep the constructed bytes observable in optimized Criterion builds;
    // returning only len lets LLVM remove the allocation and every write.
    std::hint::black_box(output.as_slice());
    Ok(output.len())
}

/// Builds an aligned buffer with one bulk copy.
pub fn builder_extend_from_slice(values: &[u8]) -> Result<usize> {
    let mut builder = AlignedBufferBuilder::new(values.len())?;
    builder.extend_from_slice(values)?;
    let output = builder.finish()?;
    // Keep the constructed bytes observable in optimized Criterion builds;
    // returning only len lets LLVM remove the allocation and copy.
    std::hint::black_box(output.as_slice());
    Ok(output.len())
}

/// Sums a strided view using a checked slice lookup for every element.
pub fn sum_per_element_get(values: &[u8], layout: &Layout) -> Result<u64> {
    validate_layout_for_storage(layout, values.len())?;
    let mut sum = 0u64;
    for offset in layout.strided_index() {
        sum += u64::from(*values.get(offset).ok_or(Error::StorageOutOfBounds)?);
    }
    Ok(sum)
}

/// Sums a strided view after its layout has been validated once.
pub fn sum_validated_strided(values: &[u8], layout: &Layout) -> Result<u64> {
    let values = ValidatedValues::new(values, layout)?;
    let mut sum = 0u64;
    for offset in layout.strided_index() {
        sum += u64::from(values.read(offset));
    }
    Ok(sum)
}

/// Sums a contiguous slice without strided indexing.
pub fn sum_contiguous(values: &[u8]) -> u64 {
    values.iter().map(|&value| u64::from(value)).sum()
}

/// Identical aligned inputs for both CPU matmul implementations. Construction
/// is outside the timed loop; each multiply allocates its own aligned output.
pub struct MatmulCase {
    lhs: AlignedBuffer<f32>,
    rhs: AlignedBuffer<f32>,
    lhs_layout: Layout,
    rhs_layout: Layout,
}

impl MatmulCase {
    pub fn new(m: usize, k: usize, n: usize) -> Result<Self> {
        Self::with_layouts(Layout::contiguous((m, k)), Layout::contiguous((k, n)))
    }

    pub fn with_layouts(lhs_layout: Layout, rhs_layout: Layout) -> Result<Self> {
        let storage_len = |layout: &Layout| {
            if layout.checked_elem_count()? == 0 {
                return Ok(0);
            }
            layout
                .storage_bounds()
                .and_then(|(_, last)| last.checked_add(1))
                .ok_or(Error::StorageOutOfBounds)
        };
        let lhs_len = storage_len(&lhs_layout)?;
        let rhs_len = storage_len(&rhs_layout)?;
        let mut lhs = AlignedBufferBuilder::new(lhs_len)?;
        let mut rhs = AlignedBufferBuilder::new(rhs_len)?;
        for index in 0..lhs_len {
            lhs.write_next((index % 17) as f32 * 0.125 - 1.0)?;
        }
        for index in 0..rhs_len {
            rhs.write_next((index % 13) as f32 * 0.25 - 1.5)?;
        }
        Ok(Self {
            lhs: lhs.finish()?,
            rhs: rhs.finish()?,
            lhs_layout,
            rhs_layout,
        })
    }

    /// Original Rivet GEMM path, including its Rayon parallelism policy.
    pub fn gemm(&self) -> Result<impl AsRef<[f32]>> {
        linalg::matmul_gemm(
            Input::new(&self.lhs, &self.lhs_layout)?,
            Input::new(&self.rhs, &self.rhs_layout)?,
        )
    }

    /// Compare the strided path with packing both operands on each call.
    pub fn packed_gemm(&self) -> Result<impl AsRef<[f32]>> {
        fn pack(buffer: &[f32], layout: &Layout) -> Result<AlignedBuffer<f32>> {
            let mut out = AlignedBufferBuilder::new(layout.checked_elem_count()?)?;
            out.extend_exact(layout.strided_index().map(|index| buffer[index]))?;
            out.finish()
        }
        let lhs = pack(&self.lhs, &self.lhs_layout)?;
        let rhs = pack(&self.rhs, &self.rhs_layout)?;
        linalg::matmul_gemm(
            Input::new(&lhs, &Layout::contiguous(self.lhs_layout.shape()))?,
            Input::new(&rhs, &Layout::contiguous(self.rhs_layout.shape()))?,
        )
    }

    /// Production BLAS path, including GEMV for a single output column.
    pub fn blas(&self) -> Result<impl AsRef<[f32]>> {
        linalg::addmm(
            Input::new(&self.lhs, &self.lhs_layout)?,
            Input::new(&self.rhs, &self.rhs_layout)?,
            None,
            1.0,
            0.0,
        )
    }
}

/// Inline tensor metadata, excluding Arc counters and separately allocated buffers.
pub const TENSOR_METADATA_BYTES: usize = crate::tensor::TENSOR_METADATA_BYTES;

/// Sizes of a reverse node, its rule, the edge container and a numeric snapshot.
#[cfg(feature = "autograd")]
pub const GRAPH_METADATA_BYTES: [usize; 4] = {
    use crate::autograd::graph::{Inputs, Node, SavedTensor, VjpRule};
    [
        size_of::<Node>(),
        size_of::<VjpRule>(),
        size_of::<Inputs>(),
        size_of::<SavedTensor>(),
    ]
};

/// Keep the internal snapshot type opaque to the benchmark executable.
#[cfg(feature = "autograd")]
pub fn snapshot(t: &crate::Tensor) -> Result<impl Sized> {
    t.save_value("snapshot_benchmark")
}

/// Process-wide counters for isolated benchmark calls. Both the benchmark
/// global allocator and the independent tensor allocator report here.
pub mod allocations {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
    pub static TENSORS: AtomicUsize = AtomicUsize::new(0);
    pub static COUNTING: AtomicBool = AtomicBool::new(false);
    pub static ALLOCS: AtomicUsize = AtomicUsize::new(0);
    pub static LIVE: AtomicUsize = AtomicUsize::new(0);
    pub static PEAK: AtomicUsize = AtomicUsize::new(0);

    pub fn add(bytes: usize) {
        ALLOCS.fetch_add(1, Relaxed);
        let current = LIVE.fetch_add(bytes, Relaxed) + bytes;
        PEAK.fetch_max(current, Relaxed);
    }

    pub(crate) fn tensor_alloc(bytes: usize) {
        if COUNTING.load(Relaxed) {
            TENSORS.fetch_add(1, Relaxed);
            add(bytes);
        }
    }
    pub(crate) fn tensor_free(bytes: usize) {
        if COUNTING.load(Relaxed) {
            LIVE.fetch_sub(bytes, Relaxed);
        }
    }
}
