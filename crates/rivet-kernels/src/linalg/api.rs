//! Slice-based entry points for validated BLAS operations.

use crate::linalg::*;

pub use crate::linalg::extensions::givens;
pub type Result<T> = std::result::Result<T, Error>;
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Buffer(#[from] crate::buffer::Error),
    #[error("invalid matrix rank {actual}, expected {expected}")]
    InvalidRank { expected: usize, actual: usize },
    #[error("matrix shape mismatch {lhs:?} and {rhs:?}")]
    MatmulShapeMismatch { lhs: Vec<usize>, rhs: Vec<usize> },
    #[error("shape mismatch {lhs:?} and {rhs:?}")]
    ShapeMismatchBinary { lhs: Vec<usize>, rhs: Vec<usize> },
    #[error("operand count does not match the rank update kind")]
    InvalidRankOperands,
    #[error("storage out of bounds")]
    StorageOutOfBounds,
    #[error("shape element count overflow")]
    ShapeElementCountOverflow,
    #[error("singular matrix in batch {batch} at index {index}")]
    BatchedSingularMatrix { batch: usize, index: usize },
}

// Keep per-matrix metadata on the stack, including transposed operands.
pub(super) struct Layout<const N: usize> {
    dims: [usize; N],
    stride: [usize; N],
    offset: usize,
}
impl<const N: usize> Layout<N> {
    pub(super) fn new(
        dims: [usize; N],
        stride: impl AsRef<[usize]>,
        offset: usize,
    ) -> Result<Self> {
        Ok(Self {
            dims,
            stride: stride
                .as_ref()
                .try_into()
                .map_err(|_| Error::StorageOutOfBounds)?,
            offset,
        })
    }
    #[cfg(test)]
    pub(super) fn contiguous(dims: [usize; N]) -> Self {
        Self::contiguous_with_offset(dims, 0)
    }
    #[cfg(test)]
    pub(super) fn contiguous_with_offset(dims: [usize; N], offset: usize) -> Self {
        let mut stride = [1; N];
        let mut factor = 1usize;
        for i in (0..N).rev() {
            stride[i] = factor;
            factor = factor.saturating_mul(dims[i]);
        }
        Self {
            dims,
            stride,
            offset,
        }
    }
    pub(super) fn stride(&self) -> &[usize] {
        &self.stride
    }
    pub(super) fn as_ref(&self) -> LayoutRef<'_> {
        LayoutRef::new(&self.dims, &self.stride, self.offset).expect("equal ranks")
    }
}
impl Layout<2> {
    pub(super) fn transposed(layout: LayoutRef<'_>) -> Result<Self> {
        let [m, n] = *layout.dims() else {
            return Err(Error::InvalidRank {
                actual: layout.dims().len(),
                expected: 2,
            });
        };
        Self::new(
            [n, m],
            [layout.stride()[1], layout.stride()[0]],
            layout.start_offset(),
        )
    }
}
impl<'a, T> From<StridedBufferRef<'a, T>> for Input<'a, T> {
    fn from(view: StridedBufferRef<'a, T>) -> Self {
        Self {
            values: view.storage(),
            layout: view.layout(),
        }
    }
}
fn same_len(expected: usize, actual: usize) -> Result<()> {
    if expected != actual {
        return Err(crate::buffer::Error::BufferLength { expected, actual }.into());
    }
    Ok(())
}

macro_rules! operations {
    ($(fn $name:ident($($arg:ident: $ty:ty),* $(,)?) -> Result<()> $body:block)*) => {
        /// Linear algebra over checked inputs and exclusive destinations.
        pub trait Blas: Copy {
            $(fn $name($($arg: $ty),*) -> Result<()>;)*
        }

        impl<T: extensions::ExtendedFloat> Blas for T {
            $(fn $name($($arg: $ty),*) -> Result<()> $body)*
        }
    };
}

operations! {
    fn axpy(out: &mut [Self], x: StridedBufferRef<'_, Self>, alpha: f64) -> Result<()> {
        same_len(out.len(), x.layout().checked_elem_count()?)?;
        product::axpy(out, x.into(), alpha);
        Ok(())
    }
    fn scale(out: &mut [Self], alpha: f64) -> Result<()> {
        product::scale(out, alpha);
        Ok(())
    }
    fn axpby(out: &mut [Self], x: StridedBufferRef<'_, Self>, alpha: f64, beta: f64) -> Result<()> {
        same_len(out.len(), x.layout().checked_elem_count()?)?;
        extensions::axpby(out, x.into(), alpha, beta);
        Ok(())
    }
    fn copy_into(out: &mut [Self], x: StridedBufferRef<'_, Self>) -> Result<()> {
        same_len(out.len(), x.layout().checked_elem_count()?)?;
        extensions::copy_into(out, x.into(), false, 1.0);
        Ok(())
    }
    fn rotate(x: &mut [Self], y: &mut [Self], c: f64, s: f64) -> Result<()> {
        same_len(x.len(), y.len())?;
        extensions::rotate(x, y, c, s);
        Ok(())
    }
    fn swap(x: &mut [Self], y: &mut [Self]) -> Result<()> {
        same_len(x.len(), y.len())?;
        extensions::swap(x, y);
        Ok(())
    }
    fn batched_into(
        out: crate::buffer::BufferMut<'_, Self>,
        a: StridedBufferRef<'_, Self>,
        b: StridedBufferRef<'_, Self>,
        alpha: f64,
        beta: f64,
        reduce: bool,
    ) -> Result<()> {
        let (dims, out) = out.into_parts();
        batch_product::batched_into(out, dims, a.into(), b.into(), alpha, beta, reduce)
    }
    fn triangular_batch_into(
        out: crate::buffer::BufferMut<'_, Self>,
        a: StridedBufferRef<'_, Self>,
        options: TriangularOptions,
    ) -> Result<()> {
        let (dims, out) = out.into_parts();
        batch_solve::triangular_batch_into(out, dims, a.into(), options)
    }
    fn gram_into(
        out: crate::buffer::BufferMut<'_, Self>,
        a: StridedBufferRef<'_, Self>,
        transpose: bool,
    ) -> Result<()> {
        let (dims, out) = out.into_parts();
        structured::gram_into(out, dims, a.into(), transpose)
    }
    fn rank_update_into(
        out: crate::buffer::BufferMut<'_, Self>,
        a: StridedBufferRef<'_, Self>,
        b: Option<StridedBufferRef<'_, Self>>,
        options: RankOptions,
    ) -> Result<()> {
        let (dims, out) = out.into_parts();
        extensions::rank_update_into(out, dims, a.into(), b.map(Input::from), options)
    }
    fn matmul_into(
        out: crate::buffer::BufferMut<'_, Self>,
        a: StridedBufferRef<'_, Self>,
        b: StridedBufferRef<'_, Self>,
        alpha: f64,
        beta: f64,
    ) -> Result<()> {
        let (dims, out) = out.into_parts();
        extensions::matmul_into(out, dims, a.into(), b.into(), alpha, beta)
    }
    fn outer_into(
        out: crate::buffer::BufferMut<'_, Self>,
        a: StridedBufferRef<'_, Self>,
        b: StridedBufferRef<'_, Self>,
        alpha: f64,
        beta: f64,
    ) -> Result<()> {
        let (dims, out) = out.into_parts();
        extensions::outer_into(out, dims, a.into(), b.into(), alpha, beta)
    }
}

#[cfg(feature = "bench-internals")]
pub fn matmul_gemm(
    a: StridedBufferRef<'_, f32>,
    b: StridedBufferRef<'_, f32>,
) -> Result<AlignedBuffer<f32>> {
    product::matmul_gemm(a.into(), b.into())
}
#[cfg(feature = "bench-internals")]
pub fn matmul_blas(
    a: StridedBufferRef<'_, f32>,
    b: StridedBufferRef<'_, f32>,
) -> Result<AlignedBuffer<f32>> {
    product::matmul_blas(a.into(), b.into())
}

/// Measure the BLAS implementation alone, including for small matrices.
#[cfg(feature = "bench-internals")]
pub fn bench_sgemm(
    a: &[f32],
    b: &[f32],
    c: &mut [std::mem::MaybeUninit<f32>],
    [m, k, n]: [usize; 3],
) {
    assert!(
        [m, k, n]
            .into_iter()
            .all(|d| d > 0 && d <= i32::MAX as usize)
    );
    assert_eq!(m.checked_mul(k), Some(a.len()));
    assert_eq!(k.checked_mul(n), Some(b.len()));
    assert_eq!(m.checked_mul(n), Some(c.len()));
    let (m, k, n) = (m as CBlasInt, k as CBlasInt, n as CBlasInt);
    // SAFETY: contiguous lengths are checked above. With beta zero, SGEMM
    // writes every output element without reading the previous contents.
    unsafe {
        cblas_sgemm(
            CBlasLayout::CBlasRowMajor,
            CBlasTranspose::CBlasNoTrans,
            CBlasTranspose::CBlasNoTrans,
            m,
            n,
            k,
            1.,
            a.as_ptr(),
            k,
            b.as_ptr(),
            n,
            0.,
            c.as_mut_ptr().cast(),
            n,
        );
    }
}
