//! Typed fused linear algebra. All writes target final aligned storage.

use std::ops::{Add, Div, Mul, Sub};

use rivet_blas_sys::cblas::prelude::*;
use rivet_host::BufferElement;
use rivet_host::{StridedBufferRef, StridedLayoutRef as LayoutRef};

use crate::linalg::batched::StridedBatch;
use crate::linalg::product::{multiply, multiply_scaled, scale};
use crate::linalg::scalar::{matrix, matrix_strides};

#[cfg(any(test, feature = "bench-internals"))]
use rivet_host::{AlignedBuffer, AlignedBufferBuilder};

mod batch_product;
mod batch_solve;
mod batched;

pub(crate) mod extensions;

mod product;
mod scalar;
mod structured;

mod options;
pub use crate::linalg::options::{MatrixSide, RankOptions, RankUpdate, TriangularOptions};
mod api;
pub use crate::linalg::api::*;

#[cfg(test)]
use crate::linalg::batch_product::batched_fused;
#[cfg(test)]
use crate::linalg::batch_product::batched_into;

#[cfg(test)]
pub(crate) use crate::linalg::product::addmm;
#[cfg(test)]
use crate::linalg::structured::gram_into;

pub(crate) trait LinearFloat:
    BufferElement
    + Copy
    + Send
    + Sync
    + 'static
    + PartialEq
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
{
    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;
    unsafe fn strided_product(
        batch: &StridedBatch<'_, Self>,
        output: *mut Self,
        alpha: Self,
        beta: Self,
    ) -> bool;

    fn native_gram(input: Input<'_, Self>, output: &mut [Self], transpose: bool) -> bool;

    unsafe fn native_product(
        product: &Product<'_, Self>,
        output: *mut Self,
        alpha: Self,
        beta: Self,
    ) -> bool;
    fn native_outer(
        x: Input<'_, Self>,
        y: Input<'_, Self>,
        output: &mut [Self],
        alpha: Self,
    ) -> bool;
    fn native_axpy(output: &mut [Self], x: Input<'_, Self>, alpha: Self) -> bool;
    fn native_scale(output: &mut [Self], alpha: Self) -> bool;
}

#[derive(Clone, Copy)]
pub(crate) struct Input<'a, T> {
    values: &'a [T],
    layout: LayoutRef<'a>,
}

impl<'a, T: Copy> Input<'a, T> {
    pub(crate) fn new(values: &'a [T], layout: LayoutRef<'a>) -> Result<Self> {
        layout.validate_for_storage(values.len())?;
        Ok(Self { values, layout })
    }

    fn read(&self, row: usize, col: usize) -> T {
        self.values[self.layout.start_offset()
            + row * self.layout.stride()[0]
            + col * self.layout.stride()[1]]
    }

    fn ptr(&self) -> *const T {
        // Only called after non-empty dimensions and complete spans are checked.
        unsafe { self.values.as_ptr().add(self.layout.start_offset()) }
    }
}

pub(crate) struct Product<'a, T> {
    lhs: Input<'a, T>,
    rhs: Input<'a, T>,
    m: usize,
    n: usize,
    k: usize,
}

#[cfg(any(test, feature = "bench-internals"))]
fn seed<T: LinearFloat>(
    input: Option<Input<'_, T>>,
    len: usize,
    beta: f64,
) -> Result<AlignedBuffer<T>> {
    let mut builder = AlignedBufferBuilder::new(len)?;
    if len == 0 {
        return builder.finish().map_err(Into::into);
    }
    let beta = T::from_f64(beta);
    if let Some(input) = input.filter(|_| beta != T::from_f64(0.0)) {
        if let Some((start, end)) = input.layout.contiguous_offsets() {
            let values = &input.values[start..end];
            if beta == T::from_f64(1.0) {
                builder.extend_from_slice(values)?;
            } else {
                for &value in values {
                    builder.write_next(beta * value)?;
                }
            }
        } else {
            for offset in input.layout.strided_index() {
                builder.write_next(beta * input.values[offset])?;
            }
        }
    } else {
        builder.extend_repeated(T::from_f64(0.0), len)?;
    }
    builder.finish().map_err(Into::into)
}

#[cfg(test)]
mod output_bounds_tests {
    use crate::linalg::extensions::rank_update_into;

    use crate::linalg::*;

    #[test]
    fn output_span_and_shape_errors_precede_any_writes() {
        let layout = Layout::contiguous([2, 2]);
        let input = Input::new(&[1.0f64, 2.0, 3.0, 4.0], layout.as_ref()).unwrap();
        let options = RankOptions {
            kind: RankUpdate::Gram,
            transpose: false,
            upper: true,
            alpha: 1.0,
            beta: 0.0,
        };
        let mut short = [7.0; 3];
        assert!(batched_into(&mut short, &[2, 2], input, input, 1.0, 0.0, false).is_err());
        assert!(gram_into(&mut short, &[2, 2], input, false).is_err());
        assert!(rank_update_into(&mut short, &[2, 2], input, None, options).is_err());
        assert_eq!(short, [7.0; 3]);
        let mut wrong_shape = [7.0; 4];
        assert!(batched_into(&mut wrong_shape, &[2, 3], input, input, 1.0, 0.0, false).is_err());
        assert!(gram_into(&mut wrong_shape, &[2, 3], input, false).is_err());
        assert!(rank_update_into(&mut wrong_shape, &[2, 3], input, None, options).is_err());
        assert_eq!(wrong_shape, [7.0; 4]);
    }
}
