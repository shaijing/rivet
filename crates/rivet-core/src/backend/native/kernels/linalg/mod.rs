//! Typed fused linear algebra. All writes target final aligned storage.
mod adapter;
pub(super) mod basic;
mod batch_product;
mod batch_solve;
mod batched;
pub(super) mod bindings;
#[cfg(feature = "blas")]
mod blas;
pub(super) mod contractions;
mod extensions;
pub(super) mod matmul;
mod product;
mod scalar;
mod structured;
mod vector;

use crate::backend::native::IntoCpuStorageBuffer;
use crate::backend::native::{AlignedBuffer, AlignedBufferBuilder};
use crate::{Error, Layout, Result};
use batch_product::{batched, batched_fused, batched_into};
use batch_solve::{triangular_batch, triangular_batch_into};
use batched::StridedBatch;
pub(crate) use product::addmm;
#[cfg(feature = "bench-internals")]
pub(crate) use product::matmul_gemm;
use product::{addmv, axpy, multiply, multiply_scaled, norm_l1, outer, scale};
#[cfg(feature = "blas")]
use scalar::{matrix, matrix_strides};
use std::ops::{Add, Div, Mul, Sub};
use structured::{gram, gram_into, symmetric, triangular};

#[cfg(feature = "blas")]
use rivet_blas_sys::cblas::prelude::*;

pub(crate) trait LinearFloat:
    IntoCpuStorageBuffer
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
    #[cfg(feature = "blas")]
    fn native_asum(input: Input<'_, Self>) -> Option<Self>;
    #[cfg(feature = "blas")]
    fn native_gram(input: Input<'_, Self>, output: &mut [Self], transpose: bool) -> bool;
    #[cfg(feature = "blas")]
    fn native_symmetric(
        matrix: Input<'_, Self>,
        rhs: Input<'_, Self>,
        output: &mut [Self],
        upper: bool,
    ) -> bool;
    #[cfg(feature = "blas")]
    fn native_triangular(
        matrix: Input<'_, Self>,
        output: &mut [Self],
        cols: usize,
        upper: bool,
        unit: bool,
    ) -> bool;
    #[cfg(feature = "blas")]
    unsafe fn native_product(
        product: &Product<'_, Self>,
        output: *mut Self,
        alpha: Self,
        beta: Self,
    ) -> bool;
    #[cfg(feature = "blas")]
    fn native_outer(
        x: Input<'_, Self>,
        y: Input<'_, Self>,
        output: &mut [Self],
        alpha: Self,
    ) -> bool;
    #[cfg(feature = "blas")]
    fn native_axpy(output: &mut [Self], x: Input<'_, Self>, alpha: Self) -> bool;
    #[cfg(feature = "blas")]
    fn native_scale(output: &mut [Self], alpha: Self) -> bool;
}

#[derive(Clone, Copy)]
pub(crate) struct Input<'a, T> {
    values: &'a [T],
    layout: &'a Layout,
}

impl<'a, T: Copy> Input<'a, T> {
    pub(crate) fn new(values: &'a [T], layout: &'a Layout) -> Result<Self> {
        layout.validate_for_storage(values.len())?;
        Ok(Self { values, layout })
    }

    fn read(&self, row: usize, col: usize) -> T {
        self.values[self.layout.start_offset()
            + row * self.layout.stride()[0]
            + col * self.layout.stride()[1]]
    }

    #[cfg(feature = "blas")]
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

fn seed<T: LinearFloat>(
    input: Option<Input<'_, T>>,
    len: usize,
    beta: f64,
) -> Result<AlignedBuffer<T>> {
    let mut builder = AlignedBufferBuilder::new(len)?;
    if len == 0 {
        return builder.finish();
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
    builder.finish()
}

#[cfg(test)]
mod output_bounds_tests {
    use super::*;
    use crate::tensor::ops::{RankOptions, RankUpdate};
    use extensions::rank_update_into;

    #[test]
    fn output_span_and_shape_errors_precede_any_writes() {
        let layout = Layout::contiguous((2, 2));
        let input = Input::new(&[1.0f64, 2.0, 3.0, 4.0], &layout).unwrap();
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
