//! Typed fused linear algebra. All writes target final aligned storage.
use super::buffer::{AlignedBuffer, AlignedBufferBuilder};
use crate::backend::native::IntoCpuStorageBuffer;
use crate::backend::native::dispatch::linear::broadcast_inputs;
use crate::backend::native::dispatch::linear::linear as linear_update;
use crate::tensor::ops::{RankOptions, RankUpdate};
use crate::{
    Error, ExclusiveOperand, Layout, MatrixSide, OpParams, Result, Tensor, TriangularOptions,
};
use std::ops::{Add, Div, Mul, Sub};

macro_rules! linear {
    ($xs:ident, $id:ident, $fun:ident, $($arg:expr),+) => {
        crate::backend::native::dispatch::linear::linear!($xs[0].dtype(), $id.name(), $fun, $($arg),+)
    }
}

// Vector operands share the matrix kernel without re-entering Tensor::apply.
fn column(rhs: &Tensor, apply: impl FnOnce(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
    if rhs.rank() == 1 {
        apply(&rhs.unsqueeze(1)?)?.squeeze(1)
    } else {
        apply(rhs)
    }
}

cpu_kernels! { KERNELS;
    F32_F64 => [
        NormL1: Structured(|xs, OpParams::None, _shape, id| linear!(xs, id, norm_l1, xs[0])),
        Outer: Structured(|xs, OpParams::None, _shape, id|
            linear!(xs, id, outer, xs[0], xs[1], None, 1., 0.)),
        Addmm: Structured(|xs, OpParams::Coefficients { alpha, beta }, _shape, id|
            linear!(xs, id, addmm, xs[0], xs[1], xs[2], *alpha, *beta)),
        Addmv: Structured(|xs, OpParams::Coefficients { alpha, beta }, _shape, id|
            linear!(xs, id, addmv, xs[0], xs[1], xs[2], *alpha, *beta)),
        Addr: Structured(|xs, OpParams::Coefficients { alpha, beta }, _shape, id|
            linear!(xs, id, outer, xs[1], xs[2], Some(xs[0]), *alpha, *beta)),
        Gram: Structured(|xs, OpParams::Transpose(transpose), _shape, id|
            linear!(xs, id, gram, xs[0], *transpose)),
        SymmetricMatmul: Structured(|xs, OpParams::Upper { upper }, _shape, id|
            linear!(xs, id, symmetric, xs[0], xs[1], *upper)),
        SymmetricMv: Structured(|xs, OpParams::Upper { upper }, _shape, id|
            column(xs[1], |rhs| linear!(xs, id, symmetric, xs[0], rhs, *upper))),
        TriangularSolve: Structured(|xs, OpParams::Triangle { upper, unit_diagonal }, _shape, id|
            column(xs[1], |rhs| linear!(xs, id, triangular, xs[0], rhs, *upper, *unit_diagonal))),
        BaddbmmInPlace: Exclusive(|dst, ExclusiveOperand::Read([a, b]), OpParams::Coefficients { alpha, beta }, id|
            linear_update!(dst.dtype, id.name(), update_batch, dst, a, b, *alpha, *beta, false)),
        AddbmmInPlace: Exclusive(|dst, ExclusiveOperand::Read([a, b]), OpParams::Coefficients { alpha, beta }, id|
            linear_update!(dst.dtype, id.name(), update_batch, dst, a, b, *alpha, *beta, true)),
        GramInPlace: Exclusive(|dst, ExclusiveOperand::Read([a]), OpParams::Transpose(transpose), id|
            linear_update!(dst.dtype, id.name(), update_gram, dst, a, *transpose)),
        GramUpdateInPlace: Exclusive(|dst, ExclusiveOperand::Read([a]), OpParams::GramUpdate { transpose, alpha, beta, upper }, id|
            linear_update!(dst.dtype, id.name(), update_rank, dst, a, None, RankOptions { kind: RankUpdate::Gram, transpose: *transpose, upper: *upper, alpha: *alpha, beta: *beta })),
        SymmetricRank1UpdateInPlace: Exclusive(|dst, ExclusiveOperand::Read([x]), OpParams::RankUpdate { alpha, beta, upper }, id|
            linear_update!(dst.dtype, id.name(), update_rank, dst, x, None, RankOptions { kind: RankUpdate::One, transpose: false, upper: *upper, alpha: *alpha, beta: *beta })),
        SymmetricRank2UpdateInPlace: Exclusive(|dst, ExclusiveOperand::Read([x, y]), OpParams::RankUpdate { alpha, beta, upper }, id|
            linear_update!(dst.dtype, id.name(), update_rank, dst, x, Some(y), RankOptions { kind: RankUpdate::Two, transpose: false, upper: *upper, alpha: *alpha, beta: *beta })),
        SymmetricRank2kUpdateInPlace: Exclusive(|dst, ExclusiveOperand::Read([a, b]), OpParams::GramUpdate { transpose, alpha, beta, upper }, id|
            linear_update!(dst.dtype, id.name(), update_rank, dst, a, Some(b), RankOptions { kind: RankUpdate::TwoK, transpose: *transpose, upper: *upper, alpha: *alpha, beta: *beta })),
        AddmmInPlace: Exclusive(|dst, ExclusiveOperand::Read([a, b]), OpParams::Coefficients { alpha, beta }, id|
            linear_update!(dst.dtype, id.name(), update_mm, dst, a, b, *alpha, *beta)),
        AddmvInPlace: Exclusive(|dst, ExclusiveOperand::Read([a, x]), OpParams::Coefficients { alpha, beta }, id|
            linear_update!(dst.dtype, id.name(), update_mv, dst, a, x, *alpha, *beta)),
        AddrInPlace: Exclusive(|dst, ExclusiveOperand::Read([x, y]), OpParams::Coefficients { alpha, beta }, id|
            linear_update!(dst.dtype, id.name(), update_outer, dst, x, y, *alpha, *beta)),
        BatchAddmvInPlace: Exclusive(|dst, ExclusiveOperand::Read([a, x]), OpParams::BatchAddmv { alpha, beta, transpose }, id|
            linear_update!(dst.dtype, id.name(), mv_into, dst, a, x, *alpha, *beta, *transpose)),
        BatchTriangularSolveInPlace: Exclusive(|dst, ExclusiveOperand::Read([a]), OpParams::Triangular { options }, id|
            linear_update!(dst.dtype, id.name(), solve_owned, dst, a, *options, false)),
        BatchTriangularSolveVectorInPlace: Exclusive(|dst, ExclusiveOperand::Read([a]), OpParams::Triangular { options }, id|
            linear_update!(dst.dtype, id.name(), solve_owned, dst, a, *options, true)),
        Axpy: Exclusive(|x, ExclusiveOperand::Read([y]), OpParams::Alpha(a), id|
            linear_update!(x.dtype, id.name(), update_axpy, x, *a, y)),
        Scale: Exclusive(|x, ExclusiveOperand::Read([]), OpParams::Alpha(a), id|
            linear_update!(x.dtype, id.name(), update_scale, x, *a)),
        SymmetricRank1Update: Structured(|xs, OpParams::RankUpdate { alpha, beta, upper }, _shape, id|
            linear!(xs, id, rank, xs[0], xs[1], None, RankOptions {
                kind: RankUpdate::One, transpose: false, upper: *upper, alpha: *alpha, beta: *beta,
            })),
        SymmetricRank2Update: Structured(|xs, OpParams::RankUpdate { alpha, beta, upper }, _shape, id|
            linear!(xs, id, rank, xs[0], xs[1], Some(xs[2]), RankOptions {
                kind: RankUpdate::Two, transpose: false, upper: *upper, alpha: *alpha, beta: *beta,
            })),
        GramUpdate: Structured(|xs, OpParams::GramUpdate { transpose, alpha, beta, upper }, _shape, id|
            linear!(xs, id, rank, xs[0], xs[1], None, RankOptions {
                kind: RankUpdate::Gram, transpose: *transpose, upper: *upper, alpha: *alpha, beta: *beta,
            })),
        SymmetricRank2kUpdate: Structured(|xs, OpParams::GramUpdate { transpose, alpha, beta, upper }, _shape, id|
            linear!(xs, id, rank, xs[0], xs[1], Some(xs[2]), RankOptions {
                kind: RankUpdate::TwoK, transpose: *transpose, upper: *upper, alpha: *alpha, beta: *beta,
            })),
        Baddbmm: Structured(|xs, OpParams::Coefficients { alpha, beta }, _shape, id| {
            let (a, b, shape) = broadcast_inputs(xs[1], xs[2], false)?;
            linear!(xs, id, batch, xs[0], &a, &b, shape, *alpha, *beta, false)
        }),
        Addbmm: Structured(|xs, OpParams::Coefficients { alpha, beta }, _shape, id| {
            let (a, b, shape) = broadcast_inputs(xs[1], xs[2], true)?;
            linear!(xs, id, batch, xs[0], &a, &b, shape, *alpha, *beta, true)
        }),
        SymmetricMatmulWithSide: Structured(|xs, OpParams::Symmetric { upper, side }, _shape, id|
            linear!(xs, id, structured, xs[0], xs[1], TriangularOptions {
                upper: *upper, side: *side, ..Default::default()
            }, false, true)),
        TriangularMatmul: Structured(|xs, OpParams::Triangle { upper, unit_diagonal }, _shape, id|
            column(xs[1], |rhs| linear!(xs, id, structured, xs[0], rhs, TriangularOptions {
                upper: *upper, unit_diagonal: *unit_diagonal, ..Default::default()
            }, false, false))),
        TriangularMatmulWithOptions: Structured(|xs, OpParams::Triangular { options }, _shape, id|
            linear!(xs, id, structured, xs[0], xs[1], *options, false, false)),
        TriangularMv: Structured(|xs, OpParams::Triangle { upper, unit_diagonal }, _shape, id|
            column(xs[1], |rhs| linear!(xs, id, structured, xs[0], rhs, TriangularOptions {
                upper: *upper, unit_diagonal: *unit_diagonal, ..Default::default()
            }, false, false))),
        TriangularSolveWithOptions: Structured(|xs, OpParams::Triangular { options }, _shape, id|
            if options.side == MatrixSide::Left {
            column(xs[1], |rhs| linear!(xs, id, structured, xs[0], rhs, *options, true, false))
        } else {
            linear!(xs, id, structured, xs[0], xs[1], *options, true, false)
        }),
        MatrixCopy: Structured(|xs, OpParams::MatrixCopy { transpose, alpha }, _shape, id|
            linear!(xs, id, matrix_copy, xs[0], *transpose, *alpha)),
        ArgMaxAbs: Structured(|xs, OpParams::None, _shape, id| linear!(xs, id, argmax_abs, xs[0])),
        Axpby: Exclusive(|x, ExclusiveOperand::Read([y]), OpParams::Coefficients { alpha, beta }, id|
            linear_update!(x.dtype, id.name(), update_axpby, x, *alpha, y, *beta)),
        CopyFrom: Exclusive(|x, ExclusiveOperand::Read([y]), OpParams::None, id|
            linear_update!(x.dtype, id.name(), update_copy, x, y)),
        Rotate: Exclusive(|x, ExclusiveOperand::Write(y), OpParams::Rotation { c, s }, id|
            linear_update!(x.dtype, id.name(), update_rotate, x, y, *c, *s)),
        Swap: Exclusive(|x, ExclusiveOperand::Write(y), OpParams::None, id|
            linear_update!(x.dtype, id.name(), update_swap, x, y)),
        BatchMv: Structured(|xs, OpParams::Transpose(transpose), _shape, id|
            linear!(xs, id, mv, xs[0], xs[1], None, *transpose, 1., 0.)),
        BatchAddmv: Structured(|xs, OpParams::BatchAddmv { alpha, beta, transpose }, _shape, id|
            linear!(xs, id, mv, xs[1], xs[2], Some(xs[0]), *transpose, *alpha, *beta)),
        BatchTriangularSolve: Structured(|xs, OpParams::Triangular { options }, _shape, id|
            linear!(xs, id, solve_result, xs[0], xs[1], *options, false)),
        BatchTriangularSolveVector: Structured(|xs, OpParams::Triangular { options }, _shape, id|
            linear!(xs, id, solve_result, xs[0], xs[1], *options, true)),
    ],
}

mod batch_solve;
mod batched;
pub(crate) use batch_solve::{triangular_batch, triangular_batch_into};
pub(crate) mod extensions;
use batched::StridedBatch;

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

pub(crate) fn addmm<T: LinearFloat>(
    lhs: Input<'_, T>,
    rhs: Input<'_, T>,
    add: Option<Input<'_, T>>,
    alpha: f64,
    beta: f64,
) -> Result<AlignedBuffer<T>> {
    addmm_impl(lhs, rhs, add, alpha, beta, true)
}

#[cfg(feature = "bench-internals")]
pub(crate) fn matmul_gemm<T: LinearFloat>(
    lhs: Input<'_, T>,
    rhs: Input<'_, T>,
) -> Result<AlignedBuffer<T>> {
    addmm_impl(lhs, rhs, None, 1.0, 0.0, false)
}

fn addmm_impl<T: LinearFloat>(
    lhs: Input<'_, T>,
    rhs: Input<'_, T>,
    add: Option<Input<'_, T>>,
    alpha: f64,
    beta: f64,
    prefer_blas: bool,
) -> Result<AlignedBuffer<T>> {
    let [m, k] = *lhs.layout.dims() else {
        return Err(Error::InvalidRank {
            expected: 2,
            actual: lhs.layout.dims().len(),
        });
    };
    let [rhs_k, n] = *rhs.layout.dims() else {
        return Err(Error::InvalidRank {
            expected: 2,
            actual: rhs.layout.dims().len(),
        });
    };
    if k != rhs_k || add.is_some_and(|add| add.layout.dims() != [m, n]) {
        return Err(Error::MatmulShapeMismatch {
            lhs: lhs.layout.dims().to_vec(),
            rhs: rhs.layout.dims().to_vec(),
        });
    }
    let len = m.checked_mul(n).ok_or(Error::StorageOutOfBounds)?;
    let alpha = T::from_f64(alpha);
    let zero = T::from_f64(0.0);
    if len == 0 || k == 0 || alpha == zero {
        return seed(add, len, beta);
    }
    let product = Product { lhs, rhs, m, n, k };
    let beta = T::from_f64(beta);
    if add.is_none() || beta == zero {
        let mut output = AlignedBufferBuilder::new(len)?;
        // SAFETY: nonempty shapes and complete inputs are validated above.
        // GEMM/CBLAS with beta zero writes every output without reading it.
        if !unsafe {
            output.try_initialize(|ptr| {
                try_product(
                    &product,
                    ptr,
                    alpha,
                    zero,
                    prefer_blas,
                    gemm::Parallelism::Rayon(0),
                )
            })
        } {
            output.extend_repeated(zero, len)?;
            let mut output = output.finish()?;
            scalar_product(&product, output.as_mut_slice(), alpha, zero);
            return Ok(output);
        }
        return output.finish();
    }
    let mut output = seed(add, len, 1.0)?;
    multiply_scaled(&product, output.as_mut_slice(), alpha, beta)?;
    Ok(output)
}

pub(crate) fn addmv<T: LinearFloat>(
    matrix: Input<'_, T>,
    vector: Input<'_, T>,
    add: Input<'_, T>,
    alpha: f64,
    beta: f64,
) -> Result<AlignedBuffer<T>> {
    let [k] = *vector.layout.dims() else {
        return Err(Error::InvalidRank {
            expected: 1,
            actual: vector.layout.dims().len(),
        });
    };
    let [m] = *add.layout.dims() else {
        return Err(Error::InvalidRank {
            expected: 1,
            actual: add.layout.dims().len(),
        });
    };
    let rhs_layout = Layout::new(
        (k, 1).into(),
        vec![vector.layout.stride()[0], 1],
        vector.layout.start_offset(),
    )?;
    let add_layout = Layout::new(
        (m, 1).into(),
        vec![add.layout.stride()[0], 1],
        add.layout.start_offset(),
    )?;
    addmm(
        matrix,
        Input::new(vector.values, &rhs_layout)?,
        Some(Input::new(add.values, &add_layout)?),
        alpha,
        beta,
    )
}

fn multiply<T: LinearFloat>(product: &Product<'_, T>, output: &mut [T], alpha: T) -> Result<()> {
    multiply_scaled(product, output, alpha, T::from_f64(1.0))
}

fn multiply_scaled<T: LinearFloat>(
    product: &Product<'_, T>,
    output: &mut [T],
    alpha: T,
    beta: T,
) -> Result<()> {
    let Product { m, n, k, .. } = *product;
    if m == 0 || n == 0 || k == 0 || alpha == T::from_f64(0.0) {
        scale(output, beta.to_f64());
        return Ok(());
    }
    // SAFETY: the caller validated the inputs and exclusive output span.
    if !unsafe {
        try_product(
            product,
            output.as_mut_ptr(),
            alpha,
            beta,
            true,
            gemm::Parallelism::Rayon(0),
        )
    } {
        scalar_product(product, output, alpha, beta);
    }
    Ok(())
}

fn scalar_product<T: LinearFloat>(product: &Product<'_, T>, output: &mut [T], alpha: T, beta: T) {
    let Product { lhs, rhs, m, n, k } = *product;
    for row in 0..m {
        for col in 0..n {
            let mut sum = T::from_f64(0.0);
            for inner in 0..k {
                sum = sum + lhs.read(row, inner) * rhs.read(inner, col);
            }
            let offset = row * n + col;
            output[offset] = if beta == T::from_f64(0.0) {
                alpha * sum
            } else {
                beta * output[offset] + alpha * sum
            };
        }
    }
}

/// Nonempty inputs and the output span must be validated by the caller.
/// The output may be uninitialized only when beta is zero.
unsafe fn try_product<T: LinearFloat>(
    product: &Product<'_, T>,
    output: *mut T,
    alpha: T,
    beta: T,
    _prefer_blas: bool,
    parallelism: gemm::Parallelism,
) -> bool {
    #[cfg(feature = "blas")]
    if _prefer_blas && unsafe { T::native_product(product, output, alpha, beta) } {
        return true;
    }
    let Product { lhs, rhs, m, n, k } = *product;
    let (Ok(lhs_cs), Ok(lhs_rs), Ok(rhs_cs), Ok(rhs_rs), Ok(output_rs)) = (
        isize::try_from(lhs.layout.stride()[1]),
        isize::try_from(lhs.layout.stride()[0]),
        isize::try_from(rhs.layout.stride()[1]),
        isize::try_from(rhs.layout.stride()[0]),
        isize::try_from(n),
    ) else {
        return false;
    };
    // SAFETY: Input::new validated every addressed element; the caller checked
    // shapes, non-empty dimensions, and exact output size. Typed slices are
    // element-aligned, and gemm's packing and vector kernels accept these offsets.
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            output,
            1,
            output_rs,
            beta != T::from_f64(0.0),
            lhs.values.as_ptr().add(lhs.layout.start_offset()),
            lhs_cs,
            lhs_rs,
            rhs.values.as_ptr().add(rhs.layout.start_offset()),
            rhs_cs,
            rhs_rs,
            beta,
            alpha,
            false,
            false,
            false,
            parallelism,
        );
    }
    true
}

pub(crate) fn outer<T: LinearFloat>(
    x: Input<'_, T>,
    y: Input<'_, T>,
    add: Option<Input<'_, T>>,
    alpha: f64,
    beta: f64,
) -> Result<AlignedBuffer<T>> {
    let [m] = *x.layout.dims() else {
        return Err(Error::InvalidRank {
            expected: 1,
            actual: x.layout.dims().len(),
        });
    };
    let [n] = *y.layout.dims() else {
        return Err(Error::InvalidRank {
            expected: 1,
            actual: y.layout.dims().len(),
        });
    };
    if let Some(add) = add
        && add.layout.dims() != [m, n]
    {
        return Err(Error::ShapeMismatchBinary {
            lhs: add.layout.dims().to_vec(),
            rhs: vec![m, n],
        });
    }
    let mut output = seed(
        add,
        m.checked_mul(n).ok_or(Error::StorageOutOfBounds)?,
        beta,
    )?;
    if m == 0 || n == 0 || alpha == 0.0 {
        return Ok(output);
    }
    let alpha = T::from_f64(alpha);
    if alpha == T::from_f64(0.0) {
        return Ok(output);
    }
    #[cfg(feature = "blas")]
    if T::native_outer(x, y, output.as_mut_slice(), alpha) {
        return Ok(output);
    }
    for row in 0..m {
        let value = alpha * x.values[x.layout.start_offset() + row * x.layout.stride()[0]];
        for col in 0..n {
            let index = row * n + col;
            output.as_mut_slice()[index] = output.as_slice()[index]
                + value * y.values[y.layout.start_offset() + col * y.layout.stride()[0]];
        }
    }
    Ok(output)
}

pub(crate) fn axpy<T: LinearFloat>(output: &mut [T], x: Input<'_, T>, alpha: f64) {
    if output.is_empty() || alpha == 0.0 {
        return;
    }
    let alpha = T::from_f64(alpha);
    if alpha == T::from_f64(0.0) {
        return;
    }
    #[cfg(feature = "blas")]
    if T::native_axpy(output, x, alpha) {
        return;
    }
    for (dst, offset) in output.iter_mut().zip(x.layout.strided_index()) {
        *dst = *dst + alpha * x.values[offset];
    }
}

pub(crate) fn scale<T: LinearFloat>(output: &mut [T], alpha: f64) {
    if output.is_empty() {
        return;
    }
    let alpha = T::from_f64(alpha);
    if alpha == T::from_f64(1.0) {
        return;
    }
    if alpha == T::from_f64(0.0) {
        output.fill(T::from_f64(0.0));
        return;
    }
    #[cfg(feature = "blas")]
    if T::native_scale(output, alpha) {
        return;
    }
    for value in output {
        *value = *value * alpha
    }
}

pub(crate) fn norm_l1<T: LinearFloat>(input: Input<'_, T>) -> Result<AlignedBuffer<T>> {
    #[cfg(feature = "blas")]
    if let Some(value) = T::native_asum(input) {
        return AlignedBuffer::from_slice(&[value]);
    }
    let mut sum = 0.0;
    for offset in input.layout.strided_index() {
        sum += input.values[offset].to_f64().abs();
    }
    AlignedBuffer::from_slice(&[T::from_f64(sum)])
}

pub(crate) fn gram<T: LinearFloat>(
    input: Input<'_, T>,
    transpose: bool,
) -> Result<AlignedBuffer<T>> {
    let [rows, cols] = *input.layout.dims() else {
        return Err(Error::InvalidRank {
            expected: 2,
            actual: input.layout.dims().len(),
        });
    };
    let n = if transpose { cols } else { rows };
    let k = if transpose { rows } else { cols };
    let mut output = seed(
        None,
        n.checked_mul(n).ok_or(Error::StorageOutOfBounds)?,
        0.0,
    )?;
    gram_product(output.as_mut_slice(), input, transpose, n, k)?;
    Ok(output)
}

pub(crate) fn gram_into<T: LinearFloat>(
    output: &mut [T],
    dims: &[usize],
    input: Input<'_, T>,
    transpose: bool,
) -> Result<()> {
    let [rows, cols] = *input.layout.dims() else {
        return Err(Error::InvalidRank {
            expected: 2,
            actual: input.layout.dims().len(),
        });
    };
    let (n, k) = if transpose {
        (cols, rows)
    } else {
        (rows, cols)
    };
    if dims != [n, n] {
        return Err(Error::ShapeMismatchBinary {
            lhs: dims.to_vec(),
            rhs: vec![n, n],
        });
    }
    if output.len() != n.checked_mul(n).ok_or(Error::StorageOutOfBounds)? {
        return Err(Error::StorageOutOfBounds);
    }
    gram_product(output, input, transpose, n, k)
}

fn gram_product<T: LinearFloat>(
    output: &mut [T],
    input: Input<'_, T>,
    transpose: bool,
    n: usize,
    k: usize,
) -> Result<()> {
    if n == 0 || k == 0 {
        output.fill(T::from_f64(0.0));
        return Ok(());
    }
    #[cfg(feature = "blas")]
    let native = T::native_gram(input, output, transpose);
    #[cfg(not(feature = "blas"))]
    let native = false;
    if !native {
        let transposed = input.layout.transpose(0, 1)?;
        let transposed = Input::new(input.values, &transposed)?;
        let (lhs, rhs) = if transpose {
            (transposed, input)
        } else {
            (input, transposed)
        };
        multiply_scaled(
            &Product {
                lhs,
                rhs,
                m: n,
                n,
                k,
            },
            output,
            T::from_f64(1.0),
            T::from_f64(0.0),
        )?;
    }
    // SYRK writes only the requested triangle. Publish a complete symmetric
    // tensor, also enforcing the same symmetry contract on fallback kernels.
    for row in 0..n {
        for col in 0..row {
            output[row * n + col] = output[col * n + row];
        }
    }
    Ok(())
}

fn square_rhs<T: LinearFloat>(matrix: Input<'_, T>, rhs: Input<'_, T>) -> Result<(usize, usize)> {
    let [rows, cols] = *matrix.layout.dims() else {
        return Err(Error::InvalidRank {
            expected: 2,
            actual: matrix.layout.dims().len(),
        });
    };
    let [rhs_rows, rhs_cols] = *rhs.layout.dims() else {
        return Err(Error::InvalidRank {
            expected: 2,
            actual: rhs.layout.dims().len(),
        });
    };
    if rows != cols || rows != rhs_rows {
        return Err(Error::MatmulShapeMismatch {
            lhs: matrix.layout.dims().to_vec(),
            rhs: rhs.layout.dims().to_vec(),
        });
    }
    Ok((rows, rhs_cols))
}

pub(crate) fn symmetric<T: LinearFloat>(
    matrix: Input<'_, T>,
    rhs: Input<'_, T>,
    upper: bool,
) -> Result<AlignedBuffer<T>> {
    let (n, cols) = square_rhs(matrix, rhs)?;
    let mut output = seed(
        None,
        n.checked_mul(cols).ok_or(Error::StorageOutOfBounds)?,
        0.0,
    )?;
    if n == 0 || cols == 0 {
        return Ok(output);
    }
    #[cfg(feature = "blas")]
    if T::native_symmetric(matrix, rhs, output.as_mut_slice(), upper) {
        return Ok(output);
    }
    for row in 0..n {
        for col in 0..cols {
            let mut sum = T::from_f64(0.0);
            for inner in 0..n {
                let value = if (upper && row <= inner) || (!upper && row >= inner) {
                    matrix.read(row, inner)
                } else {
                    matrix.read(inner, row)
                };
                sum = sum + value * rhs.read(inner, col);
            }
            output.as_mut_slice()[row * cols + col] = sum;
        }
    }
    Ok(output)
}

pub(crate) fn triangular<T: LinearFloat>(
    matrix: Input<'_, T>,
    rhs: Input<'_, T>,
    upper: bool,
    unit: bool,
) -> Result<AlignedBuffer<T>> {
    let (n, cols) = square_rhs(matrix, rhs)?;
    if !unit {
        for row in 0..n {
            if matrix.read(row, row) == T::from_f64(0.0) {
                return Err(Error::SingularMatrix { index: row });
            }
        }
    }
    let mut output = seed(
        Some(rhs),
        n.checked_mul(cols).ok_or(Error::StorageOutOfBounds)?,
        1.0,
    )?;
    if n == 0 || cols == 0 {
        return Ok(output);
    }
    #[cfg(feature = "blas")]
    if T::native_triangular(matrix, output.as_mut_slice(), cols, upper, unit) {
        return Ok(output);
    }
    batch_solve::solve_triangular_blocks(
        output.as_mut_slice(),
        matrix,
        n,
        cols,
        crate::MatrixSide::Left,
        upper,
        unit,
    );
    Ok(output)
}

pub(crate) fn batched<T: LinearFloat>(
    lhs: Input<'_, T>,
    rhs: Input<'_, T>,
) -> Result<AlignedBuffer<T>> {
    batched_fused(lhs, rhs, None, 1.0, 0.0, false)
}

#[derive(Clone, Copy)]
struct BatchParameters {
    count: usize,
    m: usize,
    n: usize,
    k: usize,
    matrix_len: usize,
    len: usize,
}

fn batch_parameters<T: LinearFloat>(
    lhs: Input<'_, T>,
    rhs: Input<'_, T>,
    output_dims: Option<&[usize]>,
    reduce: bool,
) -> Result<BatchParameters> {
    let rank = lhs.layout.dims().len();
    if rank < 2 || rhs.layout.dims().len() != rank {
        return Err(Error::MatmulShapeMismatch {
            lhs: lhs.layout.dims().to_vec(),
            rhs: rhs.layout.dims().to_vec(),
        });
    }
    let batch_dims = &lhs.layout.dims()[..rank - 2];
    let (m, k, n) = (
        lhs.layout.dims()[rank - 2],
        lhs.layout.dims()[rank - 1],
        rhs.layout.dims()[rank - 1],
    );
    if rhs.layout.dims()[..rank - 2] != *batch_dims || rhs.layout.dims()[rank - 2] != k {
        return Err(Error::MatmulShapeMismatch {
            lhs: lhs.layout.dims().to_vec(),
            rhs: rhs.layout.dims().to_vec(),
        });
    }
    let count = batch_dims
        .iter()
        .try_fold(1usize, |count, &dim| count.checked_mul(dim))
        .ok_or(Error::ShapeElementCountOverflow)?;
    let matrix_len = m.checked_mul(n).ok_or(Error::StorageOutOfBounds)?;
    if let Some(dims) = output_dims {
        let expected_rank = if reduce { 2 } else { rank };
        let expected_batch = if reduce { &[][..] } else { batch_dims };
        if dims.len() != expected_rank
            || dims[..expected_rank - 2] != *expected_batch
            || dims[expected_rank - 2..] != [m, n]
        {
            let mut expected = expected_batch.to_vec();
            expected.extend_from_slice(&[m, n]);
            return Err(Error::ShapeMismatchBinary {
                lhs: dims.to_vec(),
                rhs: expected,
            });
        }
    }
    let len = if reduce {
        matrix_len
    } else {
        count
            .checked_mul(matrix_len)
            .ok_or(Error::StorageOutOfBounds)?
    };
    Ok(BatchParameters {
        count,
        m,
        n,
        k,
        matrix_len,
        len,
    })
}

pub(crate) fn batched_fused<T: LinearFloat>(
    lhs: Input<'_, T>,
    rhs: Input<'_, T>,
    add: Option<Input<'_, T>>,
    alpha: f64,
    beta: f64,
    reduce: bool,
) -> Result<AlignedBuffer<T>> {
    let parameters = batch_parameters(lhs, rhs, add.map(|input| input.layout.dims()), reduce)?;
    let beta = if add.is_some() {
        T::from_f64(beta)
    } else {
        T::from_f64(0.0)
    };
    let has_add = beta != T::from_f64(0.0);
    let alpha = T::from_f64(alpha);
    if !has_add
        && parameters.count != 0
        && parameters.len != 0
        && parameters.k != 0
        && alpha != T::from_f64(0.0)
        && let Some(batch) = StridedBatch::new(lhs, rhs, parameters.count, reduce)
    {
        let mut output = AlignedBufferBuilder::new(parameters.len)?;
        // SAFETY: beta is zero, all matrix spans are validated, and the
        // first product for every output overwrites the destination.
        if unsafe { output.try_initialize(|ptr| T::strided_product(&batch, ptr, alpha, beta)) } {
            return output.finish();
        }
    }
    let mut output = seed(add, parameters.len, if has_add { 1.0 } else { 0.0 })?;
    batched_accumulate(
        output.as_mut_slice(),
        lhs,
        rhs,
        (alpha, beta),
        reduce,
        parameters,
    )?;
    Ok(output)
}

/// Validates all dimensions before changing the exclusive output. Inputs are
/// borrowed; neither packing nor an intermediate output allocation is needed.
pub(crate) fn batched_into<T: LinearFloat>(
    output: &mut [T],
    dims: &[usize],
    lhs: Input<'_, T>,
    rhs: Input<'_, T>,
    alpha: f64,
    beta: f64,
    reduce: bool,
) -> Result<()> {
    let parameters = batch_parameters(lhs, rhs, Some(dims), reduce)?;
    if output.len() != parameters.len {
        return Err(Error::StorageOutOfBounds);
    }
    batched_accumulate(
        output,
        lhs,
        rhs,
        (T::from_f64(alpha), T::from_f64(beta)),
        reduce,
        parameters,
    )
}

fn batched_accumulate<T: LinearFloat>(
    output: &mut [T],
    lhs: Input<'_, T>,
    rhs: Input<'_, T>,
    (alpha, beta): (T, T),
    reduce: bool,
    parameters: BatchParameters,
) -> Result<()> {
    let BatchParameters {
        count,
        m,
        n,
        k,
        matrix_len,
        ..
    } = parameters;
    let rank = lhs.layout.dims().len();
    let batch_dims = &lhs.layout.dims()[..rank - 2];
    if count == 0 || m == 0 || n == 0 || k == 0 || alpha == T::from_f64(0.0) {
        scale(output, beta.to_f64());
        return Ok(());
    }
    if let Some(batch) = StridedBatch::new(lhs, rhs, count, reduce) {
        // SAFETY: the destination is initialized, exclusive and has the
        // validated length of all output matrices.
        if unsafe { T::strided_product(&batch, output.as_mut_ptr(), alpha, beta) } {
            return Ok(());
        }
    }
    let lhs_offsets = crate::StridedIndex::new(
        batch_dims,
        &lhs.layout.stride()[..rank - 2],
        lhs.layout.start_offset(),
    );
    let rhs_offsets = crate::StridedIndex::new(
        batch_dims,
        &rhs.layout.stride()[..rank - 2],
        rhs.layout.start_offset(),
    );
    let lhs_layout = Layout::new((m, k).into(), lhs.layout.stride()[rank - 2..].to_vec(), 0)?;
    let rhs_layout = Layout::new((k, n).into(), rhs.layout.stride()[rank - 2..].to_vec(), 0)?;
    let row_step = m.checked_mul(lhs_layout.stride()[0]);
    let mut offsets = lhs_offsets.zip(rhs_offsets).peekable();
    let mut expanded_lhs_layout = None;
    let mut batch = 0;
    while let Some((lhs_offset, rhs_offset)) = offsets.next() {
        let mut group = 1;
        // Partial broadcasts can still share the RHS across adjacent,
        // consecutive LHS matrices. A reduction cannot combine them here.
        if !reduce && let Some(step) = row_step {
            let mut previous = lhs_offset;
            while let Some(&(next_lhs, next_rhs)) = offsets.peek() {
                if next_rhs != rhs_offset || previous.checked_add(step) != Some(next_lhs) {
                    break;
                }
                offsets.next();
                previous = next_lhs;
                group += 1;
            }
        }
        let rows = m * group;
        let layout = if group == 1 {
            &lhs_layout
        } else {
            if expanded_lhs_layout
                .as_ref()
                .is_none_or(|layout: &Layout| layout.dims()[0] != rows)
            {
                expanded_lhs_layout = Some(Layout::new(
                    (rows, k).into(),
                    lhs_layout.stride().to_vec(),
                    0,
                )?);
            }
            expanded_lhs_layout.as_ref().expect("group layout")
        };
        // Input validated the full backing span. The zero-offset matrix
        // descriptors are reused against each logical group's subslice.
        let lhs = Input {
            values: &lhs.values[lhs_offset..],
            layout,
        };
        let rhs = Input {
            values: &rhs.values[rhs_offset..],
            layout: &rhs_layout,
        };
        let start = if reduce { 0 } else { batch * matrix_len };
        let beta = if reduce && batch != 0 {
            T::from_f64(1.0)
        } else {
            beta
        };
        multiply_scaled(
            &Product {
                lhs,
                rhs,
                m: rows,
                n,
                k,
            },
            &mut output[start..start + matrix_len * group],
            alpha,
            beta,
        )?;
        batch += group;
    }
    Ok(())
}

#[cfg(feature = "blas")]
fn matrix(layout: &Layout) -> Option<(CBlasTranspose, CBlasInt)> {
    let [rows, cols] = *layout.dims() else {
        return None;
    };
    let [rs, cs] = *layout.stride() else {
        return None;
    };
    matrix_strides(rows, cols, rs, cs)
}

#[cfg(feature = "blas")]
fn matrix_strides(
    rows: usize,
    cols: usize,
    rs: usize,
    cs: usize,
) -> Option<(CBlasTranspose, CBlasInt)> {
    if (cols <= 1 || cs == 1) && (rows <= 1 || rs >= cols) {
        Some((
            CBlasTranspose::CBlasNoTrans,
            CBlasInt::try_from(if rows <= 1 { cols } else { rs }).ok()?,
        ))
    } else if (rows <= 1 || rs == 1) && (cols <= 1 || cs >= rows) {
        Some((
            CBlasTranspose::CBlasTrans,
            CBlasInt::try_from(if cols <= 1 { rows } else { cs }).ok()?,
        ))
    } else {
        None
    }
}

macro_rules! impl_float {
    ($ty:ty, $gemm:ident, $gemv:ident, $ger:ident, $axpy:ident, $scal:ident, $asum:ident, $syrk:ident, $symm:ident, $symv:ident, $trsm:ident, $trsv:ident) => {
        impl LinearFloat for $ty {
            fn from_f64(value: f64) -> Self {
                value as Self
            }
            fn to_f64(self) -> f64 {
                self as f64
            }

            unsafe fn strided_product(
                batch: &StridedBatch<'_, Self>,
                output: *mut Self,
                alpha: Self,
                beta: Self,
            ) -> bool {
                #[cfg(not(feature = "blas"))]
                return unsafe { batch.gemm(output, alpha, beta) };
                #[cfg(feature = "blas")]
                {
                    let Some(p) = batch.native_parameters() else {
                        return unsafe { batch.gemm(output, alpha, beta) };
                    };
                    let a = batch.lhs.values.as_ptr();
                    let b = batch.rhs.values.as_ptr();
                    let c = output;
                    // SAFETY: Input::new checked the complete input spans.
                    // StridedBatch maps indices into the validated batch prefix. The caller
                    // validated the exact, non-empty output. All native matrix
                    // dimensions/increments were checked once above. Inputs
                    // can alias each other, but never the exclusive output. A
                    // reduction deliberately accumulates serially into C.
                    unsafe {
                        if batch.n == 1 {
                            for index in 0..batch.count {
                                $gemv(
                                    CBlasLayout::CBlasRowMajor,
                                    p.ta,
                                    p.vector_rows,
                                    p.vector_cols,
                                    alpha,
                                    a.add(batch.lhs_offset(index)),
                                    p.lda,
                                    b.add(batch.rhs_offset(index)),
                                    p.vector_step,
                                    batch.beta(index, beta),
                                    c.add(batch.output_offset(index)),
                                    1,
                                );
                            }
                        } else {
                            for index in 0..batch.count {
                                $gemm(
                                    CBlasLayout::CBlasRowMajor,
                                    p.ta,
                                    p.tb,
                                    p.m,
                                    p.n,
                                    p.k,
                                    alpha,
                                    a.add(batch.lhs_offset(index)),
                                    p.lda,
                                    b.add(batch.rhs_offset(index)),
                                    p.ldb,
                                    batch.beta(index, beta),
                                    c.add(batch.output_offset(index)),
                                    p.n,
                                );
                            }
                        }
                    }
                    true
                }
            }

            #[cfg(feature = "blas")]
            fn native_asum(input: Input<'_, Self>) -> Option<Self> {
                let len = input.layout.checked_elem_count().ok()?;
                if len == 0 {
                    return Some(0.0);
                }
                let step = if len == 1 || input.layout.is_contiguous() {
                    1
                } else if input.layout.dims().len() == 1 && input.layout.stride()[0] > 0 {
                    input.layout.stride()[0]
                } else {
                    return None;
                };
                let (len, step) = (
                    CBlasInt::try_from(len).ok()?,
                    CBlasInt::try_from(step).ok()?,
                );
                // SAFETY: Input::new validated the whole span; increments
                // positive and both integers fit the native ABI.
                Some(unsafe { $asum(len, input.ptr(), step) })
            }

            #[cfg(feature = "blas")]
            fn native_gram(input: Input<'_, Self>, output: &mut [Self], transpose: bool) -> bool {
                let Some((stored_transpose, lda)) = matrix(input.layout) else {
                    return false;
                };
                let rows = input.layout.dims()[0];
                let cols = input.layout.dims()[1];
                let (n, k) = if transpose {
                    (cols, rows)
                } else {
                    (rows, cols)
                };
                let (Ok(n), Ok(k)) = (CBlasInt::try_from(n), CBlasInt::try_from(k)) else {
                    return false;
                };
                let trans = if (matches!(stored_transpose, CBlasTranspose::CBlasTrans)) ^ transpose
                {
                    CBlasTranspose::CBlasTrans
                } else {
                    CBlasTranspose::CBlasNoTrans
                };
                // SAFETY: matrix metadata, complete storage span, and output
                // size checked; the caller handles empty dimensions.
                unsafe {
                    $syrk(
                        CBlasLayout::CBlasRowMajor,
                        CBlasUplo::CblasUpper,
                        trans,
                        n,
                        k,
                        1.0,
                        input.ptr(),
                        lda,
                        0.0,
                        output.as_mut_ptr(),
                        n,
                    )
                }
                true
            }

            #[cfg(feature = "blas")]
            fn native_symmetric(
                a: Input<'_, Self>,
                b: Input<'_, Self>,
                output: &mut [Self],
                upper: bool,
            ) -> bool {
                let Some((ta, lda)) = matrix(a.layout) else {
                    return false;
                };
                let Some((tb, ldb)) = matrix(b.layout) else {
                    return false;
                };
                let n = a.layout.dims()[0];
                let cols = b.layout.dims()[1];
                let (Ok(n), Ok(cols)) = (CBlasInt::try_from(n), CBlasInt::try_from(cols)) else {
                    return false;
                };
                let uplo = if upper ^ (matches!(ta, CBlasTranspose::CBlasTrans)) {
                    CBlasUplo::CblasUpper
                } else {
                    CBlasUplo::CblasLower
                };
                if cols == 1 {
                    let step = if n == 1 { 1 } else { b.layout.stride()[0] };
                    let Ok(step) = CBlasInt::try_from(step) else {
                        return false;
                    };
                    if step == 0 {
                        return false;
                    }
                    // SAFETY: square symmetric matrix, selected triangle,
                    // positive-stride input vector, and fresh output checked.
                    unsafe {
                        $symv(
                            CBlasLayout::CBlasRowMajor,
                            uplo,
                            n,
                            1.0,
                            a.ptr(),
                            lda,
                            b.ptr(),
                            step,
                            0.0,
                            output.as_mut_ptr(),
                            1,
                        )
                    }
                    return true;
                }
                if !matches!(tb, CBlasTranspose::CBlasNoTrans) {
                    return false;
                }
                // SAFETY: validated square A, row-major B and output spans,
                // leading dimensions, and checked ABI sizes.
                unsafe {
                    $symm(
                        CBlasLayout::CBlasRowMajor,
                        CBlasSide::CblasLeft,
                        uplo,
                        n,
                        cols,
                        1.0,
                        a.ptr(),
                        lda,
                        b.ptr(),
                        ldb,
                        0.0,
                        output.as_mut_ptr(),
                        cols,
                    )
                }
                true
            }

            #[cfg(feature = "blas")]
            fn native_triangular(
                a: Input<'_, Self>,
                output: &mut [Self],
                cols: usize,
                upper: bool,
                unit: bool,
            ) -> bool {
                let Some((ta, lda)) = matrix(a.layout) else {
                    return false;
                };
                let (Ok(n), Ok(cols)) = (
                    CBlasInt::try_from(a.layout.dims()[0]),
                    CBlasInt::try_from(cols),
                ) else {
                    return false;
                };
                let uplo = if upper ^ (matches!(ta, CBlasTranspose::CBlasTrans)) {
                    CBlasUplo::CblasUpper
                } else {
                    CBlasUplo::CblasLower
                };
                let diagonal = if unit {
                    CBlasDiag::CblasUnit
                } else {
                    CBlasDiag::CblasNonUnit
                };
                if cols == 1 {
                    // SAFETY: validated matrix and owned contiguous vector;
                    // transpose/triangle flags describe the physical matrix.
                    unsafe {
                        $trsv(
                            CBlasLayout::CBlasRowMajor,
                            uplo,
                            ta,
                            diagonal,
                            n,
                            a.ptr(),
                            lda,
                            output.as_mut_ptr(),
                            1,
                        )
                    }
                    return true;
                }
                // SAFETY: square triangular A, checked non-zero diagonal
                // unless unit, validated spans, and exclusive fresh output.
                unsafe {
                    $trsm(
                        CBlasLayout::CBlasRowMajor,
                        CBlasSide::CblasLeft,
                        uplo,
                        ta,
                        diagonal,
                        n,
                        cols,
                        1.0,
                        a.ptr(),
                        lda,
                        output.as_mut_ptr(),
                        cols,
                    )
                }
                true
            }

            #[cfg(feature = "blas")]
            unsafe fn native_product(
                product: &Product<'_, Self>,
                output: *mut Self,
                alpha: Self,
                beta: Self,
            ) -> bool {
                let Product { lhs, rhs, m, n, k } = *product;
                let (Some((ta, lda)), Some((tb, ldb)), Ok(m), Ok(n), Ok(k)) = (
                    matrix(lhs.layout),
                    matrix(rhs.layout),
                    CBlasInt::try_from(m),
                    CBlasInt::try_from(n),
                    CBlasInt::try_from(k),
                ) else {
                    return false;
                };
                if n == 1 {
                    let step = if k == 1 { 1 } else { rhs.layout.stride()[0] };
                    let Ok(step) = CBlasInt::try_from(step) else {
                        return false;
                    };
                    if step == 0 {
                        return false;
                    }
                    let (rows, cols) = if matches!(ta, CBlasTranspose::CBlasNoTrans) {
                        (m, k)
                    } else {
                        (k, m)
                    };
                    // SAFETY: validated matrix span, positive vector stride,
                    // checked ABI sizes, and exactly m output elements.
                    unsafe {
                        $gemv(
                            CBlasLayout::CBlasRowMajor,
                            ta,
                            rows,
                            cols,
                            alpha,
                            lhs.ptr(),
                            lda,
                            rhs.ptr(),
                            step,
                            beta,
                            output,
                            1,
                        )
                    }
                    return true;
                }
                // SAFETY: checked input spans and shapes, non-zero dimensions,
                // valid leading dimensions, exclusive output, and checked ABI sizes.
                unsafe {
                    $gemm(
                        CBlasLayout::CBlasRowMajor,
                        ta,
                        tb,
                        m,
                        n,
                        k,
                        alpha,
                        lhs.ptr(),
                        lda,
                        rhs.ptr(),
                        ldb,
                        beta,
                        output,
                        n,
                    );
                }
                true
            }

            #[cfg(feature = "blas")]
            fn native_outer(
                x: Input<'_, Self>,
                y: Input<'_, Self>,
                output: &mut [Self],
                alpha: Self,
            ) -> bool {
                let m = x.layout.dims()[0];
                let n = y.layout.dims()[0];
                let xs = if m <= 1 { 1 } else { x.layout.stride()[0] };
                let ys = if n <= 1 { 1 } else { y.layout.stride()[0] };
                if xs == 0 || ys == 0 {
                    return false;
                }
                let (Ok(m), Ok(n), Ok(xs), Ok(ys)) = (
                    CBlasInt::try_from(m),
                    CBlasInt::try_from(n),
                    CBlasInt::try_from(xs),
                    CBlasInt::try_from(ys),
                ) else {
                    return false;
                };
                // SAFETY: rank-1 input spans validated, dimensions positive,
                // increments positive, output fresh and exactly m*n elements.
                unsafe {
                    $ger(
                        CBlasLayout::CBlasRowMajor,
                        m,
                        n,
                        alpha,
                        x.ptr(),
                        xs,
                        y.ptr(),
                        ys,
                        output.as_mut_ptr(),
                        n,
                    )
                }
                true
            }

            #[cfg(feature = "blas")]
            fn native_axpy(output: &mut [Self], x: Input<'_, Self>, alpha: Self) -> bool {
                let Some((n, inc)) = extensions::vector(x) else {
                    return false;
                };
                // SAFETY: caller provides matching logical lengths and a
                // validated positive-stride input. Exclusive output ownership
                // rules out input aliasing.
                unsafe { $axpy(n, alpha, x.ptr(), inc, output.as_mut_ptr(), 1) }
                true
            }

            #[cfg(feature = "blas")]
            fn native_scale(output: &mut [Self], alpha: Self) -> bool {
                let Ok(n) = CBlasInt::try_from(output.len()) else {
                    return false;
                };
                // SAFETY: the entire mutable contiguous slice is owned.
                unsafe { $scal(n, alpha, output.as_mut_ptr(), 1) }
                true
            }
        }
    };
}

impl_float!(
    f32,
    cblas_sgemm,
    cblas_sgemv,
    cblas_sger,
    cblas_saxpy,
    cblas_sscal,
    cblas_sasum,
    cblas_ssyrk,
    cblas_ssymm,
    cblas_ssymv,
    cblas_strsm,
    cblas_strsv
);
impl_float!(
    f64,
    cblas_dgemm,
    cblas_dgemv,
    cblas_dger,
    cblas_daxpy,
    cblas_dscal,
    cblas_dasum,
    cblas_dsyrk,
    cblas_dsymm,
    cblas_dsymv,
    cblas_dtrsm,
    cblas_dtrsv
);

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
