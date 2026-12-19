//! Matrix products and vector updates.
use super::*;

// Production uses BLAS only for matrix-vector products. Benchmarks can
// force either implementation independently of the production policy.
#[derive(Clone, Copy)]
enum ProductKernel {
    Auto,
    #[cfg(feature = "bench-internals")]
    Gemm,
    #[cfg(feature = "bench-internals")]
    Blas,
    #[cfg(feature = "bench-internals")]
    Scalar,
}

impl ProductKernel {
    fn use_blas(self, columns: usize) -> bool {
        match self {
            Self::Auto => columns == 1,
            #[cfg(feature = "bench-internals")]
            Self::Gemm | Self::Scalar => false,
            #[cfg(feature = "bench-internals")]
            Self::Blas => true,
        }
    }
}

#[test]
fn default_blas_dispatch_is_limited_to_gemv() {
    assert!(ProductKernel::Auto.use_blas(1));
    for columns in [2, 128, 1024] {
        assert!(!ProductKernel::Auto.use_blas(columns));
    }
    #[cfg(feature = "bench-internals")]
    {
        assert!(ProductKernel::Blas.use_blas(128));
        assert!(!ProductKernel::Gemm.use_blas(1));
    }
}

pub(crate) fn addmm<T: LinearFloat>(
    lhs: Input<'_, T>,
    rhs: Input<'_, T>,
    add: Option<Input<'_, T>>,
    alpha: f64,
    beta: f64,
) -> Result<AlignedBuffer<T>> {
    let kernel = ProductKernel::Auto;
    #[cfg(feature = "bench-internals")]
    let kernel = match (add.is_none(), crate::bench::MATMUL_KERNEL.get()) {
        (true, crate::bench::MatmulKernel::Blas) => ProductKernel::Blas,
        (true, crate::bench::MatmulKernel::Scalar) => ProductKernel::Scalar,
        _ => kernel,
    };
    addmm_impl(lhs, rhs, add, alpha, beta, kernel)
}

#[cfg(feature = "bench-internals")]
pub(crate) fn matmul_gemm<T: LinearFloat>(
    lhs: Input<'_, T>,
    rhs: Input<'_, T>,
) -> Result<AlignedBuffer<T>> {
    addmm_impl(lhs, rhs, None, 1.0, 0.0, ProductKernel::Gemm)
}

#[cfg(feature = "bench-internals")]
pub(crate) fn matmul_blas<T: LinearFloat>(
    lhs: Input<'_, T>,
    rhs: Input<'_, T>,
) -> Result<AlignedBuffer<T>> {
    addmm_impl(lhs, rhs, None, 1.0, 0.0, ProductKernel::Blas)
}

fn addmm_impl<T: LinearFloat>(
    lhs: Input<'_, T>,
    rhs: Input<'_, T>,
    add: Option<Input<'_, T>>,
    alpha: f64,
    beta: f64,
    kernel: ProductKernel,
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
                    kernel,
                    gemm::Parallelism::Rayon(0),
                )
            })
        } {
            output.extend_repeated(zero, len)?;
            let mut output = output.finish()?;
            scalar_product(&product, output.as_mut_slice(), alpha, zero);
            return Ok(output);
        }
        return output.finish().map_err(Into::into);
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
        Input::new(vector.values, rhs_layout.as_ref())?,
        Some(Input::new(add.values, add_layout.as_ref())?),
        alpha,
        beta,
    )
}

pub(super) fn multiply<T: LinearFloat>(
    product: &Product<'_, T>,
    output: &mut [T],
    alpha: T,
) -> Result<()> {
    multiply_scaled(product, output, alpha, T::from_f64(1.0))
}

pub(super) fn multiply_scaled<T: LinearFloat>(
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
            ProductKernel::Auto,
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
    kernel: ProductKernel,
    parallelism: gemm::Parallelism,
) -> bool {
    // Decline the optimized paths so the caller runs scalar_product.
    #[cfg(feature = "bench-internals")]
    if matches!(kernel, ProductKernel::Scalar) {
        return false;
    }
    if kernel.use_blas(product.n) && unsafe { T::native_product(product, output, alpha, beta) } {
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
    if T::native_scale(output, alpha) {
        return;
    }
    for value in output {
        *value = *value * alpha
    }
}

pub(crate) fn norm_l1<T: LinearFloat>(input: Input<'_, T>) -> Result<AlignedBuffer<T>> {
    if let Some(value) = T::native_asum(input) {
        return AlignedBuffer::from_slice(&[value]).map_err(Into::into);
    }
    let mut sum = 0.0;
    for offset in input.layout.strided_index() {
        sum += input.values[offset].to_f64().abs();
    }
    AlignedBuffer::from_slice(&[T::from_f64(sum)]).map_err(Into::into)
}
