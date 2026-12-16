//! Gram, symmetric and triangular matrix operations.
use super::*;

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
