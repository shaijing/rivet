//! Gram, symmetric and triangular matrix operations.

use crate::linalg::*;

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
    if !T::native_gram(input, output, transpose) {
        let transposed = Layout::transposed(input.layout)?;
        let transposed = Input::new(input.values, transposed.as_ref())?;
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
