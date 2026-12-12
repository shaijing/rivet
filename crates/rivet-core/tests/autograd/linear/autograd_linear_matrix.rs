#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{TensorSpec, linearize_many, make_ir},
};

fn sequence(len: usize, offset: usize) -> Vec<f64> {
    (0..len).map(|i| ((i + offset) % 7) as f64 - 3.).collect()
}

fn check(t: &Tensor, dims: &[usize], dtype: DType, expected: &[f64]) -> Result<()> {
    assert_eq!(t.dims(), dims);
    assert_eq!(t.dtype(), dtype);
    assert_eq!(t.to_dtype(DType::F64)?.to_vec::<f64>()?, expected);
    Ok(())
}

#[test]
fn both_product_terms_and_shared_output_views() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        for (left, right, out, batches_a, batches_b, m, n) in [
            (vec![3], vec![3], vec![], 1, 1, 1, 1),
            (vec![3], vec![3, 4], vec![4], 1, 1, 1, 4),
            (vec![2, 3], vec![3], vec![2], 1, 1, 2, 1),
            (vec![2, 3], vec![3, 4], vec![2, 4], 1, 1, 2, 4),
            (vec![3], vec![3, 3, 4], vec![3, 4], 1, 3, 1, 4),
            (vec![2, 2, 3], vec![3], vec![2, 2], 2, 1, 2, 1),
            (
                vec![2, 1, 2, 3],
                vec![1, 3, 3, 4],
                vec![2, 3, 2, 4],
                2,
                3,
                2,
                4,
            ),
        ] {
            let count = batches_a * batches_b * m * n;
            let rows = if count == 1 { 1 } else { 2 };
            let cols = count / rows;
            let tensor = |data: &[f64], dims: &[usize]| {
                Tensor::from_vec(data.to_vec(), dims.to_vec(), &Device::Cpu)?.to_dtype(dtype)
            };
            let a = sequence(batches_a * m * 3, 0);
            let b = sequence(batches_b * 3 * n, 1);
            let da = sequence(a.len(), 2);
            let db = sequence(b.len(), 3);
            let g = sequence(count, 4);
            let h = sequence(count, 5);
            let inputs = [tensor(&a, &left)?, tensor(&b, &right)?];
            let ds = [tensor(&da, &left)?, tensor(&db, &right)?];
            let seeds = [tensor(&g, &out)?, tensor(&h, &[cols, rows])?];

            // Enumerate scalar products directly, including repeated uses
            // of a broadcast batch and both cotangents of the shared result.
            let mut dy = vec![0.; count];
            let mut view = vec![0.; count];
            let mut ga = vec![0.; a.len()];
            let mut gb = vec![0.; b.len()];
            for t in 0..count {
                let batch = t / (m * n);
                let row = t / n % m;
                let col = t % n;
                let p = t % cols * rows + t / cols;
                for k in 0..3 {
                    let i = (batch / batches_b * m + row) * 3 + k;
                    let j = (batch % batches_b * 3 + k) * n + col;
                    dy[t] += da[i] * b[j] + a[i] * db[j];
                    ga[i] += (g[t] + h[p]) * b[j];
                    gb[j] += (g[t] + h[p]) * a[i];
                }
                view[p] = dy[t];
            }

            let (_, push) = linearize_many(
                |x| {
                    let y = x[0].broadcast_matmul(&x[1])?;
                    let view = y.reshape([rows, cols])?.permute(&[1, 0])?;
                    Ok(vec![y, view])
                },
                &inputs,
            )?;
            let pair = make_ir(
                |x| {
                    let y = x[0].matmul(&x[1])?;
                    let view = y.reshape([rows, cols])?.permute(&[1, 0])?;
                    Ok(vec![y, view])
                },
                &inputs.each_ref().map(TensorSpec::of),
            )?
            .linearize()?;
            for map in [push.verified()?, pair.run(&inputs)?.1] {
                let transpose = map.transpose()?;
                let gradients = transpose.apply(&seeds)?;
                check(&gradients[0], &left, dtype, &ga)?;
                check(&gradients[1], &right, dtype, &gb)?;
                for forward in [map, transpose.transpose()?] {
                    let result = forward.apply(&ds)?;
                    check(&result[0], &out, dtype, &dy)?;
                    check(&result[1], &[cols, rows], dtype, &view)?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn distinct_views_charge_their_shared_allocation_once() -> Result<()> {
    let base = Tensor::ones((6, 2), DType::F64, &Device::Cpu)?;
    let a = base.narrow(0, 0, 2)?;
    let b = base.narrow(0, 2, 2)?;
    let store = base.weak_storage();
    let pair = make_ir(
        |x| Ok(vec![x[0].matmul(&x[1])?]),
        &[TensorSpec::of(&a), TensorSpec::of(&b)],
    )?
    .linearize()?;
    let (_, map) = pair.run(&[a, b])?;
    drop(base);
    let reverse = map.transpose()?;
    assert_eq!(map.residuals().len(), 2);
    assert_eq!(map.residual_bytes(), 96);
    drop(map);
    assert_eq!(reverse.residual_bytes(), 96);
    drop(reverse);
    assert!(store.upgrade().is_none());
    Ok(())
}
