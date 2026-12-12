use rivet_core::{DType, Device, Generator, RandomKey, Result, Tensor};

const CPU: Device = Device::Cpu;

#[test]
fn logical_children_replay_existing_streams() -> Result<()> {
    let key = RandomKey::new(u64::MAX);
    let parent = Generator::new(key.state());
    assert!(key.split(0)?.is_empty());
    assert!(key.split(usize::MAX).is_err());
    let keys = key.split(3)?;
    assert_eq!(keys, key.split(5)?[..3]);
    assert_ne!(keys[0], keys[1]);
    for (i, child) in keys.iter().enumerate() {
        let i = i as u64;
        assert_eq!(*child, key.fold_in(i));
        assert_eq!(child.state(), parent.fork(i).state());
        for dtype in [DType::F32, DType::F64] {
            let expected = Tensor::rand([2, 3], dtype, &CPU, &mut parent.fork(i))?;
            let normal = Tensor::randn([2, 3], dtype, &CPU, &mut parent.fork(i))?;
            for _ in 0..2 {
                for (got, want) in [
                    (child.uniform([2, 3], dtype, &CPU)?, &expected),
                    (child.normal([2, 3], dtype, &CPU)?, &normal),
                ] {
                    assert_eq!(got.dtype(), dtype);
                    assert_eq!(got.dims(), [2, 3]);
                    assert_eq!(
                        got.to_dtype(DType::F64)?.to_vec::<f64>()?,
                        want.to_dtype(DType::F64)?.to_vec::<f64>()?
                    );
                }
            }
        }
    }
    assert!(key.uniform((), DType::I32, &CPU).is_err());
    assert_eq!(key.normal([0, 3], DType::F32, &CPU)?.dims(), [0, 3]);
    assert_eq!(parent.state(), u64::MAX);
    assert_eq!(key.state(), u64::MAX);
    Ok(())
}

#[cfg(feature = "autograd")]
#[test]
fn nested_streams_match_outer_to_inner_folds_and_checkpoint_replay() -> Result<()> {
    use rivet_core::autograd::{
        VmapOptions,
        VmapRandomness::{Different, Same},
        checkpoint, vmap, vmap_with,
    };
    let key = RandomKey::new(725);
    let options = |randomness| VmapOptions {
        randomness,
        ..Default::default()
    };
    let x = Tensor::ones([2, 3, 4], DType::F64, &CPU)?;
    assert!(vmap(|_| key.normal(4, DType::F64, &CPU))(&x).is_err());
    for outer in [Same, Different] {
        for inner in [Same, Different] {
            let input = x.require_grad()?;
            let values = vmap_with(
                |a| {
                    vmap_with(
                        |b| checkpoint(move |t| t.mul(&key.normal(4, DType::F64, &CPU)?), &b[0]),
                        a,
                        &options(inner),
                    )
                },
                std::slice::from_ref(&input),
                &options(outer),
            )?;
            values.sum_all()?.backward()?;
            let gradient = input.grad()?.unwrap().to_vec::<f64>()?;
            let mut expected = vec![];
            for i in 0..2 {
                let row = if outer == Same { key } else { key.fold_in(i) };
                for j in 0..3 {
                    let child = if inner == Same { row } else { row.fold_in(j) };
                    expected.extend(child.normal(4, DType::F64, &CPU)?.to_vec::<f64>()?);
                }
            }
            assert_eq!(values.detach().to_vec::<f64>()?, expected);
            assert_eq!(gradient, expected);
        }
    }
    Ok(())
}
