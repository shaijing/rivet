#![cfg(feature = "autograd")]
use rivet_core::{
    DType, Device, RandomKey, Result, Tensor,
    autograd::{
        Primitive, TensorSpec,
        VmapRandomness::{Different, Same},
        make_ir,
    },
};

const CPU: Device = Device::Cpu;
const AXIS: &[Option<isize>] = &[Some(0)];

fn values(x: &Tensor) -> Result<Vec<f64>> {
    x.to_dtype(DType::F64)?.to_vec::<f64>()
}

#[test]
fn optimizer_keeps_draws_until_batch_axes_are_known() -> Result<()> {
    let key = RandomKey::new(1234);
    for dtype in [DType::F32, DType::F64] {
        let lane = make_ir(
            |a| Ok(vec![a[0].random_uniform(key)?, a[0].random_normal(key)?]),
            &[TensorSpec::new(4, dtype, CPU)?],
        )?
        .optimized()?;
        assert!(lane.vmap(3, AXIS, AXIS).is_err());
        for inner in [Same, Different] {
            let row = lane
                .vmap_with_randomness(3, AXIS, AXIS, inner)?
                .optimized()?;
            for outer in [Same, Different] {
                let batch = row
                    .vmap_with_randomness(2, AXIS, AXIS, outer)?
                    .optimized()?;
                let draws = batch
                    .instructions()
                    .iter()
                    .filter_map(|step| match &step.op {
                        Primitive::Random(draw) => Some(draw),
                        _ => None,
                    })
                    .collect::<Vec<_>>();
                assert_eq!(draws.len(), 2);
                for draw in draws {
                    assert_eq!(draw.key(), key);
                    assert_eq!(
                        draw.batch_rank(),
                        usize::from(inner == Different) + usize::from(outer == Different)
                    );
                    assert_eq!(draw.spec().dtype, dtype);
                }
                let output = batch.run(&[Tensor::zeros([2, 3, 4], dtype, &CPU)?])?;
                for i in 0..2 {
                    let parent = if outer == Same {
                        key
                    } else {
                        key.fold_in(i as u64)
                    };
                    for j in 0..3 {
                        let child = if inner == Same {
                            parent
                        } else {
                            parent.fold_in(j as u64)
                        };
                        let uniform = child.uniform(4, dtype, &CPU)?;
                        let normal = child.normal(4, dtype, &CPU)?;
                        assert_eq!(values(&output[0].get(i)?.get(j)?)?, values(&uniform)?);
                        assert_eq!(values(&output[1].get(i)?.get(j)?)?, values(&normal)?);
                    }
                }
            }
        }
        let empty = lane.vmap_with_randomness(0, AXIS, AXIS, Different)?;
        for result in empty.run(&[Tensor::zeros([0, 4], dtype, &CPU)?])? {
            assert_eq!(result.dims(), [0, 4]);
        }
    }
    Ok(())
}

#[test]
fn static_key_survives_compilation_and_transposition() -> Result<()> {
    let key = RandomKey::new(83);
    let p = make_ir(
        |a| Ok(vec![a[0].mul(&a[0].random_normal(key)?)?]),
        &[TensorSpec::new(2, DType::F64, CPU)?],
    )?
    .vmap_with_randomness(3, AXIS, AXIS, Different)?;
    let inputs = [Tensor::ones([3, 2], DType::F64, &CPU)?];
    let mut expected = vec![];
    for child in key.split(3)? {
        expected.extend(values(&child.normal(2, DType::F64, &CPU)?)?);
    }
    let compiled = p.compile()?;
    let (y, map) = p.linearize()?.run(&inputs)?;
    for output in [
        y,
        compiled.run(&inputs)?,
        map.apply(&inputs)?,
        map.transpose()?.apply(&inputs)?,
        map.transpose()?.transpose()?.apply(&inputs)?,
    ] {
        assert_eq!(values(&output[0])?, expected);
    }
    Ok(())
}

#[test]
fn eager_batch_of_compiled_calls_retains_each_stream_for_backward() -> Result<()> {
    use rivet_core::autograd::{VmapOptions, vmap_with};
    let key = RandomKey::new(539);
    let lane = make_ir(
        |a| Ok(vec![a[0].mul(&a[0].random_uniform(key)?)?]),
        &[TensorSpec::new(3, DType::F64, CPU)?],
    )?
    .compile()?;
    let x = Tensor::full(2f64, [5, 3], &CPU)?.require_grad()?;
    let y = vmap_with(
        |p| Ok(lane.run(p)?.remove(0)),
        std::slice::from_ref(&x),
        &VmapOptions {
            randomness: Different,
            ..Default::default()
        },
    )?;
    y.sum_all()?.backward()?;
    let dx = x.grad()?.unwrap();
    for i in 0..5 {
        let sample = key.fold_in(i as u64).uniform(3, DType::F64, &CPU)?;
        assert_eq!(values(&y.detach().get(i)?)?, values(&sample.add(&sample)?)?);
        assert_eq!(values(&dx.get(i)?)?, values(&sample)?);
    }
    Ok(())
}
