use rivet_core::{
    Device, Result, Tensor, TransformContext,
    VmapAxes::{All, Each},
    VmapOptions, make_ir, vmap, vmap_with_options,
};

#[test]
fn default_map_is_one_callback_and_one_ir_operation() -> Result<()> {
    let x = Tensor::arange(0i32, 6, &Device::Cpu)?.reshape((2, 3))?;
    let mut calls = 0;
    let y = vmap(
        |sample| {
            calls += 1;
            assert_eq!(sample.dims(), [3]);
            sample.neg()
        },
        &x,
    )?;
    assert_eq!(calls, 1);
    assert_eq!(y.to_vec::<i32>()?, [0, -1, -2, -3, -4, -5]);
    let ir = make_ir(
        |xs| vmap(Tensor::neg, &xs[0]),
        std::slice::from_ref(x.spec()),
    )?;
    assert_eq!(ir.stablehlo_ir()?.matches("stablehlo.negate").count(), 1);
    Ok(())
}

#[test]
fn signed_axes_and_shared_input_output() -> Result<()> {
    let x = Tensor::arange(0i32, 6, &Device::Cpu)?.reshape((2, 3))?;
    let bias = Tensor::from_slice(&[10i32, 20], 2, &Device::Cpu)?;
    let options = VmapOptions {
        in_axes: Each(vec![Some(-1), None]),
        out_axes: Each(vec![Some(-1), None, Some(0)]),
        axis_size: Some(3),
    };
    let (sum, shared, repeated) = vmap_with_options(
        |(v, b)| Ok((v.add(b)?, b.clone(), b.clone())),
        &(x, bias),
        &options,
    )?;
    assert_eq!(sum.dims(), [2, 3]);
    assert_eq!(sum.to_vec::<i32>()?, [10, 11, 12, 23, 24, 25]);
    assert_eq!(shared.dims(), [2]);
    assert_eq!(repeated.dims(), [3, 2]);
    assert_eq!(repeated.to_vec::<i32>()?, [10, 20, 10, 20, 10, 20]);
    Ok(())
}

#[test]
fn no_mapped_inputs_and_validation() -> Result<()> {
    let x = Tensor::from_slice(&[1i32, 2], 2, &Device::Cpu)?;
    let mut options = VmapOptions {
        in_axes: All(None),
        out_axes: All(Some(1)),
        axis_size: None,
    };
    assert!(vmap_with_options(Tensor::neg, &x, &options).is_err());
    options.axis_size = Some(0);
    assert_eq!(vmap_with_options(Tensor::neg, &x, &options)?.dims(), [2, 0]);
    options.in_axes = All(Some(0));
    assert!(vmap_with_options(Tensor::neg, &x, &options).is_err());
    options.axis_size = None;
    options.out_axes = All(None);
    assert!(vmap_with_options(Tensor::neg, &x, &options).is_err());
    assert_eq!(TransformContext::depth(), 0);
    Ok(())
}
