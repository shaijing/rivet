//! Keep this example in sync with test_compiled_loss_and_gradient in test_xla.py.

use rivet_core::{Device, Tensor, make_ir, value_and_grad};
use rivet_xla::{Result, XlaClient};

fn check_loss_and_gradient(client: XlaClient) -> Result<()> {
    let w = Tensor::from_vec(vec![1f32, 2., -1., 0., 0.5, -1.], (3, 2), &Device::Cpu)?;
    let x = Tensor::from_vec(vec![1f32, 2., 3., -2., 1., 0.], (2, 3), &Device::Cpu)?;
    let loss = |t: &Tensor| t.matmul(&w)?.square()?.sum_all();
    let program = make_ir(
        |xs| value_and_grad(loss, &xs[0]),
        std::slice::from_ref(x.spec()),
    )?;
    let executables = [
        client.compile(&program)?,
        client.compile_frozen(&program.freeze()?)?,
        client.compile_stablehlo(&program.stablehlo_ir()?)?,
    ];
    drop(program);

    // L = ||XW||² and dL/dX = 2(XW)Wᵀ. These values are exact in f32.
    let gradient = [-3f32, -1., 2.5, -22., 6., 5.];
    for (input, sign) in [(x.clone(), 1.), (x.neg()?, -1.)] {
        let (value, grad) = value_and_grad(loss, &input)?;
        assert_eq!(value.to_vec0::<f32>()?, 26.25);
        assert_eq!(grad.to_vec::<f32>()?, gradient.map(|v| sign * v));
        for exe in &executables {
            let ys = exe.run(std::slice::from_ref(&input))?;
            assert_eq!(ys.len(), 2);
            assert_eq!(ys[0].spec(), value.spec());
            assert_eq!(ys[1].spec(), grad.spec());
            assert_eq!(ys[0].to_vec0::<f32>()?, 26.25);
            assert_eq!(ys[1].to_vec::<f32>()?, gradient.map(|v| sign * v));
        }
    }
    Ok(())
}

#[test]
fn cpu_loss_and_gradient() -> Result<()> {
    check_loss_and_gradient(XlaClient::cpu()?)
}

#[cfg(feature = "cuda-13")]
#[test]
fn cuda_loss_and_gradient() -> Result<()> {
    if XlaClient::cuda_device_count()? == 0 {
        return Ok(());
    }
    check_loss_and_gradient(XlaClient::cuda(0)?)
}
