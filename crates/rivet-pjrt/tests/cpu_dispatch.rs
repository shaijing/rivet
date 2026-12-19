// Separate integration test binary because the CPU client is process-wide.
use rivet_pjrt::{PjrtClient, Result};

#[test]
fn synchronous_cpu_dispatch() -> Result<()> {
    PjrtClient::set_cpu_async_dispatch(false)?;
    let client = PjrtClient::cpu()?;
    PjrtClient::set_cpu_async_dispatch(false)?;
    assert!(PjrtClient::set_cpu_async_dispatch(true).is_err());

    let exe = client.compile_stablehlo(
        r#"module {
            func.func @main(%x: tensor<4096xf32>) -> tensor<4096xf32> {
                %y = stablehlo.multiply %x, %x : tensor<4096xf32>
                return %y : tensor<4096xf32>
            }
        }"#,
    )?;
    let x = client.put_bytes(&2f32.to_ne_bytes().repeat(4096), exe.inputs()[0].clone())?;
    x.block_until_ready()?;
    let y = exe.run_buffers(&[x])?;
    assert!(y[0].is_ready()?);
    assert_eq!(y[0].to_bytes()?, 4f32.to_ne_bytes().repeat(4096));
    Ok(())
}
