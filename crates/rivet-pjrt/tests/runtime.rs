use rivet_pjrt::{BufferSpec, Error, PjrtClient, PjrtDType, PjrtDevice, Result};

const MODULE: &str = r#"
module {
  func.func @main(%a: tensor<2xi32>) -> tensor<2xi32> {
    %v = stablehlo.add %a, %a : tensor<2xi32>
    return %v : tensor<2xi32>
  }
}
"#;

fn check(client: PjrtClient, device: PjrtDevice) -> Result<()> {
    let exe = client.compile_stablehlo(MODULE)?;
    assert_eq!(exe.device(), device);
    let spec = BufferSpec {
        dims: vec![2],
        dtype: PjrtDType::I32,
    };
    assert_eq!(exe.inputs(), std::slice::from_ref(&spec));
    assert_eq!(exe.outputs(), exe.inputs());
    assert!(matches!(
        client.put_bytes(&[1], spec.clone()),
        Err(Error::ByteLength { .. })
    ));
    let bytes = |a: i32, b: i32| [a.to_ne_bytes(), b.to_ne_bytes()].concat();
    let x = client.put_bytes(&bytes(-2, 3), spec)?;
    let y = exe.run_buffers(std::slice::from_ref(&x))?;
    let z = exe.run_buffers(&y)?;
    drop((client, exe, y));
    assert_eq!(z[0].device(), device);
    assert_eq!(z[0].to_bytes()?, bytes(-8, 12));
    assert_eq!(x.to_bytes()?, bytes(-2, 3));
    Ok(())
}

#[test]
fn cpu() -> Result<()> {
    check(PjrtClient::cpu()?, PjrtDevice::Cpu)
}

#[test]
fn rejects_overflow() {
    let spec = BufferSpec {
        dims: vec![usize::MAX, 2],
        dtype: PjrtDType::F64,
    };
    assert!(matches!(spec.byte_len(), Err(Error::Signature(_))));
}

#[cfg(feature = "cuda-13")]
#[test]
#[ignore = "requires a CUDA 13 device and PJRT plugin"]
fn cuda() -> Result<()> {
    check(PjrtClient::cuda(0)?, PjrtDevice::Cuda(0))
}
