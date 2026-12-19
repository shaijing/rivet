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
    assert!(std::ptr::eq(y[0].spec(), &exe.outputs()[0]));
    assert!(std::ptr::eq(y[0].spec(), z[0].spec()));
    drop((client, exe, y));
    assert_eq!(z[0].spec(), x.spec());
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

#[test]
fn typed_cpu_custom_call() -> Result<()> {
    use rivet_pjrt::ffi::*;
    struct Answer;
    impl CpuHandler for Answer {
        const NAME: &'static str = "rivet_test_answer";
        fn execute(frame: &FfiCallFrame<'_>) -> std::result::Result<(), FfiError> {
            let FfiOutput::Buffer { buffer } = frame.output(0)?;
            if buffer.element_type() != FfiBufferType::I32 || buffer.rank() != 0 {
                return Err(FfiError::invalid_argument("expected scalar i32"));
            }
            // SAFETY: PJRT provided one writable CPU i32 result.
            unsafe { buffer.data().cast::<i32>().write(42) };
            Ok(())
        }
    }
    let client = PjrtClient::cpu()?;
    client.register_cpu_handler::<Answer>()?;
    let exe=client.compile_stablehlo(r#"module {
      func.func @main() -> tensor<i32> {
        %x = stablehlo.custom_call @rivet_test_answer() {api_version = 4 : i32, backend_config = {}} : () -> tensor<i32>
        return %x : tensor<i32>
      }
    }"#)?;
    assert_eq!(exe.run_buffers(&[])?[0].to_bytes()?, 42i32.to_ne_bytes());
    Ok(())
}

#[cfg(feature = "cuda-13")]
#[test]
#[ignore = "requires CUDA PJRT"]
fn typed_cuda_custom_call() -> Result<()> {
    use std::sync::atomic::{AtomicBool, Ordering};

    use rivet_pjrt::ffi::*;
    static RAN: AtomicBool = AtomicBool::new(false);
    struct Probe;
    impl CudaHandler for Probe {
        const NAME: &'static str = "rivet_test_stream";
        fn execute(_f: &FfiCallFrame<'_>, stream: FfiStream) -> std::result::Result<(), FfiError> {
            if stream.is_null() {
                return Err(FfiError::invalid_argument("missing CUDA stream"));
            }
            RAN.store(true, Ordering::Relaxed);
            Ok(())
        }
    }
    let client = PjrtClient::cuda(0)?;
    assert!(matches!(
        PjrtClient::cpu()?.register_cuda_handler::<Probe>(),
        Err(Error::Signature(_))
    ));
    client.register_cuda_handler::<Probe>()?;
    let exe=client.compile_stablehlo(r#"module {
        func.func @main(%x: tensor<i32>) -> tensor<i32> {
            stablehlo.custom_call @rivet_test_stream() {api_version = 4 : i32, backend_config = {}, has_side_effect = true} : () -> ()
            return %x : tensor<i32>
        }
    }"#)?;
    let x = client.put_bytes(&42i32.to_ne_bytes(), exe.inputs()[0].clone())?;
    assert_eq!(exe.run_buffers(&[x])?[0].to_bytes()?, 42i32.to_ne_bytes());
    assert!(RAN.load(Ordering::Relaxed));
    Ok(())
}
