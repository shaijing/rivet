use std::sync::Arc;

use rivet_pjrt::{BufferSpec, Error, PjrtClient, PjrtDType, Result};

#[repr(align(64))]
struct Data([u8; 16]);

fn spec() -> BufferSpec {
    BufferSpec {
        dims: vec![16],
        dtype: PjrtDType::U8,
    }
}

#[test]
fn pin_clone_and_release() -> Result<()> {
    let client = PjrtClient::cpu()?;
    let data = Arc::new(Data([3; 16]));
    let weak = Arc::downgrade(&data);
    let ptr = data.0.as_ptr();
    let buffer = client.import_external_buffer(data, |x| &x.0, spec())?;
    assert_eq!(buffer.cpu_bytes()?.as_ptr(), ptr);
    let mut clone = buffer.clone();
    assert_eq!(clone.cpu_bytes()?.as_ptr(), ptr);
    drop(buffer);
    assert!(clone.is_unique());
    assert!(clone.cpu_bytes_mut().is_err());
    assert!(!clone.can_donate());
    assert_eq!(clone.cpu_bytes()?, clone.to_bytes()?);
    assert!(weak.upgrade().is_some());
    drop(clone);
    assert!(weak.upgrade().is_none());
    Ok(())
}

#[test]
fn validate_external_range() -> Result<()> {
    let client = PjrtClient::cpu()?;
    let data = Arc::new(Data([0; 16]));
    assert!(matches!(
        client.import_external_buffer(data.clone(), |x| &x.0[1..], spec()),
        Err(Error::ByteLength { .. })
    ));
    let mut view = spec();
    view.dims = vec![15];
    assert!(matches!(
        client.import_external_buffer(data.clone(), |x| &x.0[1..], view),
        Err(Error::Signature(_))
    ));
    let mut empty = spec();
    empty.dims = vec![0];
    let zero = client.import_external_buffer(data.clone(), |_| &[], empty)?;
    assert!(zero.cpu_bytes()?.is_empty());
    assert!(!zero.can_donate());
    assert_eq!(Arc::strong_count(&data), 1);
    Ok(())
}

#[test]
fn read_only_even_with_one_handle() -> Result<()> {
    let client = PjrtClient::cpu()?;
    let exe = client.compile_stablehlo(
        r#"module {
      func.func @main(%a: tensor<16xui8>) -> tensor<16xui8> {
        %v = stablehlo.add %a, %a : tensor<16xui8>
        return %v : tensor<16xui8>
      }
    }"#,
    )?;
    let make = || client.import_external_buffer(Arc::new(Data([7; 16])), |x| &x.0, spec());
    assert!(matches!(
        exe.run_buffers_donating(vec![make()?], &[0]),
        Err(Error::Donation(0))
    ));
    let mut owned = client.put_bytes(&[7; 16], spec())?;
    let snapshot = owned.clone();
    assert!(owned.cpu_bytes_mut().is_err());
    drop(snapshot);
    owned.cpu_bytes_mut()?[0] = 8;
    let weak = owned.downgrade();
    assert!(owned.cpu_bytes_mut().is_err());
    assert!(owned.is_unique());
    assert!(matches!(
        exe.run_buffers_donating(vec![owned], &[0]),
        Err(Error::Donation(0))
    ));
    assert!(weak.upgrade().is_none());
    let outputs = exe.run_buffers_donating(vec![make()?], &[])?;
    assert_eq!(outputs[0].cpu_bytes()?, [14; 16]);
    assert!(client.put_bytes(&[7; 16], spec())?.can_donate());
    Ok(())
}

#[test]
fn concurrent_clones_share_pin_and_weak_observers_guard_donation() -> Result<()> {
    let client = PjrtClient::cpu()?;
    let buffer = client.put_bytes(&[9; 16], spec())?;
    let view = buffer.clone();
    assert!(std::ptr::eq(view.spec(), buffer.spec()));
    let weak = view.downgrade();
    let threads: Vec<_> = (0..8)
        .map(|_| {
            let clone = view.clone();
            std::thread::spawn(move || {
                let data = clone.cpu_bytes().unwrap();
                assert_eq!(data, &[9; 16]);
                data.as_ptr().addr()
            })
        })
        .collect();
    drop(view);
    for thread in threads {
        assert_eq!(thread.join().unwrap(), buffer.cpu_bytes()?.as_ptr().addr());
    }
    assert!(buffer.is_unique());
    assert!(!buffer.can_donate());
    let reader = weak.upgrade().unwrap();
    drop(weak);
    assert!(!buffer.can_donate());
    drop(reader);
    assert!(buffer.can_donate());
    Ok(())
}
