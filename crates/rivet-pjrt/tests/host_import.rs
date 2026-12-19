use rivet_host::{AlignedBuffer, HostBuffer};
use rivet_pjrt::{BufferSpec, PjrtClient, PjrtDType};
use std::sync::Arc;
#[test]
fn import_and_pin() -> rivet_pjrt::Result<()> {
    let client = PjrtClient::cpu()?;
    let data = Arc::new(HostBuffer::from(
        AlignedBuffer::from_slice(&[1i32, 2, 3, 4]).unwrap(),
    ));
    let ptr = data.base_ptr();
    let buffer = client.import_host_buffer(
        data,
        BufferSpec {
            dims: vec![2, 2],
            dtype: PjrtDType::I32,
        },
    )?;
    assert_eq!(buffer.cpu_bytes()?.as_ptr(), ptr);
    let clone = buffer.clone();
    assert_eq!(clone.cpu_bytes()?.as_ptr(), ptr);
    drop(buffer);
    assert_eq!(clone.cpu_bytes()?, clone.to_bytes()?);
    Ok(())
}
