#![cfg(feature = "tensor-io")]

use std::collections::BTreeMap;

use rivet_core::{DType, Device, Tensor};

#[test]
fn archive_roundtrip() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("data");
    let t = Tensor::arange(0i32, 24, &Device::Cpu)?
        .reshape([4, 6])?
        .narrow(0, 1, 2)?
        .transpose(0, 1)?;
    t.write_npy(&path)?;
    let bytes = std::fs::read(&path)?;
    for len in 0..bytes.len() {
        assert!(Tensor::from_npy_bytes(&bytes[..len]).is_err());
    }
    let loaded = Tensor::read_npy(&path)?;
    assert_eq!(loaded.dims(), [6, 2]);
    assert_eq!(loaded.to_vec::<i32>()?, t.to_vec::<i32>()?);
    let mut entries = BTreeMap::from([("crop".into(), t.to_dtype(DType::F16)?)]);
    for compressed in [true, false] {
        Tensor::write_npz(&path, &entries, compressed)?;
        let x = Tensor::read_npz(&path)?;
        assert_eq!(x["crop"].dtype(), DType::F16);
        assert_eq!(
            x["crop"].to_dtype(DType::I32)?.to_vec::<i32>()?,
            t.to_vec::<i32>()?
        );
    }
    entries.insert("bf".into(), t.to_dtype(DType::BF16)?);
    Tensor::write_safetensors(&path, &entries)?;
    let x = Tensor::read_safetensors(&path)?;
    assert_eq!(x["bf"].dtype(), DType::BF16);
    assert_eq!(
        x["bf"].to_dtype(DType::I32)?.to_vec::<i32>()?,
        t.to_vec::<i32>()?
    );
    assert!(entries["bf"].write_npy(&path).is_err());
    assert!(Tensor::read_safetensors(&path).is_ok());
    Ok(())
}
