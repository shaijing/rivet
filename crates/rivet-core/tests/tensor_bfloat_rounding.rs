//! Preserve all F32 rounding bits when narrowing directly to BF16.
use rivet_core::{DType, Device, Result, Tensor};

#[test]
fn bfloat16_rounds_near_halfway_values_consistently_across_layouts() -> Result<()> {
    // The first midpoint has an even lower neighbor, the second an odd one.
    let values = [
        0x3f80_7fff,
        0x3f80_8000,
        0x3f80_8001,
        0x3f81_7fff,
        0x3f81_8000,
        0x3f81_8001,
    ]
    .map(f32::from_bits);
    let rounded = [
        0x3f80_0000,
        0x3f80_0000,
        0x3f81_0000,
        0x3f81_0000,
        0x3f82_0000,
        0x3f82_0000,
    ]
    .map(f32::from_bits);
    let x = Tensor::from_slice(&values, [2, 3], &Device::Cpu)?;
    let expected = Tensor::from_slice(&rounded, [2, 3], &Device::Cpu)?;
    for (source, target) in [
        (x.clone(), expected.clone()),
        (x.t()?, expected.t()?),
        (x.neg()?, expected.neg()?),
    ] {
        let result = source.to_dtype(DType::BF16)?.to_dtype(DType::F32)?;
        assert_eq!(result.to_vec::<f32>()?, target.to_vec::<f32>()?);
    }
    Ok(())
}
