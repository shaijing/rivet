//! This binary owns its process-wide eager cache counters.

use rivet_core::backend::xla::{clear_primitive_cache, primitive_cache_info};
use rivet_core::{Device, OpId, OpScalar, ParamKind, Result, Tensor};

#[test]
fn dynamic_coefficients_share_programs_and_preserve_values() -> Result<()> {
    for op in OpId::all() {
        let rule = op.primitive().param_rule;
        if let Some(binary) = rule.tensor_op() {
            assert_eq!(rule.kind(), ParamKind::Dynamic);
            assert!(binary.primitive().schema.inputs.accepts(2));
        }
    }
    let x = Tensor::from_slice(&[1i64, 2], 2, &Device::Cpu)?;
    clear_primitive_cache();
    for value in [0, i64::MAX, i64::MIN, -1, 19] {
        let v = OpScalar::I64(value).to_tensor(&Device::Cpu)?;
        assert_eq!(v.rank(), 0);
        let y = x.bitwise_xor_scalar(value)?;
        assert_eq!(y.to_vec::<i64>()?, [1 ^ value, 2 ^ value]);
        assert_eq!(y.to_vec::<i64>()?, x.bitwise_xor(&v)?.to_vec::<i64>()?);
    }
    let info = primitive_cache_info();
    assert_eq!((info.misses, info.hits), (1, 9));
    let y = Tensor::from_slice(&[-2f32, 2.], 2, &Device::Cpu)?;
    let mask = Tensor::from_slice(&[1u8, 0], 2, &Device::Cpu)?;
    clear_primitive_cache();
    for value in [0f32, 1., 2.] {
        let a = value as f64;
        assert_eq!(y.affine(a, -a)?.to_vec::<f32>()?, [-3. * value, value]);
        assert_eq!(
            y.powf(a)?.to_vec::<f32>()?,
            [(-2f32).powf(value), 2f32.powf(value)]
        );
        assert_eq!(y.leaky_relu(a)?.to_vec::<f32>()?, [-2. * value, 2.]);
        assert_eq!(y.clamp(-value, value)?.to_vec::<f32>()?, [-value, value]);
        assert_eq!(y.mask_fill(&mask, value)?.to_vec::<f32>()?, [value, 2.]);
        assert_eq!(
            y.rsub_scalar(value)?.to_vec::<f32>()?,
            [value + 2., value - 2.]
        );
        assert_eq!(
            y.gt_scalar(value)?.to_vec::<u8>()?,
            [0, u8::from(2. > value)]
        );
    }
    let info = primitive_cache_info();
    assert_eq!((info.misses, info.hits), (7, 14));
    assert_eq!(x.div_scalar(1i64)?.to_vec::<i64>()?, [1, 2]);
    assert!(x.div_scalar(0i64).is_err());
    assert_eq!(x.div_scalar(2i64)?.to_vec::<i64>()?, [0, 1]);
    assert!(x.bitwise_left_shift_scalar(-1i64).is_err());
    clear_primitive_cache();
    let short = x.narrow(0, 0, 1)?;
    for n in [0u32, 1, 3, u32::MAX] {
        assert_eq!(
            x.powi_scalar(n)?.to_vec::<i64>()?,
            [1, 2i64.wrapping_pow(n)]
        );
        let v = n as i64;
        assert_eq!(x.pad_constant(&[(1, 1)], v)?.to_vec::<i64>()?, [v, 1, 2, v]);
        assert_eq!(
            x.slice_fill(&[rivet_core::TensorIndex::Index(1)], v)?
                .to_vec::<i64>()?,
            [1, v]
        );
        assert_eq!(
            Tensor::stack_padded(&[&x, &short], &[2], v)?.to_vec::<i64>()?,
            [1, 2, 1, v]
        );
        let (padded, _) = Tensor::pad_sequence(&[&x, &short], v, rivet_core::PaddingSide::Left)?;
        assert_eq!(padded.to_vec::<i64>()?, [1, 2, v, 1]);
        assert_eq!(
            x.one_hot_fill(3, -1, v, -v, None)?.to_vec::<i64>()?,
            [-v, v, -v, -v, -v, v]
        );
    }
    let info = primitive_cache_info();
    assert_eq!((info.misses, info.hits), (6, 18));
    let special = Tensor::from_slice(
        &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
        3,
        &Device::Cpu,
    )?;
    let rhs = Tensor::from_slice(&[3i64, 2], 2, &Device::Cpu)?;
    clear_primitive_cache();
    for a in [0i64, 1, 2, 4] {
        let v = a as f64;
        assert_eq!(
            special.nan_to_num(v, None, Some(-v))?.to_vec::<f32>()?,
            [v as f32, f32::MAX, -(v as f32)]
        );
        assert_eq!(
            x.is_close(&rhs, 0., v, false)?.to_vec::<u8>()?,
            [u8::from(a >= 2), 1]
        );
        assert_eq!(y.is_close(&y, 0., v, false)?.to_vec::<u8>()?, [1, 1]);
    }
    let info = primitive_cache_info();
    assert_eq!((info.misses, info.hits), (3, 9));
    let slope = OpScalar::F64(0.5).to_tensor(&Device::Cpu)?;
    let bias = OpScalar::I32(1).to_tensor(&Device::Cpu)?;
    assert_eq!(y.affine_tensor(&slope, &bias)?.to_vec::<f32>()?, [0., 2.]);
    assert_eq!(y.clamp_tensor(&slope, &bias)?.to_vec::<f32>()?, [0.5, 1.]);
    assert_eq!(y.leaky_relu_tensor(&slope)?.to_vec::<f32>()?, [-1., 2.]);
    assert_eq!(
        y.elu_tensor(&slope)?.to_vec::<f32>()?,
        y.elu(0.5)?.to_vec::<f32>()?
    );
    assert!(y.affine_tensor(&y, &bias).is_err());
    Ok(())
}
