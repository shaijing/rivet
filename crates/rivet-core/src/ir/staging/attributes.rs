//! Translate storage-backed Rivet payloads to portable IR attributes.
use crate::{
    DType, Device, Error, RandomKey, Result, Shape, Special, Tensor,
    ir::{IndexAction, RandomDraw, TensorSpec},
};
use rivet_ir::{IndexData, IndexMap, Op};

fn invalid(message: &str) -> Error {
    Error::Compilation(format!("Pliron: {message}"))
}

pub(super) fn encode_special(special: Special) -> Op {
    let params = match special {
        Special::Polygamma(order) => vec![order.into()],
        Special::BesselJn(order) | Special::BesselYn(order) => vec![order.into()],
        Special::Betainc(shape) | Special::BetaDensity(shape) => {
            let (a, b) = shape.parameters();
            vec![a.to_bits(), b.to_bits()]
        }
        Special::Zeta(exponent) => vec![exponent.value().to_bits()],
        Special::Erf
        | Special::Erfc
        | Special::Erfinv
        | Special::Gamma
        | Special::Lgamma
        | Special::Digamma
        | Special::LogNdtr
        | Special::PositiveLgamma
        | Special::LogNdtrSlope
        | Special::LogNdtrRemainder => vec![],
    };
    Op::Special {
        name: special.name().into(),
        parameters: params,
    }
}

pub(super) fn decode_special(name: &str, parameters: &[u64]) -> Result<Special> {
    let invalid_order = |_| invalid("invalid special function order");
    Ok(match (name, parameters) {
        ("erf", []) => Special::Erf,
        ("erfc", []) => Special::Erfc,
        ("erfinv", []) => Special::Erfinv,
        ("gamma", []) => Special::Gamma,
        ("lgamma", []) => Special::Lgamma,
        ("digamma", []) => Special::Digamma,
        ("log_ndtr", []) => Special::LogNdtr,
        ("positive_lgamma", []) => Special::PositiveLgamma,
        ("log_ndtr_slope", []) => Special::LogNdtrSlope,
        ("log_ndtr_remainder", []) => Special::LogNdtrRemainder,
        ("polygamma", &[order]) => Special::Polygamma(order.try_into().map_err(invalid_order)?),
        ("bessel_jn", &[order]) => Special::BesselJn(order.try_into().map_err(invalid_order)?),
        ("bessel_yn", &[order]) => Special::BesselYn(order.try_into().map_err(invalid_order)?),
        ("zeta", &[s]) => Special::zeta(f64::from_bits(s))?,
        (kind @ ("betainc" | "beta_density"), &[a, b]) => {
            let beta = Special::betainc(f64::from_bits(a), f64::from_bits(b))?;
            match (kind, beta) {
                ("beta_density", Special::Betainc(shape)) => Special::BetaDensity(shape),
                _ => beta,
            }
        }
        _ => return Err(invalid("invalid special function or parameters")),
    })
}

pub(super) fn decode_draw(
    distribution: &str,
    key: u64,
    rank: usize,
    result: &TensorSpec,
) -> Result<RandomDraw> {
    let dims = result.shape.dims();
    let sample = dims
        .get(rank..)
        .ok_or_else(|| invalid("random batch rank exceeds result rank"))?;
    let spec = TensorSpec::new(sample, result.dtype, Device::Cpu)?;
    let key = RandomKey::new(key);
    let mut draw = match distribution {
        "random_normal" => RandomDraw::normal(key, spec),
        "random_uniform" => RandomDraw::uniform(key, spec),
        _ => return Err(invalid("invalid random distribution")),
    };
    for &size in dims[..rank].iter().rev() {
        draw = draw.batched(size)?;
    }
    Ok(draw)
}

pub(super) fn encode_index(action: &IndexAction) -> Result<IndexData> {
    let (full, _, indexes, axis, select, transpose) = action.native_parts();
    let bits = indexes
        .to_dtype(DType::I64)?
        .to_vec::<i64>()?
        .into_iter()
        .map(|i| i as u64)
        .collect();
    Ok(IndexData {
        map: IndexMap {
            axis,
            select,
            transpose,
            placement: action.is_placement(),
        },
        full: full.dims().to_vec(),
        indices: indexes.dims().to_vec(),
        dtype: indexes.dtype().name().into(),
        bits,
    })
}

pub(in crate::ir) fn decode_index(data: IndexData) -> Result<IndexAction> {
    let IndexData {
        map,
        full,
        indices,
        dtype,
        bits,
    } = data;
    let dtype = [DType::U8, DType::U32, DType::I16, DType::I32, DType::I64]
        .into_iter()
        .find(|ty| ty.name() == dtype)
        .ok_or_else(|| invalid("invalid index dtype"))?;
    let data = bits
        .iter()
        .map(|&n| {
            let value = n as i64;
            let valid = match dtype {
                DType::U8 => u8::try_from(value).is_ok(),
                DType::U32 => u32::try_from(value).is_ok(),
                DType::I16 => i16::try_from(value).is_ok(),
                DType::I32 => i32::try_from(value).is_ok(),
                DType::I64 => true,
                _ => false,
            };
            valid
                .then_some(value)
                .ok_or_else(|| invalid("index does not fit encoded dtype"))
        })
        .collect::<Result<Vec<_>>>()?;
    let ids = Tensor::from_vec(data, indices.as_slice(), &Device::Cpu)?.to_dtype(dtype)?;
    let shape = Shape::from(full.as_slice());
    let mut action = if map.placement {
        if !map.select {
            return Err(invalid("placement requires a shared index vector"));
        }
        IndexAction::placement(&shape, &ids, map.axis)?
    } else {
        IndexAction::new(&shape, &ids, map.axis, map.select)?
    };
    if map.transpose != map.placement {
        action = action.transpose();
    }
    Ok(action)
}
