//! Lossless payloads for the single-block tensor dialect.
use super::Bits;
use crate::{
    DType, Device, Error, RandomKey, Result, Shape, Special, Tensor,
    autograd::{IndexAction, RandomDraw, TensorSpec},
};
use ::pliron::{
    attribute::AttributeDict, builtin::attributes::StringAttr, derive::pliron_attr, ident,
};

fn invalid(message: &str) -> Error {
    Error::Compilation(format!("Pliron: {message}"))
}

pub(super) fn bits(attrs: &AttributeDict) -> Result<&[u64]> {
    attrs
        .get::<Bits>(&ident!("bits"))
        .map(|v| v.0.as_slice())
        .ok_or_else(|| invalid("missing bits"))
}

pub(super) fn encode_special(attrs: &mut AttributeDict, special: Special) {
    attrs.set(ident!("function"), StringAttr::from(special.name()));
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
    attrs.set(ident!("bits"), Bits(params));
}

fn name(attrs: &AttributeDict) -> Result<String> {
    attrs
        .get::<StringAttr>(&ident!("function"))
        .cloned()
        .map(String::from)
        .ok_or_else(|| invalid("missing function name"))
}

pub(super) fn decode_special(attrs: &AttributeDict) -> Result<Special> {
    let invalid_order = |_| invalid("invalid special function order");
    Ok(match (name(attrs)?.as_str(), bits(attrs)?) {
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

pub(super) fn encode_draw(attrs: &mut AttributeDict, draw: &RandomDraw) {
    attrs.set(ident!("function"), StringAttr::from(draw.name()));
    attrs.set(
        ident!("bits"),
        Bits(vec![draw.key().state(), draw.batch_rank() as u64]),
    );
}

pub(super) fn decode_draw(attrs: &AttributeDict, result: &TensorSpec) -> Result<RandomDraw> {
    let &[key, rank] = bits(attrs)? else {
        return Err(invalid("expected random key and batch rank"));
    };
    let rank = usize::try_from(rank).map_err(|_| invalid("random batch rank overflow"))?;
    let dims = result.shape.dims();
    let sample = dims
        .get(rank..)
        .ok_or_else(|| invalid("random batch rank exceeds result rank"))?;
    let spec = TensorSpec::new(sample, result.dtype, Device::Cpu)?;
    let key = RandomKey::new(key);
    let mut draw = match name(attrs)?.as_str() {
        "random_normal" => RandomDraw::normal(key, spec),
        "random_uniform" => RandomDraw::uniform(key, spec),
        _ => return Err(invalid("invalid random distribution")),
    };
    for &size in dims[..rank].iter().rev() {
        draw = draw.batched(size)?;
    }
    Ok(draw)
}

#[pliron_attr(
    name = "rivet.dims",
    format = "`[` vec($0, CharSpace(`,`)) `]`",
    verifier = "succ"
)]
#[derive(Clone, PartialEq, Debug, Hash)]
struct Dims(Vec<usize>);

#[pliron_attr(name = "rivet.index_map", format, verifier = "succ")]
#[derive(Clone, PartialEq, Debug, Hash)]
struct IndexMap {
    axis: usize,
    select: bool,
    transpose: bool,
    placement: bool,
}

pub(super) fn encode_index(attrs: &mut AttributeDict, action: &IndexAction) -> Result<()> {
    let (full, _, indexes, axis, select, transpose) = action.native_parts();
    attrs.set(
        ident!("map"),
        IndexMap {
            axis,
            select,
            transpose,
            placement: action.is_placement(),
        },
    );
    attrs.set(ident!("full"), Dims(full.dims().to_vec()));
    attrs.set(ident!("indices"), Dims(indexes.dims().to_vec()));
    attrs.set(ident!("dtype"), StringAttr::from(indexes.dtype().name()));
    let bits = indexes
        .to_dtype(DType::I64)?
        .to_vec::<i64>()?
        .into_iter()
        .map(|i| i as u64)
        .collect();
    attrs.set(ident!("bits"), Bits(bits));
    Ok(())
}

pub(super) fn decode_index(attrs: &AttributeDict) -> Result<IndexAction> {
    let map = attrs
        .get::<IndexMap>(&ident!("map"))
        .ok_or_else(|| invalid("missing index map"))?;
    let full = attrs
        .get::<Dims>(&ident!("full"))
        .ok_or_else(|| invalid("missing full shape"))?;
    let dims = attrs
        .get::<Dims>(&ident!("indices"))
        .ok_or_else(|| invalid("missing index shape"))?;
    let dtype = attrs
        .get::<StringAttr>(&ident!("dtype"))
        .cloned()
        .map(String::from)
        .ok_or_else(|| invalid("missing index dtype"))?;
    let dtype = [DType::U8, DType::U32, DType::I16, DType::I32, DType::I64]
        .into_iter()
        .find(|ty| ty.name() == dtype)
        .ok_or_else(|| invalid("invalid index dtype"))?;
    let data = bits(attrs)?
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
    let ids = Tensor::from_vec(data, dims.0.as_slice(), &Device::Cpu)?.to_dtype(dtype)?;
    let shape = Shape::from(full.0.as_slice());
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
