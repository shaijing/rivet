//! PJRT exposes output metadata, but not the input shapes. Read the compiled
//! host signature without parsing MLIR or decoding the HLO instruction graph.
use super::{Error, Result, buffer};
use prost::Message;
use rivet_core::{Device, TensorSpec};
use ryft_pjrt::{
    LoadedExecutable, Program,
    protos::{BufferType, Shape},
};

// Projections of OpenXLA's HloModuleProtoWithConfig (xla.proto),
// HloModuleProto (service/hlo.proto) and ProgramShapeProto (xla_data.proto).
#[derive(Message)]
struct WithConfig {
    #[prost(message, optional, tag = "1")]
    module: Option<Module>,
}
#[derive(Message)]
struct Module {
    #[prost(message, optional, tag = "4")]
    host_program_shape: Option<Signature>,
}
#[derive(Message)]
struct Signature {
    #[prost(message, repeated, tag = "1")]
    parameters: Vec<Shape>,
    #[prost(message, optional, tag = "2")]
    result: Option<Shape>,
}

fn spec(shape: &Shape) -> Result<TensorSpec> {
    if shape.is_dynamic_dimension.iter().any(|&v| v) {
        return Err(Error::Signature("dynamic dimensions are unsupported"));
    }
    let dtype = buffer::dtype(shape.element_type())?;
    let dims = shape
        .dimensions
        .iter()
        .map(|&d| usize::try_from(d).map_err(|_| Error::Signature("invalid dimension")))
        .collect::<Result<Vec<_>>>()?;
    let spec = TensorSpec::new(dims, dtype, Device::Cpu);
    spec.shape
        .checked_elem_count()?
        .checked_mul(dtype.size_in_bytes())
        .ok_or(Error::Signature("tensor size overflow"))?;
    Ok(spec)
}

pub(super) fn read(
    executable: &LoadedExecutable<'_>,
) -> Result<(Vec<TensorSpec>, Vec<TensorSpec>)> {
    let compiled = executable.executable()?;
    let module = match compiled.optimized_program()? {
        Program::HloWithConfig { proto } => WithConfig::decode(proto.as_slice()).map(|m| m.module),
        Program::Hlo { proto } => Module::decode(proto.as_slice()).map(Some),
        _ => return Err(Error::Signature("PJRT did not return an HLO module")),
    }
    .map_err(|_| Error::Signature("malformed PJRT HLO metadata"))?;
    let signature = module
        .and_then(|m| m.host_program_shape)
        .ok_or(Error::Signature("missing host signature"))?;
    let mut inputs = Vec::with_capacity(signature.parameters.len());
    for p in &signature.parameters {
        // Upload uses dense row-major PJRT buffers.
        if let Some(layout) = &p.layout
            && (!layout.tiles.is_empty()
                || !layout
                    .minor_to_major
                    .iter()
                    .copied()
                    .eq((0..p.dimensions.len() as i64).rev()))
        {
            return Err(Error::Signature("expected row-major inputs"));
        }
        inputs.push(spec(p)?);
    }
    let result = signature
        .result
        .ok_or(Error::Signature("missing result shape"))?;
    let results = if result.element_type() == BufferType::Tuple {
        result.tuple_shapes.as_slice()
    } else {
        std::slice::from_ref(&result)
    };
    if results.len() != compiled.output_count()? {
        return Err(Error::Signature("output count mismatch"));
    }
    let outputs = results.iter().map(spec).collect::<Result<_>>()?;
    Ok((inputs, outputs))
}
