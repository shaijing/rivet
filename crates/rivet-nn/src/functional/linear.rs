use rivet_core::{Result, Tensor};

use crate::invalid;

/// Apply a weight of shape `[out_features, in_features]` along the last axis.
pub fn linear(input: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let [out_features, in_features] = weight.dims() else {
        return Err(invalid("linear", "weight must have rank two"));
    };
    if input.dims().last() != Some(in_features) {
        return Err(invalid("linear", "input must end in in_features"));
    }
    if bias.is_some_and(|b| b.dims() != [*out_features]) {
        return Err(invalid("linear", "bias must have shape [out_features]"));
    }
    let output = input.broadcast_matmul(&weight.transpose(0, 1)?)?;
    match bias {
        Some(bias) => output.broadcast_add(bias),
        None => Ok(output),
    }
}
