use rivet_core::{DType, Device, RandomKey, Tensor};
use rivet_nn::{Dropout, Linear, LoadStateError, Sequential, StatefulModule};

#[test]
fn nested_state_round_trip_and_mode() -> Result<(), Box<dyn std::error::Error>> {
    let key = RandomKey::new(42);
    let cpu = &Device::Cpu;
    let mut inner = Sequential::new();
    inner.add("projection", Linear::new(2, 2, true, DType::F32, cpu, key)?)?;
    inner.register_buffer("count", &Tensor::full(3i64, [1], cpu)?)?;
    inner.add("dropout", Dropout::new(1.0)?)?;
    let mut model = Sequential::new();
    model.add("block", inner)?;

    let input = Tensor::ones([1, 2], DType::F32, cpu)?;
    assert_eq!(
        model.forward(&input, key)?.detach().to_vec2::<f32>()?,
        [[0.0, 0.0]]
    );
    model.eval();
    let baseline = model.forward(&input, key)?.detach().to_vec2::<f32>()?;
    assert_ne!(baseline, [[0.0, 0.0]]);

    let state = model.state_dict();
    assert_eq!(
        state.keys().map(String::as_str).collect::<Vec<_>>(),
        [
            "block.count",
            "block.projection.bias",
            "block.projection.weight",
        ]
    );
    assert!(state.values().all(|value| !value.requires_grad()));
    assert_eq!(model.named_buffers()["block.count"].to_vec1::<i64>()?, [3]);

    let mut bad_state = state.clone();
    bad_state.insert("block.count".into(), Tensor::full(9i64, [1], cpu)?);
    bad_state.insert(
        "block.projection.weight".into(),
        Tensor::zeros([2], DType::F32, cpu)?,
    );
    assert!(matches!(
        model.load_state_dict(&bad_state, false),
        Err(LoadStateError::TensorMismatch(_))
    ));
    assert_eq!(model.named_buffers()["block.count"].to_vec1::<i64>()?, [3]);

    let mut partial = state.clone();
    partial.remove("block.projection.weight");
    partial.insert("block.count".into(), Tensor::full(9i64, [1], cpu)?);
    partial.insert("extra".into(), Tensor::full(0i64, [1], cpu)?);
    assert!(matches!(
        model.load_state_dict(&partial, true),
        Err(LoadStateError::Keys(_))
    ));
    assert_eq!(model.named_buffers()["block.count"].to_vec1::<i64>()?, [3]);
    let keys = model.load_state_dict(&partial, false)?;
    assert_eq!(keys.missing_keys, ["block.projection.weight"]);
    assert_eq!(keys.unexpected_keys, ["extra"]);
    assert_eq!(model.named_buffers()["block.count"].to_vec1::<i64>()?, [9]);

    model.load_state_dict(&state, true)?;
    assert!(!model.training());
    let output = model.forward(&input, key)?;
    assert_eq!(output.detach().to_vec2::<f32>()?, baseline);
    output.sum_all()?.backward()?;
    assert!(
        model.named_parameters()["block.projection.weight"]
            .grad()?
            .is_some()
    );
    assert_eq!(model.named_buffers()["block.count"].to_vec1::<i64>()?, [3]);
    Ok(())
}
