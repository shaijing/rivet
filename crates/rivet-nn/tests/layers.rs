use rivet_core::{DType, Device, RandomKey, Result, Tensor};
use rivet_nn::{Activation, Dropout, Embedding, LayerNorm, Linear, Module, ModuleT, Reduction};

#[test]
fn classification_backward_reaches_trainable_parameters() -> Result<()> {
    let cpu = &Device::Cpu;
    let key = RandomKey::new(42);
    let embedding = Embedding::new(3, 4, DType::F32, cpu, key.fold_in(0))?;
    let norm = LayerNorm::new(vec![4], 1e-5, true, DType::F32, cpu)?;
    let linear = Linear::new(4, 3, true, DType::F32, cpu, key.fold_in(1))?;
    let tokens = Tensor::from_slice(&[0i64, 1, 0, 2], [2, 2], cpu)?;
    let hidden = Activation::Gelu.forward(&norm.forward(&embedding.forward(&tokens)?)?)?;
    let logits = linear.forward(&hidden)?;
    assert_eq!(logits.dims(), [2, 2, 3]);
    let loss = rivet_nn::cross_entropy(&logits, &tokens, Reduction::Mean)?;
    assert!(loss.detach().to_scalar::<f32>()?.is_finite());
    loss.backward()?;
    for param in [&embedding.weight, &linear.weight] {
        let gradient = param.grad()?.expect("trainable parameter gradient");
        assert!(gradient.square()?.sum_all()?.to_scalar::<f32>()? > 0.0);
    }
    Ok(())
}

#[test]
fn dropout_replays_the_mask_and_uses_it_in_backward() -> Result<()> {
    let input = Tensor::ones([64], DType::F32, &Device::Cpu)?.require_grad()?;
    let key = RandomKey::new(7);
    let layer = Dropout::new(0.5)?;
    let output = layer.forward_t(&input, true, key)?;
    let values = output.detach().to_vec1::<f32>()?;
    assert_eq!(
        layer
            .forward_t(&input, true, key)?
            .detach()
            .to_vec1::<f32>()?,
        values
    );
    assert!(values.contains(&0.0) && values.contains(&2.0));
    output.sum_all()?.backward()?;
    assert_eq!(
        input
            .grad()?
            .expect("dropout input gradient")
            .to_vec1::<f32>()?,
        values
    );
    assert_eq!(
        layer
            .forward_t(&input, false, key)?
            .detach()
            .to_vec1::<f32>()?,
        vec![1.0; 64]
    );
    assert_eq!(
        Dropout::new(1.0)?
            .forward_t(&input, true, key)?
            .detach()
            .to_vec1::<f32>()?,
        vec![0.0; 64]
    );
    Ok(())
}
