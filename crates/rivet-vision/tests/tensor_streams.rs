//! Guard the V1 random contract across crates without a core → data dependency.
use rivet_core::{DType, Device, Generator, Result, Tensor};
use rivet_data::{RandomContext, RandomStream, sampler::permute};

#[test]
fn tensor_random_stream_matches_data_sampler() -> Result<()> {
    for seed in [0, 42, u64::MAX] {
        let epoch = RandomContext::new(seed).with_epoch(3).tensor_seed();
        assert_eq!(Generator::for_epoch(seed, 3).state(), epoch);
        let mut data = RandomStream::from_seed(seed);
        let random = Tensor::rand(41, DType::F32, &Device::Cpu, &mut Generator::new(seed))?;
        assert_eq!(
            random.to_vec::<f32>()?,
            (0..41).map(|_| data.next_f32()).collect::<Vec<_>>()
        );
        let permutation = Tensor::randperm(113, &Device::Cpu, &mut Generator::new(seed))?;
        assert_eq!(
            permutation.to_vec::<i64>()?,
            permute(113, seed)
                .into_iter()
                .map(|x| x as i64)
                .collect::<Vec<_>>()
        );
    }
    Ok(())
}
