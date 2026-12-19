//! Separate process so global cache statistics are independent of other tests.

use rivet_core::{Device, Tensor};
use rivet_xla::{Result, XlaClient};

#[test]
fn concurrent_primitive_calls_share_compilation() -> Result<()> {
    let client = XlaClient::cpu()?;
    let x = Tensor::from_slice(&[1f32, 2., 3., 4.], (2, 2), client.device())?;
    XlaClient::clear_primitive_cache();
    let gate = std::sync::Barrier::new(8);
    std::thread::scope(|scope| -> Result<()> {
        let calls: Vec<_> = (0..8)
            .map(|_| {
                scope.spawn(|| {
                    gate.wait();
                    x.square()
                })
            })
            .collect();
        for call in calls {
            let y = call.join().expect("primitive worker")?;
            assert_eq!(y.device(), x.device());
            assert_eq!(y.cpu()?.to_vec::<f32>()?, [1., 4., 9., 16.]);
        }
        Ok(())
    })?;
    let info = XlaClient::primitive_cache_info();
    assert_eq!((info.misses, info.hits, info.size), (1, 7, 1));
    assert_eq!(client.cache_info().size, 0);
    let y = x.t()?.square()?;
    assert_eq!(XlaClient::primitive_cache_info().misses, 2);
    x.t()?.square()?;
    assert_eq!(XlaClient::primitive_cache_info().hits, 8);
    let other = x.reshape(4)?;
    for _ in 0..2 {
        assert!(x.add(&other).is_err());
    }
    let info = XlaClient::primitive_cache_info();
    assert_eq!((info.misses, info.size), (4, 2));
    if XlaClient::cuda_device_count()? > 0 {
        let gpu = x.to_device(&Device::Cuda(0))?.square()?;
        assert_eq!(gpu.device(), &Device::Cuda(0));
        assert_eq!(XlaClient::primitive_cache_info().size, 3);
    }
    XlaClient::clear_primitive_cache();
    let info = XlaClient::primitive_cache_info();
    assert_eq!((info.hits, info.misses, info.size), (0, 0, 0));
    assert_eq!(y.cpu()?.to_vec::<f32>()?, [1., 9., 4., 16.]);
    Ok(())
}
