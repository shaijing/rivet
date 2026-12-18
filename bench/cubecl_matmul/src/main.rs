use cubecl::{
    cuda::CudaRuntime,
    prelude::*,
    zspace::{shape, strides},
};
use cubek_matmul::{
    definition::{MatmulElems, MatmulGlobalElems},
    launch::{Strategy, launch_ref},
};
use cubek_std::InputBinding;
use half::f16;
use std::{fs, time::Instant};

fn main() {
    let mut args = std::env::args().skip(1);
    // Auto can lower f32 operands to TF32 on tensor cores.
    let (dtype, width, strategy) = match args.next().as_deref() {
        Some("fp32") => (
            f32::as_type_native_unchecked().storage_type(),
            size_of::<f32>(),
            Strategy::SimpleUnit(Default::default()),
        ),
        Some("fp16") => (
            f16::as_type_native_unchecked().storage_type(),
            size_of::<f16>(),
            Strategy::Auto,
        ),
        _ => panic!("expected fp16 or fp32"),
    };
    let mut args = args.map(|s| s.parse::<usize>().unwrap());
    let [n, warmup, iters, repeats] = std::array::from_fn(|_| args.next().unwrap());
    let client = CudaRuntime::client(&Default::default());
    let binding = |handle| TensorBinding::<CudaRuntime> {
        handle,
        shape: shape![n, n],
        strides: strides![n, 1],
        runtime: Default::default(),
    };
    let input = |name| {
        let data = fs::read(name).unwrap();
        assert_eq!(data.len(), n * n * width);
        InputBinding::Normal(binding(client.create_from_slice(&data).binding()), dtype)
    };
    let a = input("a.bin");
    let b = input("b.bin");
    let out = client.empty(n * n * width);
    let c = binding(out.clone().binding());
    let elems = MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: dtype,
        rhs: dtype,
        out: dtype,
    });
    let run = |count| {
        for _ in 0..count {
            launch_ref(
                &strategy,
                &client,
                a.clone(),
                b.clone(),
                c.clone(),
                &mut elems.clone(),
            )
            .unwrap();
        }
        futures_executor::block_on(client.sync()).unwrap();
    };
    run(warmup);
    for _ in 0..repeats {
        let start = Instant::now();
        run(iters);
        println!("{}", start.elapsed().as_secs_f64() / iters as f64);
    }
    fs::write("c.bin", &client.read_one(out).unwrap()[..]).unwrap();
}
