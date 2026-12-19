//! Compare CPU BLAS and native XLA Dot with the same PJRT launch and wait.
//! cargo bench -p rivet-core -j 12 --features xla --bench xla_gemm
use rivet_blas_sys::cblas::prelude::*;
use rivet_pjrt::{PjrtClient, ffi::*};
use std::time::Instant;

struct Gemm;
impl CpuHandler for Gemm {
    const NAME: &'static str = "rivet_bench_sgemm";
    fn execute(frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
        let FfiInput::Buffer { buffer: a } = frame.input(0)?;
        let FfiInput::Buffer { buffer: b } = frame.input(1)?;
        let FfiOutput::Buffer { buffer: c } = frame.output(0)?;
        let bad = || FfiError::invalid_argument("expected two compatible f32 matrices");
        let (&[m, k], &[h, n]) = (a.dimensions(), b.dimensions()) else {
            return Err(bad());
        };
        if k != h
            || c.dimensions() != [m, n]
            || [m, k, n].iter().any(|&d| d < 1 || d > i32::MAX as i64)
            || [&a, &b, &c]
                .iter()
                .any(|b| b.element_type() != FfiBufferType::F32)
        {
            return Err(bad());
        }
        let (m, k, n) = (m as CBlasInt, k as CBlasInt, n as CBlasInt);
        // SAFETY: this benchmark emits dense row-major operands, a separate
        // result, and statically checked positive dimensions.
        unsafe {
            cblas_sgemm(
                CBlasLayout::CBlasRowMajor,
                CBlasTranspose::CBlasNoTrans,
                CBlasTranspose::CBlasNoTrans,
                m,
                n,
                k,
                1.,
                a.data().cast(),
                k,
                b.data().cast(),
                n,
                0.,
                c.data().cast(),
                n,
            );
        }
        Ok(())
    }
}

fn main() -> rivet_pjrt::Result<()> {
    rivet_core::openblas_info();
    let client = PjrtClient::cpu()?;
    client.register_cpu_handler::<Gemm>()?;
    println!("MxKxN,blas_us,dot_us,dot_over_blas_time");
    for (m, k, n) in [
        (64, 64, 64),
        (256, 256, 256),
        (512, 512, 512),
        (1024, 1024, 1024),
        (128, 768, 3072),
    ] {
        let module = |op: &str| {
            format!(
                r#"module {{
          func.func @main(%a: tensor<{m}x{k}xf32>, %b: tensor<{k}x{n}xf32>) -> tensor<{m}x{n}xf32> {{
            %c = {op} : (tensor<{m}x{k}xf32>, tensor<{k}x{n}xf32>) -> tensor<{m}x{n}xf32>
            return %c : tensor<{m}x{n}xf32>
          }}
        }}"#
            )
        };
        let blas = client.compile_stablehlo(&module(
            r#"stablehlo.custom_call @rivet_bench_sgemm(%a, %b) {
          api_version = 4 : i32, backend_config = {},
          operand_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<[1, 0]> : tensor<2xindex>],
          result_layouts = [dense<[1, 0]> : tensor<2xindex>]
        }"#,
        ))?;
        let dot = client.compile_stablehlo(&module(
            "stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]",
        ))?;
        let programs = [blas, dot];
        let mut inputs = vec![];
        for (i, len) in [m * k, k * n].into_iter().enumerate() {
            let data = (0..len)
                .map(|j| (((j * 37 + i * 11) % 31) as f32 - 15.) / 16.)
                .collect::<Vec<_>>();
            inputs.push(
                client.put_bytes(bytemuck::cast_slice(&data), programs[0].inputs()[i].clone())?,
            );
        }
        let run = |i: usize| programs[i].run_buffers(&inputs);
        // Dyadic inputs keep all products and partial sums exactly representable.
        assert!(
            run(0)?[0].to_bytes()? == run(1)?[0].to_bytes()?,
            "GEMM mismatch at {m}x{k}x{n}"
        );
        let mut samples = [vec![], vec![]];
        for round in 0..36 {
            for i in [round % 2, 1 - round % 2] {
                let start = Instant::now();
                run(i)?[0].block_until_ready()?;
                if round >= 5 {
                    samples[i].push(start.elapsed().as_secs_f64() * 1e6);
                }
            }
        }
        let [b, d] = samples.map(|mut times| {
            times.sort_by(f64::total_cmp);
            times[times.len() / 2]
        });
        println!("{m}x{k}x{n},{b:.2},{d:.2},{:.3}", d / b);
    }
    Ok(())
}
