//! Print forward capability gaps from the public CPU and CUDA registries.
#[cfg(feature = "nvidia-cuda")]
fn main() -> rivet_core::Result<()> {
    use rivet_core::{BackendOp, DType, Device};
    let gpu = Device::cuda(0)?;
    for dtype in [
        DType::F32,
        DType::F64,
        DType::F16,
        DType::BF16,
        DType::I64,
        DType::U8,
    ] {
        let cpu = BackendOp::ALL
            .iter()
            .copied()
            .filter(|&op| Device::Cpu.supports(op, dtype))
            .collect::<Vec<_>>();
        let missing = cpu
            .iter()
            .copied()
            .filter(|&op| !gpu.supports(op, dtype))
            .map(BackendOp::name)
            .collect::<Vec<_>>();
        println!(
            "{dtype:?} {}/{} supported, {} missing",
            cpu.len() - missing.len(),
            cpu.len(),
            missing.len()
        );
        println!("{}", missing.join(", "));
    }
    Ok(())
}

#[cfg(not(feature = "nvidia-cuda"))]
fn main() {
    eprintln!("Enable nvidia-cuda to query the GPU.");
}
