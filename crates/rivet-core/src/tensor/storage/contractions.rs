use crate::backend::native::kernels::contractions;
use crate::{Layout, Result, Storage};

type Input<'a> = (&'a Storage, &'a Layout);

pub(in crate::tensor) fn feature_norm(
    x: Input<'_>,
    width: usize,
    weight: Option<Input<'_>>,
    bias: Option<Input<'_>>,
    eps: f64,
    center: bool,
) -> Result<Storage> {
    fn native((storage, layout): Input<'_>) -> (&crate::CpuStorage, &Layout) {
        match storage {
            Storage::Cpu(data) => (data, layout),
        }
    }
    match x.0 {
        Storage::Cpu(_) => contractions::feature_norm(
            native(x),
            width,
            weight.map(native),
            bias.map(native),
            eps,
            center,
        )
        .map(Storage::Cpu),
    }
}
