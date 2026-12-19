//! Strided flip and dense indexing registrations.
use super::map::flip_map;
use crate::host_kernels::adapter::{host_input, host_output};
use crate::host_kernels::storage::{HostStorage, aligned};
use crate::{LayoutRef, OpParams, Result};
host_kernels! { KERNELS;
    ALL => [
        IndexSelect: Structured(Dense OpParams::Dim(_)),
        Gather: Structured(Dense OpParams::Dim(_)),
        Scatter: Structured(Dense OpParams::Dim(_)),
        ScatterAdd: Structured(Dense OpParams::Dim(_)),
        IndexAdd: Structured(Dense OpParams::Dim(_)),
        SliceScatter: Structured(Forward),
        Embedding: Structured(Dense OpParams::None),
        Flip: Structured(|[input], OpParams::Dims(dims), shape| {
            let x = host_input(input)?;
            let axes = dims.iter().map(|&d| input.normalize_axis(d)).collect::<Result<Vec<_>>>()?;
            host_output((x.storage.flip(x.layout, &axes)?, shape()?))
        }),
        SliceScatter0: Composite,
        Slice: Composite,
    ],
}

trait Flip: Sized {
    fn flip(&self, layout: LayoutRef<'_>, dims: &[usize]) -> Result<Self>;
}
impl Flip for HostStorage {
    fn flip(&self, layout: LayoutRef<'_>, dims: &[usize]) -> Result<Self> {
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                if let Self::$variant(values) = self {
                    Ok(Self::$variant(aligned(flip_map(values, layout, dims)?)?))
                } else {
                    unreachable!()
                }
            };
        }

        match self {
            Self::U8(_) => dispatch!(U8, u8),
            Self::U32(_) => dispatch!(U32, u32),
            Self::I16(_) => dispatch!(I16, i16),
            Self::I32(_) => dispatch!(I32, i32),
            Self::I64(_) => dispatch!(I64, i64),
            Self::BF16(_) => dispatch!(BF16, bf16),
            Self::F16(_) => dispatch!(F16, f16),
            Self::F32(_) => dispatch!(F32, f32),
            Self::F64(_) => dispatch!(F64, f64),
        }
    }
}
