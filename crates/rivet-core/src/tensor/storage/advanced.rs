use crate::backend::native::kernels::advanced;
use crate::{Layout, Result, Storage};

pub(in crate::tensor) fn coordinate(data: &Storage, offset: usize) -> Result<i64> {
    match data {
        Storage::Cpu(x) => advanced::coordinate(x.as_ref(), offset),
    }
}

pub(in crate::tensor) fn select(
    data: &Storage,
    offsets: impl ExactSizeIterator<Item = Result<usize>>,
) -> Result<Storage> {
    match data {
        Storage::Cpu(x) => advanced::select(x, offsets).map(Storage::Cpu),
    }
}

pub(in crate::tensor) fn update(
    data: &Storage,
    layout: &Layout,
    offsets: impl Iterator<Item = Result<usize>>,
    source: &Storage,
    source_layout: &Layout,
    add: bool,
) -> Result<Storage> {
    match (data, source) {
        (Storage::Cpu(x), Storage::Cpu(y)) => {
            advanced::update(x, layout, offsets, y, source_layout, add).map(Storage::Cpu)
        }
    }
}
