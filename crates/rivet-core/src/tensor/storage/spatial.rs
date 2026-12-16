use super::{native_input, native_output};
use crate::backend::native::kernels::spatial;
use crate::{
    ConvOptions, GridSampleOptions, Layout, Pool2dOptions, ResizeOptions, Result, SpatialLayout,
    Storage, Tensor,
};

pub(in crate::tensor) fn pool(
    x: &Tensor,
    options: Pool2dOptions,
    average: Option<bool>,
) -> Result<Tensor> {
    match x.storage() {
        Storage::Cpu(_) => spatial::pool(native_input(x), options, average).and_then(native_output),
    }
}

pub(in crate::tensor) fn adaptive(
    x: &Tensor,
    size: [usize; 2],
    layout: SpatialLayout,
    avg: bool,
) -> Result<Tensor> {
    match x.storage() {
        Storage::Cpu(_) => {
            spatial::adaptive(native_input(x), size, layout, avg).and_then(native_output)
        }
    }
}

pub(in crate::tensor) fn resize(
    x: &Tensor,
    size: [usize; 2],
    options: ResizeOptions,
) -> Result<Tensor> {
    match x.storage() {
        Storage::Cpu(_) => spatial::resize(native_input(x), size, options).and_then(native_output),
    }
}

pub(in crate::tensor) fn grid(
    x: &Tensor,
    grid: &Tensor,
    options: GridSampleOptions,
) -> Result<Tensor> {
    match x.storage() {
        Storage::Cpu(_) => {
            spatial::grid(native_input(x), native_input(grid), options).and_then(native_output)
        }
    }
}

pub(in crate::tensor) fn conv(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    options: ConvOptions<2>,
    transpose: bool,
) -> Result<Tensor> {
    match x.storage() {
        Storage::Cpu(_) => spatial::conv(
            native_input(x),
            native_input(weight),
            bias.map(native_input),
            options,
            transpose,
        )
        .and_then(native_output),
    }
}

pub(in crate::tensor) fn fold(x: &Tensor, windows: &Layout, shape: &[usize]) -> Result<Tensor> {
    match x.storage() {
        Storage::Cpu(_) => spatial::fold(native_input(x), windows, shape).and_then(native_output),
    }
}

pub(in crate::tensor) fn fold_image(
    x: &Tensor,
    size: [usize; 2],
    kernel: [usize; 2],
    options: ConvOptions<2>,
) -> Result<Tensor> {
    match x.storage() {
        Storage::Cpu(_) => {
            spatial::fold_image(native_input(x), size, kernel, options).and_then(native_output)
        }
    }
}
