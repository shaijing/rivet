//! Direct CPU kernels over strided image and signal views.
use super::utils::ReduceElement;
use crate::Shape;
use crate::backend::native::{CpuElement, CpuInput, CpuOutput};
use crate::{DType, Error, Layout, Pool2dOptions, Result, SpatialLayout};
use std::ops::Range;

use crate::backend::native::dispatch::structured;

cpu_kernels! { KERNELS;
    ALL => [
        MaxPool2d: Structured(structured::MaxPool2d),
        AdaptiveMaxPool2d: Structured(structured::AdaptiveMaxPool2d),
        Interpolate1d: Structured(structured::Interpolate1d),
        Interpolate2d: Structured(structured::Interpolate2d),
        Fold: Structured(structured::Fold),
        Fold2d: Structured(structured::Fold2d),
    ],
    FLOATS => [
        AvgPool2d: Structured(structured::AvgPool2d),
        AdaptiveAvgPool2d: Structured(structured::AdaptiveAvgPool2d),
        GridSample2d: Structured(structured::GridSample2d),
        Conv1d: Structured(structured::Conv1d),
        Conv2d: Structured(structured::Conv2d),
        ConvTranspose1d: Structured(structured::ConvTranspose1d),
        ConvTranspose2d: Structured(structured::ConvTranspose2d),
    ],
}

macro_rules! dispatch {
    ($tensor:expr, |$t:ident| $body:expr) => {{
        macro_rules! run {
            ($ty:ty) => {{
                type $t = $ty;
                $body
            }};
        }
        match $tensor.dtype() {
            DType::U8 => run!(u8),
            DType::U32 => run!(u32),
            DType::I16 => run!(i16),
            DType::I32 => run!(i32),
            DType::I64 => run!(i64),
            DType::F16 => run!(half::f16),
            DType::BF16 => run!(half::bf16),
            DType::F32 => run!(f32),
            DType::F64 => run!(f64),
        }
    }};
}

macro_rules! floats {
    ($tensor:expr, |$t:ident| $body:expr) => {{
        macro_rules! run {
            ($ty:ty) => {{
                type $t = $ty;
                $body
            }};
        }
        match $tensor.dtype() {
            DType::F16 => run!(half::f16),
            DType::BF16 => run!(half::bf16),
            DType::F32 => run!(f32),
            DType::F64 => run!(f64),
            _ => unreachable!("validated floating-point operation"),
        }
    }};
}

mod conv;
mod resize;
pub(crate) use conv::{conv, fold, fold_image};
pub(crate) use resize::{grid, resize};

fn invalid(op: &'static str, reason: &'static str) -> Error {
    Error::InvalidArgument { op, reason }
}

// Compute geometry once per axis, shared by every batch, channel and
// orthogonal coordinate. The table contains no image samples.
fn axis_table<T>(x: CpuInput<'_>, size: usize, compute: impl Fn(usize) -> T) -> Result<Vec<T>> {
    if x.layout.elem_count() == 0 {
        return Ok(Vec::new());
    }
    let layout =
        std::alloc::Layout::array::<T>(size).map_err(|_| Error::ShapeElementCountOverflow)?;
    let mut table = Vec::new();
    table
        .try_reserve_exact(size)
        .map_err(|_| Error::AllocationFailed {
            bytes: layout.size(),
            alignment: layout.align(),
        })?;
    table.extend((0..size).map(compute));
    Ok(table)
}

/// Read four logical axes from a tensor with arbitrary nonnegative strides.
#[derive(Clone, Copy)]
struct Image<'a, T> {
    data: &'a [T],
    offset: usize,
    strides: [usize; 4],
}
impl<T: Copy> Image<'_, T> {
    #[inline]
    fn at(self, n: usize, c: usize, y: usize, x: usize) -> T {
        let [sn, sc, sy, sx] = self.strides;
        self.data[self.offset + n * sn + c * sc + y * sy + x * sx]
    }
}

fn image<T: CpuElement, R>(
    x: CpuInput<'_>,
    f: impl FnOnce(Image<'_, T>) -> Result<R>,
) -> Result<R> {
    let layout = x.layout;
    let strides = layout.stride().try_into().map_err(|_| Error::InvalidRank {
        expected: 4,
        actual: x.layout.dims().len(),
    })?;
    f(Image {
        data: x.values::<T>()?,
        offset: layout.start_offset(),
        strides,
    })
}

fn write<T: CpuElement>(
    [n, c, h, w]: [usize; 4],
    layout: SpatialLayout,
    mut value: impl FnMut(usize, usize, usize, usize) -> T,
) -> Result<CpuOutput> {
    let shape = match layout {
        SpatialLayout::ChannelsFirst => [n, c, h, w],
        SpatialLayout::ChannelsLast => [n, h, w, c],
    };
    let shape = Shape::from(shape);
    let storage = T::into_cpu_storage_writer(shape.checked_elem_count()?, |out| {
        if shape.dims().contains(&0) {
            return Ok(());
        }
        match layout {
            SpatialLayout::ChannelsFirst => {
                for batch in 0..n {
                    for channel in 0..c {
                        for y in 0..h {
                            out.extend_exact(
                                (0..w).map(|column| value(batch, channel, y, column)),
                            )?;
                        }
                    }
                }
            }
            SpatialLayout::ChannelsLast => {
                for batch in 0..n {
                    for y in 0..h {
                        for column in 0..w {
                            out.extend_exact(
                                (0..c).map(|channel| value(batch, channel, y, column)),
                            )?;
                        }
                    }
                }
            }
        }
        Ok(())
    })?;
    Ok((storage, shape))
}

use crate::tensor::ops::forward_len;

pub(crate) fn pool(
    x: CpuInput<'_>,
    options: Pool2dOptions,
    average: Option<bool>,
) -> Result<CpuOutput> {
    let mut output = [0; 2];
    for (i, n) in output.iter_mut().enumerate() {
        if options.padding[i] > options.kernel_size[i] / 2 {
            return Err(invalid("pool2d", "padding exceeds half the kernel"));
        }
        *n = forward_len(
            x.layout.dims()[2 + i],
            options.kernel_size[i],
            options.stride[i],
            options.padding[i],
            1,
        )?;
    }
    let divisor = if average == Some(true) {
        Some(options.kernel_size[0] as f64 * options.kernel_size[1] as f64)
    } else {
        None
    };
    let range = |axis: usize, i: usize| {
        let start = i * options.stride[axis];
        let pad = options.padding[axis];
        let end = (start + options.kernel_size[axis] - pad).min(x.layout.dims()[axis + 2]);
        start.saturating_sub(pad)..end
    };
    pool_windows(x, output, options.layout, average.is_some(), divisor, range)
}

pub(crate) fn adaptive(
    x: CpuInput<'_>,
    output: [usize; 2],
    layout: SpatialLayout,
    avg: bool,
) -> Result<CpuOutput> {
    if output.contains(&0) {
        return Err(invalid("adaptive_pool2d", "output size must be positive"));
    }
    let range = |axis: usize, i: usize| {
        let size = x.layout.dims()[axis + 2] as u128;
        let count = output[axis] as u128;
        let start = i as u128 * size / count;
        let end = ((i as u128 + 1) * size).div_ceil(count);
        start as usize..end as usize
    };
    let ranges = [
        axis_table(x, output[0], |i| range(0, i))?,
        axis_table(x, output[1], |i| range(1, i))?,
    ];
    pool_windows(x, output, layout, avg, None, |axis, i| {
        ranges[axis][i].clone()
    })
}

fn pool_windows(
    x: CpuInput<'_>,
    [h, w]: [usize; 2],
    layout: SpatialLayout,
    avg: bool,
    divisor: Option<f64>,
    range: impl Fn(usize, usize) -> Range<usize>,
) -> Result<CpuOutput> {
    let dims = [x.layout.dims()[0], x.layout.dims()[1], h, w];
    dispatch!(x, |T| image::<T, _>(x, |img| write(
        dims,
        layout,
        |n, c, y, column| {
            let ys = range(0, y);
            let xs = range(1, column);
            let count = ys.len() as f64 * xs.len() as f64;
            let mut elements = ys.flat_map(|iy| xs.clone().map(move |ix| img.at(n, c, iy, ix)));
            if avg {
                let total = elements.map(ReduceElement::to_f64).sum::<f64>();
                <T as ReduceElement>::from_f64(total / divisor.unwrap_or(count))
            } else {
                let first = elements
                    .next()
                    .expect("positive window intersects the input");
                elements.fold(first, |a, v| if v.is_nan() || v.greater(a) { v } else { a })
            }
        }
    )))
}
