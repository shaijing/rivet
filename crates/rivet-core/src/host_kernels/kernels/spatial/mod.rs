//! Direct host kernels over strided image and signal views.
use crate::host_kernels::{HostElement, HostInput, HostOutput};
use crate::tensor::ops::element::ReduceElement;
use crate::{DType, Error, LayoutRef, OpParams, Pool2dOptions, Result, Shape, SpatialLayout};
use std::ops::Range;

mod adapter;

host_kernels! { KERNELS;
    ALL => [
        MaxPool2d: Structured(|xs, OpParams::MaxPool { options }, _shape|
            adapter::pool(xs[0], *options, None)),
        AdaptiveMaxPool2d: Structured(Dense OpParams::Size2d { .. }),
        Interpolate1d: Structured(Dense OpParams::Resize1d { .. }),
        Interpolate2d: Structured(Dense OpParams::Resize2d { .. }),
        Fold: Structured(Dense OpParams::Fold { .. }),
        Fold2d: Structured(Dense OpParams::Fold2d { .. }),
        UpsampleNearest1d: Composite,
        UpsampleNearest2d: Composite,
    ],
    FLOATS => [
        AvgPool2d: Structured(|xs, OpParams::AvgPool { options, count_include_pad }, _shape|
            adapter::pool(xs[0], *options, Some(*count_include_pad))),
        AdaptiveAvgPool2d: Structured(Dense OpParams::Size2d { .. }),
        GridSample2d: Structured(Dense OpParams::Grid { .. }),
        Conv1d: Structured(|xs, OpParams::Conv1d { options }, _shape|
            adapter::conv1d(xs[0], xs[1], xs.get(2).copied(), *options, false)),
        Conv2d: Structured(|xs, OpParams::Conv2d { options }, _shape|
            adapter::conv(xs[0], xs[1], xs.get(2).copied(), *options, false)),
        ConvTranspose1d: Structured(|xs, OpParams::Conv1d { options }, _shape|
            adapter::conv1d(xs[0], xs[1], xs.get(2).copied(), *options, true)),
        ConvTranspose2d: Structured(|xs, OpParams::Conv2d { options }, _shape|
            adapter::conv(xs[0], xs[1], xs.get(2).copied(), *options, true)),
        UpsampleBilinear2d: Composite,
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

pub(crate) use conv::conv;

fn invalid(op: &'static str, reason: &'static str) -> Error {
    Error::InvalidArgument { op, reason }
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

fn image<T: HostElement, R>(
    x: HostInput<'_>,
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

fn write<T: HostElement>(
    [n, c, h, w]: [usize; 4],
    layout: SpatialLayout,
    mut value: impl FnMut(usize, usize, usize, usize) -> T,
) -> Result<HostOutput> {
    let shape = match layout {
        SpatialLayout::ChannelsFirst => [n, c, h, w],
        SpatialLayout::ChannelsLast => [n, h, w, c],
    };
    let shape = Shape::from(shape);
    let storage = T::into_host_storage_writer(shape.checked_elem_count()?, |out| {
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
    x: HostInput<'_>,
    options: Pool2dOptions,
    average: Option<bool>,
) -> Result<HostOutput> {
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

fn pool_windows(
    x: HostInput<'_>,
    [h, w]: [usize; 2],
    layout: SpatialLayout,
    avg: bool,
    divisor: Option<f64>,
    range: impl Fn(usize, usize) -> Range<usize>,
) -> Result<HostOutput> {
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
