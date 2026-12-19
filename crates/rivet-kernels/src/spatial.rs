use crate::ReduceElement;

/// Layout of input and output samples. The batch dimension is optional.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SpatialLayout {
    #[default]
    ChannelsFirst,
    ChannelsLast,
}

/// Fixed pooling windows. Padding is symmetric on each axis.
#[derive(Clone, Copy, Debug)]
pub struct Pool2dOptions {
    pub kernel_size: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub layout: SpatialLayout,
}

impl Pool2dOptions {
    /// Use non-overlapping windows and zero padding.
    pub fn new(kernel_size: [usize; 2]) -> Self {
        Self {
            kernel_size,
            stride: kernel_size,
            padding: [0; 2],
            layout: SpatialLayout::default(),
        }
    }
}

/// Nearest selects the lower input index. NearestExact uses pixel centers.
/// Linear uses bilinear interpolation on images.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ResizeMode {
    #[default]
    Nearest,
    NearestExact,
    Linear,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ResizeOptions {
    pub mode: ResizeMode,
    pub align_corners: bool,
    pub antialias: bool,
    pub layout: SpatialLayout,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum GridPadding {
    #[default]
    Zeros,
    Border,
    Reflection,
}

#[derive(Clone, Copy, Debug)]
pub struct GridSampleOptions {
    pub mode: ResizeMode,
    pub padding: GridPadding,
    pub align_corners: bool,
    pub layout: SpatialLayout,
}

impl Default for GridSampleOptions {
    fn default() -> Self {
        Self {
            mode: ResizeMode::Linear,
            padding: GridPadding::Zeros,
            align_corners: false,
            layout: SpatialLayout::default(),
        }
    }
}

/// Convolution or image-column folding. `output_padding` extends only
/// the output of transposed convolutions, on the trailing side of each axis.
#[derive(Clone, Copy, Debug)]
pub struct ConvOptions<const D: usize> {
    pub stride: [usize; D],
    pub padding: [usize; D],
    pub dilation: [usize; D],
    pub output_padding: [usize; D],
    pub groups: usize,
    pub layout: SpatialLayout,
}

impl<const D: usize> Default for ConvOptions<D> {
    fn default() -> Self {
        Self {
            stride: [1; D],
            padding: [0; D],
            dilation: [1; D],
            output_padding: [0; D],
            groups: 1,
            layout: SpatialLayout::default(),
        }
    }
}
fn nearest(dst: usize, input: usize, output: usize, exact: bool) -> usize {
    // dst < output. The centered numerator still fits in u128 for 64-bit inputs.
    let numerator = dst as u128 * input as u128 + if exact { input as u128 / 2 } else { 0 };
    (numerator / output as u128) as usize
}

// Clip the triangular filter to the input and renormalize. The radius is
// one input pixel for ordinary linear interpolation and expands on decimation.
fn taps(
    index: usize,
    input: usize,
    output: usize,
    options: ResizeOptions,
) -> impl Iterator<Item = (usize, f64)> + Clone {
    let ratio = input as f64 / output as f64;
    let center = if options.align_corners {
        if output == 1 {
            0.
        } else {
            index as f64 * (input - 1) as f64 / (output - 1) as f64
        }
    } else {
        (index as f64 + 0.5) * ratio - 0.5
    };
    let radius = if options.antialias { ratio.max(1.) } else { 1. };
    let start = (center - radius).ceil().max(0.) as usize;
    let end = ((center + radius).ceil() as usize).min(input);
    let scale = radius.recip();
    (start..end).filter_map(move |i| {
        let weight = 1. - (i as f64 - center).abs() * scale;
        (weight > 0.).then_some((i, weight))
    })
}

fn position(mut coordinate: f64, size: usize, options: GridSampleOptions) -> f64 {
    if coordinate.is_nan() {
        coordinate = -1.;
    }
    if options.padding == GridPadding::Reflection {
        let phase = (coordinate + 1.).rem_euclid(4.);
        coordinate = 1. - (phase - 2.).abs();
    }
    let extent = (size - 1) as f64;
    let value = if options.align_corners {
        (coordinate + 1.) * extent / 2.
    } else {
        ((coordinate + 1.) * size as f64 - 1.) / 2.
    };
    if options.padding == GridPadding::Zeros {
        value
    } else {
        value.clamp(0., extent)
    }
}

pub struct Image<'a, T> {
    pub values: &'a [T],
    pub channels: usize,
    pub height: usize,
    pub width: usize,
    pub layout: SpatialLayout,
}
fn index(
    [channels, h, w]: [usize; 3],
    layout: SpatialLayout,
    b: usize,
    ch: usize,
    y: usize,
    col: usize,
) -> usize {
    match layout {
        SpatialLayout::ChannelsFirst => ((b * channels + ch) * h + y) * w + col,
        SpatialLayout::ChannelsLast => ((b * h + y) * w + col) * channels + ch,
    }
}
impl<T: ReduceElement> Image<'_, T> {
    fn at(&self, b: usize, ch: usize, y: usize, col: usize) -> T {
        self.values[index(
            [self.channels, self.height, self.width],
            self.layout,
            b,
            ch,
            y,
            col,
        )]
    }
    fn write(
        &self,
        [h, w]: [usize; 2],
        out: &mut [T],
        f: impl Fn(usize, usize, usize, usize) -> T,
    ) {
        if out.is_empty() {
            return;
        }
        for (b, batch) in out.chunks_exact_mut(h * w * self.channels).enumerate() {
            match self.layout {
                SpatialLayout::ChannelsFirst => {
                    for (ch, plane) in batch.chunks_exact_mut(h * w).enumerate() {
                        for (y, row) in plane.chunks_exact_mut(w).enumerate() {
                            for (col, v) in row.iter_mut().enumerate() {
                                *v = f(b, ch, y, col);
                            }
                        }
                    }
                }
                SpatialLayout::ChannelsLast => {
                    for (y, row) in batch.chunks_exact_mut(w * self.channels).enumerate() {
                        for (col, pixel) in row.chunks_exact_mut(self.channels).enumerate() {
                            for (ch, v) in pixel.iter_mut().enumerate() {
                                *v = f(b, ch, y, col);
                            }
                        }
                    }
                }
            }
        }
    }
    pub fn resize(&self, [oh, ow]: [usize; 2], options: ResizeOptions, out: &mut [T]) {
        if out.is_empty() {
            return;
        }
        let (h, w) = (self.height, self.width);
        if options.mode != ResizeMode::Linear {
            let exact = options.mode == ResizeMode::NearestExact;
            let rows: Vec<_> = (0..oh).map(|y| nearest(y, h, oh, exact)).collect();
            let cols: Vec<_> = (0..ow).map(|x| nearest(x, w, ow, exact)).collect();
            return self.write([oh, ow], out, |b, ch, y, x| {
                self.at(b, ch, rows[y], cols[x])
            });
        }
        let rows: Vec<_> = (0..oh).map(|y| taps(y, h, oh, options)).collect();
        let cols: Vec<_> = (0..ow).map(|x| taps(x, w, ow, options)).collect();
        self.write([oh, ow], out, |b, ch, y, col| {
            let ys = rows[y].clone();
            let xs = &cols[col];
            let mut value = 0.;
            let mut total = 0.;
            for (iy, wy) in ys {
                for (ix, wx) in xs.clone() {
                    let weight = wy * wx;
                    value += weight * ReduceElement::to_f64(self.at(b, ch, iy, ix));
                    total += weight;
                }
            }
            <T as ReduceElement>::from_f64(value / total)
        })
    }
    pub fn grid(
        &self,
        coords: &[T],
        [oh, ow]: [usize; 2],
        options: GridSampleOptions,
        out: &mut [T],
    ) {
        let (h, w) = (self.height, self.width);
        self.write([oh, ow], out, |b, ch, y, col| {
            let i = ((b * oh + y) * ow + col) * 2;
            let sx = position(ReduceElement::to_f64(coords[i]), w, options);
            let sy = position(ReduceElement::to_f64(coords[i + 1]), h, options);
            let zero = <T as ReduceElement>::zero();
            if !sx.is_finite() || !sy.is_finite() {
                return zero;
            }
            let sample = |iy: f64, ix: f64| {
                if ix < 0. || ix >= w as f64 || iy < 0. || iy >= h as f64 {
                    zero
                } else {
                    self.at(b, ch, iy as usize, ix as usize)
                }
            };
            if options.mode == ResizeMode::Nearest {
                return sample(sy.round_ties_even(), sx.round_ties_even());
            }
            let (x0, y0) = (sx.floor(), sy.floor());
            let (dx, dy) = (sx - x0, sy - y0);
            let mut sum = 0.;
            for (iy, wy) in [(y0, 1. - dy), (y0 + 1., dy)] {
                for (ix, wx) in [(x0, 1. - dx), (x0 + 1., dx)] {
                    if wx > 0. && wy > 0. {
                        sum += wx * wy * ReduceElement::to_f64(sample(iy, ix));
                    }
                }
            }
            <T as ReduceElement>::from_f64(sum)
        })
    }
    pub fn adaptive(&self, [oh, ow]: [usize; 2], avg: bool, out: &mut [T]) {
        let range = |i: usize, n: usize, m: usize| {
            let (i, n, m) = (i as u128, n as u128, m as u128);
            (i * n / m) as usize..((i + 1) * n).div_ceil(m) as usize
        };
        self.write([oh, ow], out, |b, ch, y, col| {
            let ys = range(y, self.height, oh);
            let xs = range(col, self.width, ow);
            let count = ys.len() as f64 * xs.len() as f64;
            let mut values = ys.flat_map(|iy| xs.clone().map(move |ix| self.at(b, ch, iy, ix)));
            if avg {
                T::from_f64(values.map(ReduceElement::to_f64).sum::<f64>() / count)
            } else {
                values
                    .next()
                    .map(|first| {
                        values.fold(first, |a, v| if v.is_nan() || v.greater(a) { v } else { a })
                    })
                    .unwrap_or_else(T::zero)
            }
        })
    }
}
pub fn fold<T: ReduceElement>(x: &[T], offsets: impl Iterator<Item = usize>, out: &mut [T]) {
    out.fill(T::zero());
    for (&v, j) in x.iter().zip(offsets) {
        out[j] = out[j].add(v)
    }
}
pub fn fold2d<T: ReduceElement>(
    x: &[T],
    [h, w]: [usize; 2],
    [kh, kw]: [usize; 2],
    [oh, ow]: [usize; 2],
    channels: usize,
    opts: ConvOptions<2>,
    out: &mut [T],
) {
    out.fill(T::zero());
    if out.is_empty() {
        return;
    }
    for b in 0..out.len() / (h * w * channels) {
        for ch in 0..channels {
            for ky in 0..kh {
                for kx in 0..kw {
                    let row = ((b * channels + ch) * kh + ky) * kw + kx;
                    for iy in 0..oh {
                        let y = (iy * opts.stride[0] + ky * opts.dilation[0])
                            .wrapping_sub(opts.padding[0]);
                        if y >= h {
                            continue;
                        }
                        for ix in 0..ow {
                            let col = (ix * opts.stride[1] + kx * opts.dilation[1])
                                .wrapping_sub(opts.padding[1]);
                            if col >= w {
                                continue;
                            }
                            let j = index([channels, h, w], opts.layout, b, ch, y, col);
                            out[j] = out[j].add(x[(row * oh + iy) * ow + ix])
                        }
                    }
                }
            }
        }
    }
}
