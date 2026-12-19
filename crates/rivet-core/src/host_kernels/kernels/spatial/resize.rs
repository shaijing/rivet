use super::*;
use crate::{GridPadding, GridSampleOptions, ResizeMode, ResizeOptions};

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

pub(crate) fn resize(
    x: HostInput<'_>,
    [oh, ow]: [usize; 2],
    options: ResizeOptions,
) -> Result<HostOutput> {
    let [n, c, h, w] = *x.layout.dims() else {
        unreachable!("canonical image")
    };
    if oh == 0 || ow == 0 {
        return Err(invalid("interpolate", "output size must be positive"));
    }
    if options.mode != ResizeMode::Linear && (options.align_corners || options.antialias) {
        return Err(invalid(
            "interpolate",
            "align_corners and antialias require linear interpolation",
        ));
    }
    if options.align_corners && options.antialias {
        return Err(invalid(
            "interpolate",
            "antialias requires pixel-center coordinates",
        ));
    }
    let shape = [n, c, oh, ow];
    if options.mode != ResizeMode::Linear {
        let exact = options.mode == ResizeMode::NearestExact;
        let rows = axis_table(x, oh, |y| nearest(y, h, oh, exact))?;
        let cols = axis_table(x, ow, |col| nearest(col, w, ow, exact))?;
        return dispatch!(x, |T| image::<T, _>(x, |src| write(
            shape,
            options.layout,
            |b, ch, y, col| { src.at(b, ch, rows[y], cols[col]) }
        )));
    }
    let rows = axis_table(x, oh, |y| taps(y, h, oh, options))?;
    let cols = axis_table(x, ow, |col| taps(col, w, ow, options))?;
    floats!(x, |T| image::<T, _>(x, |src| write(
        shape,
        options.layout,
        |b, ch, y, col| {
            let ys = rows[y].clone();
            let xs = &cols[col];
            let mut value = 0.;
            let mut total = 0.;
            for (iy, wy) in ys {
                for (ix, wx) in xs.clone() {
                    let weight = wy * wx;
                    value += weight * ReduceElement::to_f64(src.at(b, ch, iy, ix));
                    total += weight;
                }
            }
            <T as ReduceElement>::from_f64(value / total)
        }
    )))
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

pub(crate) fn grid(
    x: HostInput<'_>,
    grid: HostInput<'_>,
    options: GridSampleOptions,
) -> Result<HostOutput> {
    let [n, c, h, w] = *x.layout.dims() else {
        unreachable!("canonical image")
    };
    let [batches, oh, ow, components] = *grid.layout.dims() else {
        unreachable!("canonical grid")
    };
    if n != batches || components != 2 {
        return Err(invalid(
            "grid_sample_2d",
            "grid must have matching batch and two coordinate components",
        ));
    }
    if options.mode == ResizeMode::NearestExact {
        return Err(invalid("grid_sample_2d", "expected nearest or bilinear"));
    }
    floats!(x, |T| image::<T, _>(x, |src| image::<T, _>(
        grid,
        |coords| write([n, c, oh, ow], options.layout, |b, ch, y, col| {
            let sx = position(ReduceElement::to_f64(coords.at(b, y, col, 0)), w, options);
            let sy = position(ReduceElement::to_f64(coords.at(b, y, col, 1)), h, options);
            let zero = <T as ReduceElement>::zero();
            if !sx.is_finite() || !sy.is_finite() {
                return zero;
            }
            let sample = |iy: f64, ix: f64| {
                if ix < 0. || ix >= w as f64 || iy < 0. || iy >= h as f64 {
                    zero
                } else {
                    src.at(b, ch, iy as usize, ix as usize)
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
    )))
}
