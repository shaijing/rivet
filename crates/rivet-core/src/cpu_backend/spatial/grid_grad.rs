//! Derivatives on the forward interpolation cell. Images are NCHW, the
//! final grid axis always stores (x,y), including for channels-last images.
use super::*;
use crate::{GridPadding, GridSampleOptions, ResizeMode};

#[derive(Clone, Copy)]
struct Axis {
    low: f64,
    fraction: f64,
    slope: f64,
}

impl Axis {
    fn new(raw: f64, size: usize, options: GridSampleOptions) -> Self {
        let p = resize::position(raw, size, options);
        if options.mode == ResizeMode::Nearest {
            return Self {
                low: p.round_ties_even(),
                fraction: 0.,
                slope: 0.,
            };
        }
        let extent = (size - 1) as f64;
        let scale = if options.align_corners {
            extent
        } else {
            size as f64
        } * 0.5;
        // At a clamp or reflection turn, use the constant-side derivative.
        let slope = if !raw.is_finite()
            || (options.padding != GridPadding::Zeros && (p <= 0. || p >= extent))
        {
            0.
        } else if options.padding == GridPadding::Reflection && (raw + 1.).rem_euclid(4.) > 2. {
            -scale
        } else {
            scale
        };
        Self {
            low: p.floor(),
            fraction: p - p.floor(),
            slope,
        }
    }
    fn taps(self, size: usize) -> impl Iterator<Item = (usize, f64, f64)> {
        [
            (self.low, 1. - self.fraction, -self.slope),
            (self.low + 1., self.fraction, self.slope),
        ]
        .into_iter()
        .filter_map(move |(i, w, d)| {
            (i >= 0. && i < size as f64 && (w != 0. || d != 0.)).then_some((i as usize, w, d))
        })
    }
}

#[derive(Clone, Copy)]
struct Tap {
    row: usize,
    col: usize,
    w: f64,
    dx: f64,
    dy: f64,
    dxy: f64,
}

fn taps<T: ReduceElement>(
    grid: Image<'_, T>,
    [b, i, j]: [usize; 3],
    [h, w]: [usize; 2],
    options: GridSampleOptions,
) -> impl Iterator<Item = Tap> {
    let x = Axis::new(grid.at(b, i, j, 0).to_f64(), w, options);
    let y = Axis::new(grid.at(b, i, j, 1).to_f64(), h, options);
    y.taps(h).flat_map(move |(row, wy, sy)| {
        x.taps(w).map(move |(col, wx, sx)| Tap {
            row,
            col,
            w: wx * wy,
            dx: sx * wy,
            dy: wx * sy,
            dxy: sx * sy,
        })
    })
}

impl Tap {
    fn directional<T: ReduceElement>(
        &self,
        u: Image<'_, T>,
        v: Option<Image<'_, T>>,
        b: usize,
        i: usize,
        j: usize,
    ) -> f64 {
        let (dx, dy) = v.map_or((self.dx, self.dy), |v| {
            (
                weighted(self.dxy, v.at(b, i, j, 1)),
                weighted(self.dxy, v.at(b, i, j, 0)),
            )
        });
        weighted(dx, u.at(b, i, j, 0)) + weighted(dy, u.at(b, i, j, 1))
    }
}

fn optional<T: WithDType, R>(
    x: Option<&Tensor>,
    f: impl FnOnce(Option<Image<'_, T>>) -> Result<R>,
) -> Result<R> {
    match x {
        Some(t) => image(t, |img| f(Some(img))),
        None => f(None),
    }
}

// With a direction, differentiate the input pullback with respect to
// the grid. Otherwise scatter the usual interpolation weights.
pub(crate) fn input(
    seed: &Tensor,
    grid: &Tensor,
    shape: [usize; 4],
    opts: GridSampleOptions,
    direction: Option<&Tensor>,
    second: Option<&Tensor>,
) -> Result<Tensor> {
    let [n, c, h, w] = shape;
    let result = Tensor::zeros(shape, seed.dtype(), seed.device())?;
    if seed.elem_count() == 0 {
        return Ok(result);
    }
    let mut result = result
        .try_into_exclusive()
        .map_err(|_| Error::StorageAliasConflict {
            op: "grid_sample_2d_backward",
        })?;
    let crate::Storage::Cpu(storage) = &mut result.storage;
    floats!(grid, |T| image::<T, _>(grid, |q| image::<T, _>(
        seed,
        |g| optional::<T, _>(direction, |v| optional::<T, _>(second, |other| {
            let dst = T::cpu_storage_as_mut_slice(storage)?;
            for b in 0..n {
                for i in 0..grid.dims()[1] {
                    for j in 0..grid.dims()[2] {
                        for t in taps(q, [b, i, j], [h, w], opts) {
                            let weight = v.map_or(t.w, |u| t.directional(u, other, b, i, j));
                            if weight == 0. {
                                continue;
                            }
                            for k in 0..c {
                                let p = ((b * c + k) * h + t.row) * w + t.col;
                                dst[p] = dst[p].add(<T as ReduceElement>::from_f64(
                                    weight * g.at(b, k, i, j).to_f64(),
                                ));
                            }
                        }
                    }
                }
            }
            Ok(())
        }))
    )))?;
    Ok(result.into_tensor())
}

fn weighted<T: ReduceElement>(weight: f64, value: T) -> f64 {
    if weight == 0. {
        0.
    } else {
        weight * value.to_f64()
    }
}

// A bilinear interpolant has only mixed coordinate curvature inside
// the selected cell. The cross coefficient multiplies the opposite axis.
pub(crate) fn coordinates(
    seed: &Tensor,
    x: &Tensor,
    grid: &Tensor,
    opts: GridSampleOptions,
    direction: Option<&Tensor>,
) -> Result<Tensor> {
    if opts.mode == ResizeMode::Nearest || seed.elem_count() == 0 {
        return grid.zeros_like();
    }
    let [n, c, h, w] = *x.dims() else {
        unreachable!("canonical image")
    };
    floats!(grid, |T| image::<T, _>(grid, |q| image::<T, _>(
        seed,
        |g| image::<T, _>(x, |src| optional::<T, _>(direction, |v| {
            Tensor::from_exact_writer(grid.shape(), grid.device(), |out| {
                for b in 0..n {
                    for i in 0..grid.dims()[1] {
                        for j in 0..grid.dims()[2] {
                            let (mut gx, mut gy) = (0., 0.);
                            for t in taps(q, [b, i, j], [h, w], opts) {
                                let (dx, dy) = v.map_or((t.dx, t.dy), |u| {
                                    (
                                        weighted(t.dxy, u.at(b, i, j, 1)),
                                        weighted(t.dxy, u.at(b, i, j, 0)),
                                    )
                                });
                                if dx == 0. && dy == 0. {
                                    continue;
                                }
                                let mut dot = 0.;
                                for k in 0..c {
                                    dot += g.at(b, k, i, j).to_f64()
                                        * src.at(b, k, t.row, t.col).to_f64();
                                }
                                if dx != 0. {
                                    gx += dx * dot;
                                }
                                if dy != 0. {
                                    gy += dy * dot;
                                }
                            }
                            out.write_next(<T as ReduceElement>::from_f64(gx))?;
                            out.write_next(<T as ReduceElement>::from_f64(gy))?;
                        }
                    }
                }
                Ok(())
            })
        }))
    )))
}

pub(crate) fn tangent(
    x: &Tensor,
    grid: &Tensor,
    direction: &Tensor,
    second: Option<&Tensor>,
    opts: GridSampleOptions,
) -> Result<Tensor> {
    let [n, c, h, w] = *x.dims() else {
        unreachable!("canonical image")
    };
    let shape = [n, c, grid.dims()[1], grid.dims()[2]];
    floats!(x, |T| image::<T, _>(x, |src| image::<T, _>(grid, |q| {
        image::<T, _>(direction, |v| {
            optional::<T, _>(second, |other| {
                write(x, shape, SpatialLayout::ChannelsFirst, |b, k, i, j| {
                    let mut sum = 0.;
                    for t in taps(q, [b, i, j], [h, w], opts) {
                        let d = t.directional(v, other, b, i, j);
                        sum += weighted(d, src.at(b, k, t.row, t.col));
                    }
                    <T as ReduceElement>::from_f64(sum)
                })
            })
        })
    })))
}
