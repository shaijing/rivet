use super::*;
use rivet_kernels::spatial::*;

pub(super) fn apply<E: Element>(
    id: OpId,
    p: &P,
    x: &[Input<'_>],
    shape: &[usize],
    out: &mut [E],
) -> Result<()> {
    use OpId::*;
    let src = x[0].slice::<E>()?;
    let dims = x[0].dims();
    let image = |layout, signal: bool| {
        let end = dims.len() - usize::from(layout == SpatialLayout::ChannelsLast);
        Image {
            values: src,
            channels: if end < dims.len() {
                dims[end]
            } else {
                dims[end - if signal { 2 } else { 3 }]
            },
            height: if signal { 1 } else { dims[end - 2] },
            width: dims[end - 1],
            layout,
        }
    };
    let err = |op, reason| Error::InvalidArgument { op, reason };
    match *p {
        P::Fold { dim, step, .. } => {
            let axis = crate::tensor::resolve_axis(dim, shape.len())?;
            let layout =
                crate::Layout::contiguous(shape)
                    .as_ref()
                    .unfold(axis, dims[shape.len()], step)?;
            fold(src, layout.as_ref().strided_index(), out)
        }
        P::Fold2d {
            output_size,
            kernel_size,
            options,
        } => {
            if options.groups != 1 || options.output_padding != [0, 0] {
                return Err(err(
                    "fold2d",
                    "fold requires one group and zero output padding",
                ));
            }
            let size = |i: usize| {
                crate::tensor::ops::window_len(
                    output_size[i],
                    kernel_size[i],
                    options.stride[i],
                    options.padding[i],
                    options.dilation[i],
                    false,
                    0,
                )
            };
            fold2d(
                src,
                output_size,
                kernel_size,
                [size(0)?, size(1)?],
                dims[dims.len() - 2] / kernel_size[0] / kernel_size[1],
                options,
                out,
            )
        }
        P::Size2d { size, layout } if matches!(id, AdaptiveMaxPool2d | AdaptiveAvgPool2d) => {
            image(layout, false).adaptive(size, id == AdaptiveAvgPool2d, out)
        }
        P::Grid { options } => {
            if options.mode == ResizeMode::NearestExact {
                return Err(err("grid_sample_2d", "expected nearest or bilinear"));
            }
            let d = x[1].dims();
            image(options.layout, false).grid(
                x[1].slice()?,
                [d[d.len() - 3], d[d.len() - 2]],
                options,
                out,
            )
        }
        _ => {
            let (size, opts, signal) = match *p {
                P::Size1d { size, layout } => (
                    [1, size],
                    ResizeOptions {
                        layout,
                        ..Default::default()
                    },
                    true,
                ),
                P::Size2d { size, layout } => (
                    size,
                    ResizeOptions {
                        layout,
                        ..Default::default()
                    },
                    false,
                ),
                P::Bilinear {
                    size,
                    layout,
                    align_corners,
                } => (
                    size,
                    ResizeOptions {
                        layout,
                        align_corners,
                        mode: ResizeMode::Linear,
                        ..Default::default()
                    },
                    false,
                ),
                P::Resize1d { size, options } => ([1, size], options, true),
                P::Resize2d { size, options } => (size, options, false),
                _ => return Err(invalid(id)),
            };
            if opts.mode != ResizeMode::Linear && (opts.align_corners || opts.antialias) {
                return Err(err(
                    "interpolate",
                    "align_corners and antialias require linear interpolation",
                ));
            }
            if opts.align_corners && opts.antialias {
                return Err(err(
                    "interpolate",
                    "antialias requires pixel-center coordinates",
                ));
            }
            if opts.mode == ResizeMode::Linear && !E::DTYPE.is_float() {
                return Err(Error::UnsupportedDTypeForOp {
                    op: id.name(),
                    dtype: E::DTYPE,
                });
            }
            image(opts.layout, signal).resize(size, opts, out)
        }
    }
    Ok(())
}
