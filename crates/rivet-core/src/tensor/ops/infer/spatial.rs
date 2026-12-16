use super::super::{Transform, spectral::spectrum_shape, window_len};
use super::*;

pub(crate) fn spectral_op(c: &Context) -> Result<Vec<InferredTensor>> {
    c.uniform()?;
    let p = c.p;
    let d = c.x().dims();
    let kind = match c.id {
        Fft => Transform::Real,
        FftComplex => Transform::Complex,
        Ifft => Transform::Inverse,
        Rfft => Transform::OneSided,
        Irfft => Transform::InverseReal,
        Stft => {
            let n = c.n()?;
            let step = p.step.unwrap_or((n / 4).max(1));
            c.require(n > 0 && step > 0, "invalid FFT or hop length")?;
            if c.xs.len() == 2 {
                let w = c.xs[1].dims();
                c.require(w.len() == 1 && w[0] > 0 && w[0] <= n, "invalid window")?;
            }
            let (&len, leading) = d.split_last().ok_or(c.err("expected signal"))?;
            let padded = add(
                len,
                if p.center.unwrap_or(true) {
                    n / 2 * 2
                } else {
                    0
                },
            )?;
            let frames = if padded < n {
                0
            } else {
                1 + (padded - n) / step
            };
            let mut out = leading.to_vec();
            out.extend([
                if p.onesided.unwrap_or(true) {
                    n / 2 + 1
                } else {
                    n
                },
                frames,
                2,
            ]);
            return c.like(&out);
        }
        _ => return Err(c.err("unexpected spectral rule")),
    };
    let (out, _, _) = spectrum_shape(d, p.dim.unwrap_or(-1), p.n, kind)?;
    c.like(&out)
}

fn window(
    c: &Context,
    i: usize,
    len: usize,
    k: usize,
    pool: bool,
    transpose: bool,
) -> Result<usize> {
    let p = c.p;
    let stride = p.stride.get(i).copied().unwrap_or(if pool { k } else { 1 });
    let (left, right) = p.padding.get(i).copied().unwrap_or_default();
    c.require(
        left == right && len > 0,
        "expected symmetric padding and nonempty input",
    )?;
    window_len(
        len,
        k,
        stride,
        left,
        p.dilation.get(i).copied().unwrap_or(1),
        transpose,
        p.output_padding.get(i).copied().unwrap_or(0),
    )
}

pub(crate) fn spatial_op(c: &Context) -> Result<Vec<InferredTensor>> {
    c.uniform()?;
    let p = c.p;
    let mut d = c.x().dims().to_vec();
    let r = d.len();
    if c.id == Fold {
        let k = d.pop().ok_or(c.err("expected windows"))?;
        let axis = resolve(c.dim()?, d.len())?;
        d[axis] = c.size()?;
        Shape::from(d.as_slice()).checked_elem_count()?;
        same_shape(
            Layout::contiguous(d.as_slice())
                .unfold(axis, k, p.step.unwrap_or(1))?
                .dims(),
            c.x().dims(),
        )?;
        return c.like(&d);
    }
    let n = if matches!(
        c.id,
        Interpolate1d | UpsampleNearest1d | Conv1d | ConvTranspose1d
    ) {
        1
    } else {
        2
    };
    for len in [
        p.stride.len(),
        p.padding.len(),
        p.dilation.len(),
        p.output_padding.len(),
    ] {
        c.require(len == 0 || len == n, "invalid spatial option rank")?;
    }
    if c.id == Fold2d {
        c.require(
            matches!(r, 2 | 3) && p.kernel.len() == 2 && p.size.len() == 2,
            "invalid fold dimensions",
        )?;
        let area = mul(p.kernel[0], p.kernel[1])?;
        c.require(
            area > 0 && d[r - 2].is_multiple_of(area),
            "invalid column width",
        )?;
        let cols = mul(
            window(c, 0, p.size[0], p.kernel[0], false, false)?,
            window(c, 1, p.size[1], p.kernel[1], false, false)?,
        )?;
        c.require(cols == d[r - 1], "invalid column count")?;
        let channels = d[r - 2] / area;
        d.truncate(r - 2);
        d.extend(&p.size);
        d.insert(if p.channels_last { d.len() } else { r - 2 }, channels);
        return c.like(&d);
    }
    c.require(r == n + 1 || r == n + 2, "unexpected spatial rank")?;
    let start = r - n - usize::from(p.channels_last);
    let ch = if p.channels_last { r - 1 } else { start - 1 };
    c.require(!d[start..start + n].contains(&0), "empty spatial axis")?;
    match c.id {
        Conv1d | Conv2d | ConvTranspose1d | ConvTranspose2d => {
            let w = c.xs[1].dims();
            let groups = p.groups.unwrap_or(1);
            let trans = matches!(c.id, ConvTranspose1d | ConvTranspose2d);
            c.require(
                groups > 0 && w.len() == n + 2,
                "invalid groups or weight rank",
            )?;
            let (input, output) = if trans {
                (w[0], mul(w[1], groups)?)
            } else {
                (mul(w[1], groups)?, w[0])
            };
            c.require(
                input == d[ch] && input.is_multiple_of(groups) && output.is_multiple_of(groups),
                "incompatible channel count",
            )?;
            if c.xs.len() == 3 {
                same_shape(c.xs[2].dims(), &[output])?;
            }
            d[ch] = output;
            for i in 0..n {
                d[start + i] = window(c, i, d[start + i], w[2 + i], false, trans)?;
            }
        }
        MaxPool2d | AvgPool2d => {
            c.require(p.kernel.len() == 2, "expected kernel size")?;
            for i in 0..2 {
                d[start + i] = window(c, i, d[start + i], p.kernel[i], true, false)?;
            }
        }
        GridSample2d => {
            let g = c.xs[1].dims();
            c.require(
                g.len() == r && g[r - 1] == 2 && (r == 3 || g[0] == d[0]),
                "invalid grid shape",
            )?;
            d[start..start + 2].copy_from_slice(&g[r - 3..r - 1]);
        }
        _ => {
            c.require(
                p.size.len() == n && !p.size.contains(&0),
                "invalid resize dimensions",
            )?;
            d[start..start + n].copy_from_slice(&p.size);
        }
    }
    c.like(&d)
}
