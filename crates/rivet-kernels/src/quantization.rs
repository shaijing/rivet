use crate::ReduceElement;

pub fn parameters(lo: f64, hi: f64) -> (f64, f64) {
    let span = hi - lo;
    let scale = if span == 0. {
        1.
    } else if span.is_infinite() {
        hi / 255. - lo / 255.
    } else {
        (span / 255.).max(f64::from_bits(1))
    };
    (scale, (-lo / scale).round_ties_even())
}
pub fn quantize<T: ReduceElement>(
    x: &[T],
    inner: usize,
    scales: &[f64],
    zeros: &[u8],
    out: &mut [u8],
) -> bool {
    for (i, (&v, o)) in x.iter().zip(out).enumerate() {
        let c = i / inner % scales.len();
        let v = v.to_f64();
        if !v.is_finite() {
            return false;
        }
        *o = ((v / scales[c]).round_ties_even() + zeros[c % zeros.len()] as f64) as u8
    }
    true
}
pub fn dynamic<T: ReduceElement>(
    x: &[T],
    inner: usize,
    scales: &mut [f64],
    zeros: &mut [u8],
    out: &mut [u8],
) -> bool {
    let mut ranges = vec![(0f64, 0f64); scales.len()];
    for (i, &v) in x.iter().enumerate() {
        let v = v.to_f64();
        let p = &mut ranges[i / inner % scales.len()];
        p.0 = p.0.min(v);
        p.1 = p.1.max(v)
    }
    for ((scale, zero), (lo, hi)) in scales.iter_mut().zip(zeros.iter_mut()).zip(ranges) {
        let (s, z) = parameters(lo, hi);
        *scale = s;
        *zero = z as u8;
    }
    quantize(x, inner, scales, zeros, out)
}
pub fn dequantize<T: ReduceElement>(
    x: &[u8],
    inner: usize,
    scales: &[f64],
    zeros: &[u8],
    out: &mut [T],
) {
    for (i, (&v, o)) in x.iter().zip(out).enumerate() {
        let c = i / inner % scales.len();
        *o = T::from_f64((v as f64 - zeros[c % zeros.len()] as f64) * scales[c])
    }
}
