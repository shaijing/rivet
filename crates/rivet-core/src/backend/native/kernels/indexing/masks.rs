//! Typed mask kernels. Inputs are borrowed from validated tensor layouts.
use crate::CpuStorage;
use crate::backend::native::CpuElement;
use crate::backend::native::adapter::{native_output, parts};
use crate::tensor::ops::Tolerance;
use crate::tensor::ops::element::ReduceElement;
use crate::{Error, LayoutRef, Result, Shape, StridedIndex};
use crate::{PrimitiveOp, primitives};
use half::{bf16, f16};

use crate::OpParams;

cpu_kernels! { KERNELS;
    MASK => [
        LogicalNot: Structured(unary),
        LogicalAnd: Structured(binary),
        LogicalOr: Structured(binary),
        LogicalXor: Structured(binary),
        Any: Structured(unary),
        All: Structured(unary),
        AnyDim: Structured(axis_keep),
        AllDim: Structured(axis_keep),
    ],
    INTEGERS => [
        OneHot: Structured(|[x], OpParams::Count(n), _shape|
            primitives::OneHot.eager([x], *n)),
        OneHotFill: Structured(|[x], OpParams::OneHotFill { num_classes, dim, on_value, off_value, ignore_index }, _shape|
            one_hot_fill(x, *num_classes, *dim, *on_value, *off_value, *ignore_index)),
        OneHotAs: Structured(|[x], OpParams::OneHotAs { num_classes, dim, dtype, ignore_index }, _shape|
            primitives::OneHotAs.eager([x], (*num_classes, *dim, *dtype, *ignore_index))),
    ],
    ALL => [
        IsNan: Structured(unary),
        IsInf: Structured(unary),
        IsFinite: Structured(unary),
        ContainsNan: Structured(unary),
        MaskSelect: Structured(binary),
        Argwhere: Structured(unary),
        NanToNum: Structured(|[x], OpParams::NanToNum { nan, posinf, neginf }, _shape|
            primitives::NanToNum.eager([x], (*nan, *posinf, *neginf))),
        IsClose: Structured(|[x, y], OpParams::Close { rtol, atol, equal_nan }, _shape|
            primitives::IsClose.eager([x, y], (*rtol, *atol, *equal_nan))),
        AllClose: Structured(|[x, y], OpParams::Close { rtol, atol, equal_nan }, _shape|
            primitives::AllClose.eager([x, y], (*rtol, *atol, *equal_nan))),
        Nonzero: Composite,
    ],
}

macro_rules! dispatch {
    ($storage:expr, |$values:ident| $body:expr) => {
        match $storage {
            CpuStorage::U8($values) => $body,
            CpuStorage::U32($values) => $body,
            CpuStorage::I16($values) => $body,
            CpuStorage::I32($values) => $body,
            CpuStorage::I64($values) => $body,
            CpuStorage::F16($values) => $body,
            CpuStorage::BF16($values) => $body,
            CpuStorage::F32($values) => $body,
            CpuStorage::F64($values) => $body,
        }
    };
}

fn u8_values(storage: &CpuStorage) -> Result<&[u8]> {
    u8::cpu_storage_as_slice(storage)
}

fn map<T: Copy, U: CpuElement>(
    values: &[T],
    layout: LayoutRef<'_>,
    f: impl Fn(T) -> U,
) -> Result<CpuStorage> {
    U::into_cpu_storage_writer(layout.checked_elem_count()?, |out| {
        let (split, len, stride) = layout.strided_suffix(0);
        for start in layout.block_offsets(split) {
            match stride {
                0 => out.extend_repeated(f(values[start]), len)?,
                1 => out.extend_exact(values[start..start + len].iter().copied().map(&f))?,
                _ => out.extend_exact((0..len).map(|i| f(values[start + i * stride])))?,
            }
        }
        Ok(())
    })
}

fn classify(
    storage: &CpuStorage,
    layout: LayoutRef<'_>,
    predicate: impl Fn(f64) -> bool,
) -> Result<CpuStorage> {
    macro_rules! float {
        ($v:expr) => {
            map($v.as_slice(), layout, |x| u8::from(predicate(f64::from(x))))
        };
    }
    match storage {
        CpuStorage::F16(v) => float!(v),
        CpuStorage::BF16(v) => float!(v),
        CpuStorage::F32(v) => float!(v),
        CpuStorage::F64(v) => float!(v),
        _ => {
            let n = layout.checked_elem_count()?;
            u8::into_cpu_storage_writer(n, |out| out.extend_repeated(u8::from(predicate(0.)), n))
        }
    }
}

fn contains_nan(storage: &CpuStorage, layout: LayoutRef<'_>) -> bool {
    fn has_nan<T: ReduceElement>(values: &[T], layout: LayoutRef<'_>) -> bool {
        let (split, len, stride) = layout.strided_suffix(0);
        layout.block_offsets(split).any(|start| match stride {
            0 => values[start].is_nan(),
            1 => values[start..start + len].iter().copied().any(T::is_nan),
            _ => (0..len).any(|i| values[start + i * stride].is_nan()),
        })
    }
    match storage {
        CpuStorage::F16(v) => has_nan(v.as_slice(), layout),
        CpuStorage::BF16(v) => has_nan(v.as_slice(), layout),
        CpuStorage::F32(v) => has_nan(v.as_slice(), layout),
        CpuStorage::F64(v) => has_nan(v.as_slice(), layout),
        _ => false,
    }
}

fn nan_to_num(
    storage: &CpuStorage,
    layout: LayoutRef<'_>,
    nan: f64,
    posinf: Option<f64>,
    neginf: Option<f64>,
) -> Result<CpuStorage> {
    macro_rules! replace {
        ($values:expr, $t:ty) => {{
            let nan = <$t as ReduceElement>::from_f64(nan);
            let posinf = posinf
                .map(<$t as ReduceElement>::from_f64)
                .unwrap_or(<$t>::MAX);
            let neginf = neginf
                .map(<$t as ReduceElement>::from_f64)
                .unwrap_or(<$t>::MIN);
            map($values.as_slice(), layout, |v| {
                if v.is_nan() {
                    nan
                } else if v == <$t>::INFINITY {
                    posinf
                } else if v == <$t>::NEG_INFINITY {
                    neginf
                } else {
                    v
                }
            })
        }};
    }
    match storage {
        CpuStorage::F16(v) => replace!(v, f16),
        CpuStorage::BF16(v) => replace!(v, bf16),
        CpuStorage::F32(v) => replace!(v, f32),
        CpuStorage::F64(v) => replace!(v, f64),
        _ => Err(Error::UnsupportedDTypeForOp {
            op: "nan_to_num",
            dtype: storage.dtype(),
        }),
    }
}

fn logical(
    lhs: (&CpuStorage, LayoutRef<'_>),
    rhs: (&CpuStorage, LayoutRef<'_>),
    op: impl Fn(bool, bool) -> bool,
) -> Result<CpuStorage> {
    let a = u8_values(lhs.0)?;
    let b = u8_values(rhs.0)?;
    u8::into_cpu_storage_iter(
        lhs.1
            .strided_index()
            .zip(rhs.1.strided_index())
            .map(|(i, j)| u8::from(op(a[i] != 0, b[j] != 0))),
    )
}

fn reduce_truth(
    storage: &CpuStorage,
    layout: LayoutRef<'_>,
    dim: Option<usize>,
    all: bool,
    shape: &Shape,
) -> Result<CpuStorage> {
    let data = u8_values(storage)?;
    let count = shape.checked_elem_count()?;
    u8::into_cpu_storage_writer(count, |out| {
        if count == 0 {
            return Ok(());
        }
        if layout.elem_count() == 0 {
            return out.extend_repeated(u8::from(all), count);
        }
        let test = |i: usize| (data[i] != 0) != all;
        if let Some(axis) = dim {
            let mut dims = layout.dims().to_vec();
            let len = dims.remove(axis);
            let mut strides = layout.stride().to_vec();
            let step = strides.remove(axis);
            let starts = StridedIndex::new(&dims, &strides, layout.start_offset());
            out.extend_exact(starts.map(|start| {
                let found = if step == 0 {
                    test(start)
                } else {
                    (0..len).any(|i| test(start + i * step))
                };
                u8::from(all ^ found)
            }))
        } else {
            let (split, len, stride) = layout.strided_suffix(0);
            let found = layout.block_offsets(split).any(|start| {
                if stride == 0 {
                    test(start)
                } else {
                    (0..len).any(|i| test(start + i * stride))
                }
            });
            out.write_next(u8::from(all ^ found))
        }
    })
}

// Count first so compaction writes directly to an exact-size aligned allocation.
fn count_hits<T: Default + PartialEq>(values: &[T], layout: LayoutRef<'_>) -> usize {
    let (split, len, stride) = layout.strided_suffix(0);
    layout
        .block_offsets(split)
        .map(|start| match stride {
            0 => {
                if values[start] != T::default() {
                    len
                } else {
                    0
                }
            }
            // Bound each partial sum to a byte so the compiler can count
            // multiple mask lanes at once without widening each flag.
            1 => values[start..start + len]
                .chunks(128)
                .map(|chunk| {
                    chunk
                        .iter()
                        .map(|v| u8::from(*v != T::default()))
                        .sum::<u8>() as usize
                })
                .sum(),
            _ => (0..len)
                .filter(|&i| values[start + i * stride] != T::default())
                .count(),
        })
        .sum()
}

fn mask_select(
    input: (&CpuStorage, LayoutRef<'_>),
    mask: (&CpuStorage, LayoutRef<'_>),
) -> Result<CpuStorage> {
    fn select<T: CpuElement>(
        values: &[T],
        layout: LayoutRef<'_>,
        flags: &[u8],
        mask: LayoutRef<'_>,
        count: usize,
    ) -> Result<CpuStorage> {
        T::into_cpu_storage_writer(count, |out| {
            if count == 0 {
                return Ok(());
            }
            let (a_split, a_len, a_step) = layout.strided_suffix(0);
            let (b_split, b_len, b_step) = mask.strided_suffix(0);
            let split = a_split.max(b_split);
            let len = a_len.min(b_len);
            for (a, b) in layout.block_offsets(split).zip(mask.block_offsets(split)) {
                if a_step == 1 && b_step == 1 {
                    for (&x, &flag) in values[a..a + len].iter().zip(&flags[b..b + len]) {
                        if flag != 0 {
                            out.write_next(x)?;
                        }
                    }
                } else if b_step == 0 {
                    if flags[b] != 0 {
                        if a_step == 1 {
                            out.extend_from_slice(&values[a..a + len])?;
                        } else {
                            out.extend_exact((0..len).map(|i| values[a + i * a_step]))?;
                        }
                    }
                } else {
                    for i in 0..len {
                        if flags[b + i * b_step] != 0 {
                            out.write_next(values[a + i * a_step])?;
                        }
                    }
                }
            }
            Ok(())
        })
    }
    let flags = u8_values(mask.0)?;
    let count = count_hits(flags, mask.1);
    if count == input.1.elem_count() {
        return input.0.copy_logical(input.1);
    }
    dispatch!(input.0, |values| select(
        values.as_slice(),
        input.1,
        flags,
        mask.1,
        count
    ))
}

fn argwhere(storage: &CpuStorage, layout: LayoutRef<'_>) -> Result<(CpuStorage, Shape)> {
    fn coordinates<T: Default + PartialEq>(
        values: &[T],
        layout: LayoutRef<'_>,
    ) -> Result<(CpuStorage, Shape)> {
        let count = count_hits(values, layout);
        let shape = Shape::from([count, layout.dims().len()]);
        let output = i64::into_cpu_storage_writer(shape.checked_elem_count()?, |out| {
            if count == 0 || layout.dims().is_empty() {
                return Ok(());
            }
            let mut coords = vec![0i64; layout.dims().len()];
            for (linear, index) in layout.strided_index().enumerate() {
                if values[index] == T::default() {
                    continue;
                }
                let mut position = linear;
                for (coord, &size) in coords.iter_mut().zip(layout.dims()).rev() {
                    *coord = i64::try_from(position % size)
                        .map_err(|_| Error::ShapeElementCountOverflow)?;
                    position /= size;
                }
                out.extend_from_slice(&coords)?;
            }
            Ok(())
        })?;
        Ok((output, shape))
    }
    dispatch!(storage, |values| coordinates(values.as_slice(), layout))
}

/// Dispatch once per label tensor. No floating-point conversion is involved.
fn visit_labels(
    storage: &CpuStorage,
    layout: LayoutRef<'_>,
    classes: usize,
    ignore: Option<i64>,
    mut visit: impl FnMut(usize, usize),
) -> Result<()> {
    fn run<T: Into<i64> + Copy>(
        labels: &[T],
        layout: LayoutRef<'_>,
        num_classes: usize,
        ignore: Option<i64>,
        visit: &mut impl FnMut(usize, usize),
    ) -> Result<()> {
        for (i, index) in layout.strided_index().enumerate() {
            let label = labels[index].into();
            if Some(label) == ignore {
                continue;
            }
            let class = usize::try_from(label)
                .ok()
                .filter(|&c| c < num_classes)
                .ok_or(Error::InvalidClassIndex { label, num_classes })?;
            visit(i, class);
        }
        Ok(())
    }
    match storage {
        CpuStorage::U8(v) => run(v.as_slice(), layout, classes, ignore, &mut visit),
        CpuStorage::U32(v) => run(v.as_slice(), layout, classes, ignore, &mut visit),
        CpuStorage::I16(v) => run(v.as_slice(), layout, classes, ignore, &mut visit),
        CpuStorage::I32(v) => run(v.as_slice(), layout, classes, ignore, &mut visit),
        CpuStorage::I64(v) => run(v.as_slice(), layout, classes, ignore, &mut visit),
        _ => Err(Error::UnsupportedDTypeForOp {
            op: "one_hot",
            dtype: storage.dtype(),
        }),
    }
}

trait Close: CpuElement {
    fn close(self, rhs: Self, tol: Tolerance) -> bool;
}

macro_rules! int_close {
    ($($ty:ty),+) => {$(
        impl Close for $ty {
            fn close(self, rhs:Self, tol:Tolerance) -> bool {
                // Subtract in the integer domain first. Converting both
                // operands to f64 would conflate adjacent large i64 values.
                let distance = i64::from(self).abs_diff(i64::from(rhs));
                let limit = tol.atol + tol.rtol * (rhs as f64).abs();
                distance <= limit as u64
            }
        }
    )+};
}
int_close!(u8, u32, i16, i32, i64);

fn close_f64(a: f64, b: f64, tol: Tolerance) -> bool {
    if a == b {
        return true;
    }
    if !a.is_finite() || !b.is_finite() {
        return tol.equal_nan && a.is_nan() && b.is_nan();
    }
    let diff = (a - b).abs();
    let limit = tol.atol + tol.rtol * b.abs();
    if diff.is_infinite() && limit.is_infinite() {
        // Avoid inf <= inf when the finite comparison overflows.
        (a * 0.5 - b * 0.5).abs() <= tol.atol * 0.5 + tol.rtol * (b.abs() * 0.5)
    } else {
        diff <= limit
    }
}

macro_rules! float_close {
    ($($ty:ty),+) => {$(
        impl Close for $ty {
            fn close(self, rhs: Self, tol: Tolerance) -> bool {
                close_f64(f64::from(self), f64::from(rhs), tol)
            }
        }
    )+};
}
float_close!(f16, bf16, f32, f64);

fn compare_close(
    lhs: (&CpuStorage, LayoutRef<'_>),
    rhs: (&CpuStorage, LayoutRef<'_>),
    tol: Tolerance,
    mut output: Option<&mut crate::ExactOutput<u8>>,
) -> Result<bool> {
    fn compare<T: Close>(
        a: &[T],
        lhs: LayoutRef<'_>,
        rhs: (&CpuStorage, LayoutRef<'_>),
        tol: Tolerance,
        out: &mut Option<&mut crate::ExactOutput<u8>>,
    ) -> Result<bool> {
        let b = T::cpu_storage_as_slice(rhs.0)?;
        let mut pairs = lhs
            .strided_index()
            .zip(rhs.1.strided_index())
            .map(|(i, j)| a[i].close(b[j], tol));
        if let Some(out) = out {
            out.extend_exact(pairs.map(u8::from))?;
            Ok(true)
        } else {
            Ok(pairs.all(|hit| hit))
        }
    }
    dispatch!(lhs.0, |v| compare(
        v.as_slice(),
        lhs.1,
        rhs,
        tol,
        &mut output
    ))
}

fn one_hot_fill(
    x: &crate::Tensor,
    classes: usize,
    dim: isize,
    on: crate::OpScalar,
    off: crate::OpScalar,
    ignore: Option<i64>,
) -> crate::Result<crate::Tensor> {
    use crate::OpScalar;
    macro_rules! pair {
        ($ty:ty,$v:ident) => {
            if let (OpScalar::$v(a), OpScalar::$v(b)) = (on, off) {
                return primitives::OneHotFill.eager([x], (classes, dim, a, b, ignore));
            }
        };
    }
    crate::tensor::for_each_dtype!(pair);
    Err(crate::Error::DTypeMismatch {
        lhs: on.dtype(),
        rhs: off.dtype(),
    })
}

cpu_kernels!(@bind internal_kernel Classify (x, kind) {
    use crate::tensor::ops::internal_kernel::Classification::*;
    let (a, l) = parts(x);
    let mask = match kind {
        Nan => classify(a, l, f64::is_nan),
        Infinite => classify(a, l, f64::is_infinite),
        Finite => classify(a, l, f64::is_finite),
    }?;
    native_output((mask, x.shape().clone()))
});

cpu_kernels!(@bind internal_kernel ContainsNan (x) {
    let (a, l) = parts(x);
    Ok(contains_nan(a, l))
});

cpu_kernels!(@bind internal_kernel NanToNum (x, nan, posinf, neginf) {
    let (a, l) = parts(x);
    native_output((
        nan_to_num(a, l, nan, posinf, neginf)?,
        x.shape().clone(),
    ))
});

cpu_kernels!(@bind internal_kernel Logical (x, y, kind) {
    use crate::tensor::ops::internal_kernel::Logic::*;
    let (a, b) = (parts(x), parts(y));
    let mask = match kind {
        And => logical(a, b, |x, y| x && y),
        Or => logical(a, b, |x, y| x || y),
        Xor => logical(a, b, |x, y| x ^ y),
    }?;
    native_output((mask, x.shape().clone()))
});

cpu_kernels!(@bind internal_kernel ReduceTruth (x, dim, all, shape) {
    let (a, l) = parts(x);
    native_output((reduce_truth(a, l, dim, all, &shape)?, shape))
});

cpu_kernels!(@bind internal_kernel MaskSelect (x, y) {
    let values = mask_select(parts(x), parts(y))?;
    let shape = Shape::from(values.len());
    native_output((values, shape))
});

cpu_kernels!(@bind internal_kernel Argwhere (x) {
    let (a, l) = parts(x);
    argwhere(a, l).and_then(native_output)
});

cpu_kernels!(@bind internal_kernel VisitLabels<F: FnMut(usize, usize)> (x, classes, ignore, visit) {
    let (a, l) = parts(x);
    visit_labels(a, l, classes, ignore, visit)
});

cpu_kernels!(@bind internal_kernel CompareClose (x, y, tol, out) {
    compare_close(parts(x), parts(y), tol, out)
});
