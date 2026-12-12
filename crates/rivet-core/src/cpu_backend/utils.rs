use super::buffer::{AlignedBuffer, AlignedBufferBuilder};
use crate::ops::{BinaryOp, CmpOp, ReduceOp, UnaryOp};
use crate::storage::validate_layout_for_storage;
use crate::{DType, Error, Layout, Result, Shape, StridedIndex};

fn aligned_try_iter<T, I>(iter: I) -> Result<AlignedBuffer<T>>
where
    I: ExactSizeIterator<Item = Result<T>>,
{
    let mut builder = AlignedBufferBuilder::new(iter.len())?;
    for value in iter {
        builder.write_next(value?)?;
    }
    builder.finish()
}

fn aligned_one<T>(value: T) -> Result<AlignedBuffer<T>> {
    let mut builder = AlignedBufferBuilder::new(1)?;
    builder.write_next(value)?;
    builder.finish()
}

/// A typed view over storage whose layout has been checked once.
///
/// The backend iterators only produce offsets addressed by the validated
/// layout. Keeping the unchecked read here prevents bounds-check branches from
/// being repeated in every element of strided kernels.
pub(crate) struct ValidatedValues<'a, T> {
    values: &'a [T],
}

impl<'a, T: Copy> ValidatedValues<'a, T> {
    pub(crate) fn new(values: &'a [T], layout: &Layout) -> Result<Self> {
        validate_layout_for_storage(layout, values.len())?;
        Ok(Self { values })
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
        self.values
    }

    #[inline]
    pub(crate) fn block(&self, start: usize, len: usize) -> Result<&[T]> {
        let end = start.checked_add(len).ok_or(Error::StorageOutOfBounds)?;
        checked_slice(self.values, start, end)
    }

    #[inline]
    pub(crate) fn read(&self, index: usize) -> T {
        debug_assert!(index < self.values.len());
        // SAFETY: construction validates that every offset addressable by the
        // corresponding layout is within `values`. Callers pass offsets from
        // that layout's strided iterator or coordinate calculations.
        unsafe { *self.values.get_unchecked(index) }
    }
}

pub trait BinaryElement: Copy + Send + Sync + 'static {
    fn apply(op: BinaryOp, lhs: Self, rhs: Self) -> Result<Self>;
}

pub trait CmpElement: Copy + Send + Sync + 'static {
    fn compare(op: CmpOp, lhs: Self, rhs: Self) -> u8;
}

pub trait ReduceElement: Copy + Send + Sync + 'static {
    fn zero() -> Self;
    fn add(self, rhs: Self) -> Self;
    fn less(self, rhs: Self) -> bool;
    fn greater(self, rhs: Self) -> bool;
    fn to_f64(self) -> f64;
    fn from_f64(value: f64) -> Self;
    fn is_nan(self) -> bool {
        false
    }

    #[doc(hidden)]
    fn contiguous_extreme(first: Self, rest: &[Self], use_min: bool) -> Self {
        extreme_slice(first, rest, use_min)
    }
}

pub trait UnaryElement: Copy + Send + Sync + 'static {
    fn apply(op: UnaryOp, value: Self) -> Self;
}

macro_rules! impl_unsigned_element {
    ($ty:ty, $dtype:ident) => {
        impl BinaryElement for $ty {
            fn apply(op: BinaryOp, lhs: Self, rhs: Self) -> Result<Self> {
                Ok(match op {
                    BinaryOp::Add => lhs.wrapping_add(rhs),
                    BinaryOp::Sub => lhs.wrapping_sub(rhs),
                    BinaryOp::Mul => lhs.wrapping_mul(rhs),
                    BinaryOp::Div => {
                        if rhs == 0 {
                            return Err(Error::DivisionByZero {
                                dtype: DType::$dtype,
                            });
                        }
                        lhs.wrapping_div(rhs)
                    }
                    BinaryOp::Minimum => lhs.min(rhs),
                    BinaryOp::Maximum => lhs.max(rhs),
                })
            }
        }

        impl UnaryElement for $ty {
            fn apply(op: UnaryOp, value: Self) -> Self {
                match op {
                    UnaryOp::Neg => value.wrapping_neg(),
                    UnaryOp::Abs => value,
                }
            }
        }
    };
}

macro_rules! impl_signed_element {
    ($ty:ty, $dtype:ident) => {
        impl BinaryElement for $ty {
            fn apply(op: BinaryOp, lhs: Self, rhs: Self) -> Result<Self> {
                Ok(match op {
                    BinaryOp::Add => lhs.wrapping_add(rhs),
                    BinaryOp::Sub => lhs.wrapping_sub(rhs),
                    BinaryOp::Mul => lhs.wrapping_mul(rhs),
                    BinaryOp::Div => {
                        if rhs == 0 {
                            return Err(Error::DivisionByZero {
                                dtype: DType::$dtype,
                            });
                        }
                        lhs.wrapping_div(rhs)
                    }
                    BinaryOp::Minimum => lhs.min(rhs),
                    BinaryOp::Maximum => lhs.max(rhs),
                })
            }
        }

        impl UnaryElement for $ty {
            fn apply(op: UnaryOp, value: Self) -> Self {
                match op {
                    UnaryOp::Neg => value.wrapping_neg(),
                    UnaryOp::Abs => value.wrapping_abs(),
                }
            }
        }
    };
}

// Prefer the numeric operand over a single NaN. Use a deterministic
// signed-zero tie break on every floating storage type.
macro_rules! float_extreme {
    ($lhs:expr, $rhs:expr, $min:expr) => {{
        if $lhs.is_nan() {
            $rhs
        } else if $rhs.is_nan()
            || (if $min { $lhs < $rhs } else { $lhs > $rhs })
            || ($lhs == $rhs && $lhs.is_sign_negative() == $min)
        {
            $lhs
        } else {
            $rhs
        }
    }};
}

macro_rules! impl_float_element {
    ($ty:ty, $dtype:ident) => {
        impl BinaryElement for $ty {
            fn apply(op: BinaryOp, lhs: Self, rhs: Self) -> Result<Self> {
                Ok(match op {
                    BinaryOp::Add => lhs + rhs,
                    BinaryOp::Sub => lhs - rhs,
                    BinaryOp::Mul => lhs * rhs,
                    BinaryOp::Div => lhs / rhs,
                    BinaryOp::Minimum => float_extreme!(lhs, rhs, true),
                    BinaryOp::Maximum => float_extreme!(lhs, rhs, false),
                })
            }
        }

        impl UnaryElement for $ty {
            fn apply(op: UnaryOp, value: Self) -> Self {
                match op {
                    UnaryOp::Neg => -value,
                    UnaryOp::Abs => value.abs(),
                }
            }
        }
    };
}

impl_unsigned_element!(u8, U8);
impl_unsigned_element!(u32, U32);
impl_signed_element!(i16, I16);
impl_signed_element!(i32, I32);
impl_signed_element!(i64, I64);
impl_float_element!(f32, F32);
impl_float_element!(f64, F64);

macro_rules! impl_cmp_element {
    ($ty:ty) => {
        impl CmpElement for $ty {
            fn compare(op: CmpOp, lhs: Self, rhs: Self) -> u8 {
                match op {
                    CmpOp::Eq => u8::from(lhs == rhs),
                    CmpOp::Ne => u8::from(lhs != rhs),
                    CmpOp::Lt => u8::from(lhs < rhs),
                    CmpOp::Le => u8::from(lhs <= rhs),
                    CmpOp::Gt => u8::from(lhs > rhs),
                    CmpOp::Ge => u8::from(lhs >= rhs),
                }
            }
        }
    };
}

macro_rules! impl_reduce_int {
    ($ty:ty) => {
        impl ReduceElement for $ty {
            fn zero() -> Self {
                0
            }

            fn add(self, rhs: Self) -> Self {
                self.wrapping_add(rhs)
            }

            fn less(self, rhs: Self) -> bool {
                self < rhs
            }

            fn greater(self, rhs: Self) -> bool {
                self > rhs
            }

            fn to_f64(self) -> f64 {
                self as f64
            }

            fn from_f64(value: f64) -> Self {
                value as $ty
            }
        }
    };
}

macro_rules! impl_reduce_float {
    ($ty:ty $(, $kernel:path)?) => {
        impl ReduceElement for $ty {
            fn zero() -> Self {
                0.0
            }

            fn add(self, rhs: Self) -> Self {
                self + rhs
            }

            fn less(self, rhs: Self) -> bool {
                self < rhs
            }

            fn greater(self, rhs: Self) -> bool {
                self > rhs
            }

            fn to_f64(self) -> f64 {
                self as f64
            }

            fn from_f64(value: f64) -> Self {
                value as $ty
            }

            fn is_nan(self) -> bool {
                self.is_nan()
            }

            $(
                #[cfg(target_arch = "x86_64")]
                fn contiguous_extreme(first: Self, rest: &[Self], use_min: bool) -> Self {
                    $kernel(first, rest, use_min)
                }
            )?
        }
    };
}

impl_cmp_element!(u8);
impl_cmp_element!(u32);
impl_cmp_element!(i16);
impl_cmp_element!(i32);
impl_cmp_element!(i64);
impl_cmp_element!(f32);
impl_cmp_element!(f64);
impl_reduce_int!(u8);
impl_reduce_int!(u32);
impl_reduce_int!(i16);
impl_reduce_int!(i32);
impl_reduce_int!(i64);
impl_reduce_float!(f32, reduce_simd::f32_extreme);
impl_reduce_float!(f64);

impl BinaryElement for half::f16 {
    fn apply(op: BinaryOp, lhs: Self, rhs: Self) -> Result<Self> {
        Ok(match op {
            BinaryOp::Add => lhs + rhs,
            BinaryOp::Sub => lhs - rhs,
            BinaryOp::Mul => lhs * rhs,
            BinaryOp::Div => lhs / rhs,
            BinaryOp::Minimum => float_extreme!(lhs, rhs, true),
            BinaryOp::Maximum => float_extreme!(lhs, rhs, false),
        })
    }
}

impl CmpElement for half::f16 {
    fn compare(op: CmpOp, lhs: Self, rhs: Self) -> u8 {
        match op {
            CmpOp::Eq => u8::from(lhs == rhs),
            CmpOp::Ne => u8::from(lhs != rhs),
            CmpOp::Lt => u8::from(lhs < rhs),
            CmpOp::Le => u8::from(lhs <= rhs),
            CmpOp::Gt => u8::from(lhs > rhs),
            CmpOp::Ge => u8::from(lhs >= rhs),
        }
    }
}

impl ReduceElement for half::f16 {
    fn zero() -> Self {
        Self::from_f32(0.0)
    }

    fn add(self, rhs: Self) -> Self {
        self + rhs
    }

    fn less(self, rhs: Self) -> bool {
        self < rhs
    }

    fn greater(self, rhs: Self) -> bool {
        self > rhs
    }

    fn to_f64(self) -> f64 {
        self.to_f64()
    }

    fn from_f64(value: f64) -> Self {
        Self::from_f64(value)
    }

    fn is_nan(self) -> bool {
        self.is_nan()
    }
}

impl UnaryElement for half::f16 {
    fn apply(op: UnaryOp, value: Self) -> Self {
        match op {
            UnaryOp::Neg => -value,
            UnaryOp::Abs => half::f16::from_f32(value.to_f32().abs()),
        }
    }
}

impl BinaryElement for half::bf16 {
    fn apply(op: BinaryOp, lhs: Self, rhs: Self) -> Result<Self> {
        Ok(match op {
            BinaryOp::Add => lhs + rhs,
            BinaryOp::Sub => lhs - rhs,
            BinaryOp::Mul => lhs * rhs,
            BinaryOp::Div => lhs / rhs,
            BinaryOp::Minimum => float_extreme!(lhs, rhs, true),
            BinaryOp::Maximum => float_extreme!(lhs, rhs, false),
        })
    }
}

impl CmpElement for half::bf16 {
    fn compare(op: CmpOp, lhs: Self, rhs: Self) -> u8 {
        match op {
            CmpOp::Eq => u8::from(lhs == rhs),
            CmpOp::Ne => u8::from(lhs != rhs),
            CmpOp::Lt => u8::from(lhs < rhs),
            CmpOp::Le => u8::from(lhs <= rhs),
            CmpOp::Gt => u8::from(lhs > rhs),
            CmpOp::Ge => u8::from(lhs >= rhs),
        }
    }
}

impl ReduceElement for half::bf16 {
    fn zero() -> Self {
        Self::from_f32(0.0)
    }

    fn add(self, rhs: Self) -> Self {
        self + rhs
    }

    fn less(self, rhs: Self) -> bool {
        self < rhs
    }

    fn greater(self, rhs: Self) -> bool {
        self > rhs
    }

    fn to_f64(self) -> f64 {
        self.to_f64()
    }

    fn from_f64(value: f64) -> Self {
        Self::from_f64(value)
    }

    fn is_nan(self) -> bool {
        self.is_nan()
    }
}

impl UnaryElement for half::bf16 {
    fn apply(op: UnaryOp, value: Self) -> Self {
        match op {
            UnaryOp::Neg => -value,
            UnaryOp::Abs => half::bf16::from_f32(value.to_f32().abs()),
        }
    }
}

fn checked_slice<T>(data: &[T], start: usize, end: usize) -> Result<&[T]> {
    data.get(start..end).ok_or(Error::StorageOutOfBounds)
}

/// Find the longest suffix with a constant increment for every operand.
/// A zero increment repeats one value. Each outer offset is computed once
/// per run, even when the operands have different broadcast axes.
/// Callers validate equal shapes and storage bounds before traversal.
fn elementwise_runs<const N: usize>(
    layouts: [&Layout; N],
) -> (usize, [usize; N], [StridedIndex<'_>; N]) {
    let runs = layouts.map(|layout| layout.strided_suffix(0));
    // Equal shapes make the shortest compatible run a suffix of all others.
    let split = runs.iter().map(|r| r.0).max().unwrap_or(0);
    let len = runs.iter().map(|r| r.1).min().unwrap_or(1);
    (
        len,
        runs.map(|r| r.2),
        layouts.map(|layout| layout.block_offsets(split)),
    )
}

pub(super) fn map_pair<T: Copy, R: Copy, U: Copy>(
    lhs: &[T],
    lhs_layout: &Layout,
    rhs: &[R],
    rhs_layout: &Layout,
    apply: impl Fn(T, R) -> Result<U>,
) -> Result<AlignedBuffer<U>> {
    if lhs_layout.shape() != rhs_layout.shape() {
        return Err(Error::ShapeMismatchBinary {
            lhs: lhs_layout.dims().to_vec(),
            rhs: rhs_layout.dims().to_vec(),
        });
    }
    let lhs = ValidatedValues::new(lhs, lhs_layout)?;
    let rhs = ValidatedValues::new(rhs, rhs_layout)?;
    if let (Some((a, end_a)), Some((b, end_b))) = (
        lhs_layout.contiguous_offsets(),
        rhs_layout.contiguous_offsets(),
    ) {
        let left = checked_slice(lhs.as_slice(), a, end_a)?;
        let right = checked_slice(rhs.as_slice(), b, end_b)?;
        return aligned_try_iter(left.iter().zip(right).map(|(&x, &y)| apply(x, y)));
    }
    let mut out = AlignedBufferBuilder::new(lhs_layout.elem_count())?;
    let (len, [sa, sb], [left, right]) = elementwise_runs([lhs_layout, rhs_layout]);
    for (a, b) in left.zip(right) {
        match (sa, sb) {
            (1, 1) => {
                for (&x, &y) in lhs.block(a, len)?.iter().zip(rhs.block(b, len)?) {
                    out.write_next(apply(x, y)?)?;
                }
            }
            (1, 0) => {
                let y = rhs.read(b);
                for &x in lhs.block(a, len)? {
                    out.write_next(apply(x, y)?)?;
                }
            }
            (0, 1) => {
                let x = lhs.read(a);
                for &y in rhs.block(b, len)? {
                    out.write_next(apply(x, y)?)?;
                }
            }
            (0, 0) => out.extend_repeated(apply(lhs.read(a), rhs.read(b))?, len)?,
            _ => {
                for i in 0..len {
                    out.write_next(apply(lhs.read(a + i * sa), rhs.read(b + i * sb))?)?;
                }
            }
        }
    }
    out.finish()
}

pub(crate) fn binary_map<T: BinaryElement>(
    lhs: &[T],
    lhs_layout: &Layout,
    rhs: &[T],
    rhs_layout: &Layout,
    op: BinaryOp,
) -> Result<AlignedBuffer<T>> {
    // Keep the operation outside the inner loop for the common arithmetic
    // kernels. The division path retains dtype-specific error handling.
    match op {
        BinaryOp::Add => map_pair(lhs, lhs_layout, rhs, rhs_layout, |a, b| {
            T::apply(BinaryOp::Add, a, b)
        }),
        BinaryOp::Sub => map_pair(lhs, lhs_layout, rhs, rhs_layout, |a, b| {
            T::apply(BinaryOp::Sub, a, b)
        }),
        BinaryOp::Mul => map_pair(lhs, lhs_layout, rhs, rhs_layout, |a, b| {
            T::apply(BinaryOp::Mul, a, b)
        }),
        _ => map_pair(lhs, lhs_layout, rhs, rhs_layout, |a, b| T::apply(op, a, b)),
    }
}

pub(super) fn map_single<T: Copy, U: Copy>(
    values: &[T],
    layout: &Layout,
    apply: impl Fn(T) -> Result<U>,
) -> Result<AlignedBuffer<U>> {
    let values = ValidatedValues::new(values, layout)?;
    if let Some((start, end)) = layout.contiguous_offsets() {
        let slice = checked_slice(values.as_slice(), start, end)?;
        return aligned_try_iter(slice.iter().map(|&value| apply(value)));
    }
    let mut out = AlignedBufferBuilder::new(layout.elem_count())?;
    let (len, [step], [starts]) = elementwise_runs([layout]);
    for start in starts {
        if step == 0 {
            out.extend_repeated(apply(values.read(start))?, len)?;
        } else {
            for i in 0..len {
                out.write_next(apply(values.read(start + i * step))?)?;
            }
        }
    }
    out.finish()
}

pub(crate) fn binary_scalar_map<T: BinaryElement>(
    values: &[T],
    layout: &Layout,
    scalar: T,
    op: BinaryOp,
) -> Result<AlignedBuffer<T>> {
    map_single(values, layout, |v| T::apply(op, v, scalar))
}

pub(crate) fn unary_map<T: UnaryElement>(
    values: &[T],
    layout: &Layout,
    op: UnaryOp,
) -> Result<AlignedBuffer<T>> {
    map_single(values, layout, |v| Ok(T::apply(op, v)))
}

pub(crate) fn cmp_map<T: CmpElement>(
    lhs: &[T],
    lhs_layout: &Layout,
    rhs: &[T],
    rhs_layout: &Layout,
    op: CmpOp,
) -> Result<AlignedBuffer<u8>> {
    map_pair(lhs, lhs_layout, rhs, rhs_layout, |a, b| {
        Ok(T::compare(op, a, b))
    })
}

pub(crate) fn cmp_scalar_map<T: CmpElement>(
    values: &[T],
    layout: &Layout,
    scalar: T,
    op: CmpOp,
) -> Result<AlignedBuffer<u8>> {
    map_single(values, layout, |v| Ok(T::compare(op, v, scalar)))
}

pub(crate) fn where_map<T: Copy>(
    condition: &[u8],
    condition_layout: &Layout,
    on_true: &[T],
    true_layout: &Layout,
    on_false: &[T],
    false_layout: &Layout,
) -> Result<AlignedBuffer<T>> {
    for layout in [true_layout, false_layout] {
        if condition_layout.shape() != layout.shape() {
            return Err(Error::ShapeMismatchBinary {
                lhs: condition_layout.dims().to_vec(),
                rhs: layout.dims().to_vec(),
            });
        }
    }
    let condition = ValidatedValues::new(condition, condition_layout)?;
    let on_true = ValidatedValues::new(on_true, true_layout)?;
    let on_false = ValidatedValues::new(on_false, false_layout)?;
    let mut out = AlignedBufferBuilder::new(condition_layout.elem_count())?;
    let (len, [sc, st, sf], [conditions, t, f]) =
        elementwise_runs([condition_layout, true_layout, false_layout]);
    for ((c, a), b) in conditions.zip(t).zip(f) {
        if sc == 0 {
            if condition.read(c) != 0 {
                on_true.append_run(&mut out, a, len, st)?;
            } else {
                on_false.append_run(&mut out, b, len, sf)?;
            }
        } else {
            for i in 0..len {
                let x = on_true.read(a + i * st);
                let y = on_false.read(b + i * sf);
                out.write_next(if condition.read(c + i * sc) != 0 {
                    x
                } else {
                    y
                })?;
            }
        }
    }
    out.finish()
}

fn output_coordinates(dims: &[usize], mut index: usize) -> Vec<usize> {
    let mut coordinates = vec![0; dims.len()];
    for axis in (0..dims.len()).rev() {
        coordinates[axis] = index % dims[axis];
        index /= dims[axis];
    }
    coordinates
}

fn output_dims_for_dim(dims: &[usize], dim: usize, keepdim: bool) -> Vec<usize> {
    if keepdim {
        let mut output = dims.to_vec();
        output[dim] = 1;
        output
    } else {
        dims.iter()
            .enumerate()
            .filter_map(|(axis, &size)| (axis != dim).then_some(size))
            .collect()
    }
}

fn input_base_index(
    layout: &Layout,
    dim: usize,
    output_coordinates: &[usize],
    keepdim: bool,
) -> Result<usize> {
    let mut output_axis = 0;
    let mut index = layout.start_offset();
    for axis in 0..layout.dims().len() {
        if axis == dim {
            continue;
        }
        let coordinate = if keepdim {
            output_coordinates[axis]
        } else {
            let coordinate = output_coordinates[output_axis];
            output_axis += 1;
            coordinate
        };
        index = index
            .checked_add(
                coordinate
                    .checked_mul(layout.stride()[axis])
                    .ok_or(Error::StorageOutOfBounds)?,
            )
            .ok_or(Error::StorageOutOfBounds)?;
    }
    Ok(index)
}

fn select_extreme<T: ReduceElement>(current: T, candidate: T, use_min: bool) -> T {
    // NaN is sticky and the first NaN wins. This keeps min/max and argmin/argmax
    // deterministic while making accidental NaNs visible to callers.
    if current.is_nan() {
        return current;
    }
    if candidate.is_nan() {
        return candidate;
    }
    let better = if use_min {
        candidate.less(current)
    } else {
        candidate.greater(current)
    };
    if better { candidate } else { current }
}

fn reduce_contiguous_axis<T: Copy, U>(
    values: &ValidatedValues<'_, T>,
    layout: &Layout,
    dim: usize,
    output_len: usize,
    mut reduce: impl FnMut(&[T]) -> U,
) -> Result<Option<AlignedBuffer<U>>> {
    let len = layout.dims()[dim];
    if dim + 1 != layout.dims().len() || len == 0 || (len > 1 && layout.stride()[dim] != 1) {
        return Ok(None);
    }

    let mut output = AlignedBufferBuilder::new(output_len)?;
    if output_len == 0 {
        return output.finish().map(Some);
    }
    if let Some((start, end)) = layout.contiguous_offsets() {
        for row in checked_slice(values.as_slice(), start, end)?.chunks_exact(len) {
            output.write_next(reduce(row))?;
        }
    } else {
        let rows = StridedIndex::new(
            &layout.dims()[..dim],
            &layout.stride()[..dim],
            layout.start_offset(),
        );
        for start in rows {
            output.write_next(reduce(values.block(start, len)?))?;
        }
    }
    output.finish().map(Some)
}

#[inline]
pub(super) fn extreme_slice<T: ReduceElement>(first: T, rest: &[T], use_min: bool) -> T {
    rest.iter()
        .fold(first, |best, &item| select_extreme(best, item, use_min))
}

#[inline]
fn better_index_candidate<T: ReduceElement>(best: T, candidate: T, use_min: bool) -> bool {
    if best.is_nan() {
        false
    } else if candidate.is_nan() {
        true
    } else if use_min {
        candidate.less(best)
    } else {
        candidate.greater(best)
    }
}

pub(crate) fn reduce_map<T: ReduceElement>(
    values: &[T],
    layout: &Layout,
    dim: usize,
    keepdim: bool,
    op: ReduceOp,
) -> Result<AlignedBuffer<T>> {
    if dim >= layout.dims().len() {
        return Err(Error::InvalidDim {
            dim,
            rank: layout.dims().len(),
        });
    }
    let output_dims = output_dims_for_dim(layout.dims(), dim, keepdim);
    let output_len = Shape::from(output_dims.clone()).checked_elem_count()?;
    let reduce_len = layout.dims()[dim];
    if reduce_len == 0 && matches!(op, ReduceOp::Min | ReduceOp::Max) {
        return Err(Error::EmptyReduction {
            op: if op == ReduceOp::Min { "min" } else { "max" },
            dim,
        });
    }
    let values = ValidatedValues::new(values, layout)?;
    if let Some(output) = match op {
        ReduceOp::Sum => reduce_contiguous_axis(&values, layout, dim, output_len, |row| {
            row.iter().copied().fold(T::zero(), T::add)
        })?,
        ReduceOp::Min | ReduceOp::Max => {
            let use_min = op == ReduceOp::Min;
            reduce_contiguous_axis(&values, layout, dim, output_len, |row| {
                T::contiguous_extreme(row[0], &row[1..], use_min)
            })?
        }
        ReduceOp::ArgMin | ReduceOp::ArgMax => unreachable!("arg reductions use arg_reduce_map"),
    } {
        return Ok(output);
    }
    let mut builder = AlignedBufferBuilder::new(output_len)?;
    for output_index in 0..output_len {
        let coordinates = output_coordinates(&output_dims, output_index);
        let base = input_base_index(layout, dim, &coordinates, keepdim)?;
        match op {
            ReduceOp::Sum => {
                let mut value = T::zero();
                for offset in 0..reduce_len {
                    let index = base
                        .checked_add(
                            offset
                                .checked_mul(layout.stride()[dim])
                                .ok_or(Error::StorageOutOfBounds)?,
                        )
                        .ok_or(Error::StorageOutOfBounds)?;
                    value = value.add(values.read(index));
                }
                builder.write_next(value)?;
            }
            ReduceOp::Min | ReduceOp::Max => {
                let use_min = op == ReduceOp::Min;
                let first = values.read(base);
                let mut value = first;
                for offset in 1..reduce_len {
                    let index = base
                        .checked_add(
                            offset
                                .checked_mul(layout.stride()[dim])
                                .ok_or(Error::StorageOutOfBounds)?,
                        )
                        .ok_or(Error::StorageOutOfBounds)?;
                    value = select_extreme(value, values.read(index), use_min);
                }
                builder.write_next(value)?;
            }
            ReduceOp::ArgMin | ReduceOp::ArgMax => {
                unreachable!("arg reductions use arg_reduce_map")
            }
        }
    }
    builder.finish()
}

pub(crate) fn arg_reduce_map<T: ReduceElement>(
    values: &[T],
    layout: &Layout,
    dim: usize,
    keepdim: bool,
    op: ReduceOp,
) -> Result<AlignedBuffer<i64>> {
    if dim >= layout.dims().len() {
        return Err(Error::InvalidDim {
            dim,
            rank: layout.dims().len(),
        });
    }
    let output_dims = output_dims_for_dim(layout.dims(), dim, keepdim);
    let output_len = Shape::from(output_dims.clone()).checked_elem_count()?;
    let reduce_len = layout.dims()[dim];
    if reduce_len == 0 {
        return Err(Error::EmptyReduction {
            op: if op == ReduceOp::ArgMin {
                "argmin"
            } else {
                "argmax"
            },
            dim,
        });
    }
    let values = ValidatedValues::new(values, layout)?;
    let use_min = op == ReduceOp::ArgMin;
    if let Some(output) = reduce_contiguous_axis(&values, layout, dim, output_len, |row| {
        let mut best_index = 0;
        let mut best = row[0];
        for (offset, &candidate) in row[1..].iter().enumerate() {
            if better_index_candidate(best, candidate, use_min) {
                best = candidate;
                best_index = offset + 1;
            }
        }
        best_index as i64
    })? {
        return Ok(output);
    }
    let mut builder = AlignedBufferBuilder::new(output_len)?;
    for output_index in 0..output_len {
        let coordinates = output_coordinates(&output_dims, output_index);
        let base = input_base_index(layout, dim, &coordinates, keepdim)?;
        let mut best_index = 0usize;
        let mut best = values.read(base);
        for offset in 1..reduce_len {
            let index = base
                .checked_add(
                    offset
                        .checked_mul(layout.stride()[dim])
                        .ok_or(Error::StorageOutOfBounds)?,
                )
                .ok_or(Error::StorageOutOfBounds)?;
            let candidate = values.read(index);
            if better_index_candidate(best, candidate, use_min) {
                best = candidate;
                best_index = offset;
            }
        }
        builder.write_next(best_index as i64)?;
    }
    builder.finish()
}

pub(crate) fn reduce_all_map<T: ReduceElement>(
    values: &[T],
    layout: &Layout,
    op: ReduceOp,
) -> Result<AlignedBuffer<T>> {
    let values = ValidatedValues::new(values, layout)?;
    match op {
        ReduceOp::Sum => {
            let mut value = T::zero();
            for index in layout.strided_index() {
                value = value.add(values.read(index));
            }
            aligned_one(value)
        }
        ReduceOp::Min | ReduceOp::Max => {
            let mut indices = layout.strided_index();
            let first_index = indices.next().ok_or(Error::EmptyReduction {
                op: if op == ReduceOp::Min {
                    "min_all"
                } else {
                    "max_all"
                },
                dim: 0,
            })?;
            let mut value = values.read(first_index);
            let use_min = op == ReduceOp::Min;
            for index in indices {
                value = select_extreme(value, values.read(index), use_min);
            }
            aligned_one(value)
        }
        ReduceOp::ArgMin | ReduceOp::ArgMax => {
            unreachable!("arg reductions are dimension-only")
        }
    }
}

pub(crate) fn mean_map<T: ReduceElement + crate::WithDType>(
    values: &[T],
    layout: &Layout,
    dim: usize,
    keepdim: bool,
) -> Result<AlignedBuffer<T>> {
    reduce_f64_map(values, layout, dim, keepdim, false)
}

pub(crate) fn var_map<T: ReduceElement + crate::WithDType>(
    values: &[T],
    layout: &Layout,
    dim: usize,
    keepdim: bool,
) -> Result<AlignedBuffer<T>> {
    reduce_f64_map(values, layout, dim, keepdim, true)
}

// Recover a finite F64 variance if the unscaled sum or its squared
// residuals overflowed, or a common origin obscures a small spread.
fn sample_variance<T: ReduceElement + crate::WithDType>(
    row: impl Iterator<Item = T>,
    width: usize,
    mean: f64,
    squared_error: f64,
) -> f64 {
    if T::DTYPE == DType::F64
        && (!squared_error.is_normal()
            || squared_error < mean.abs() * mean.abs() * f64::EPSILON * width as f64)
    {
        return super::reductions::scaled_moments(row.map(ReduceElement::to_f64), width, 1, false)
            .0;
    }
    squared_error / (width - 1) as f64
}

fn reduce_f64_map<T: ReduceElement + crate::WithDType>(
    values: &[T],
    layout: &Layout,
    dim: usize,
    keepdim: bool,
    variance: bool,
) -> Result<AlignedBuffer<T>> {
    if dim >= layout.dims().len() {
        return Err(Error::InvalidDim {
            dim,
            rank: layout.dims().len(),
        });
    }
    let output_dims = output_dims_for_dim(layout.dims(), dim, keepdim);
    let output_len = Shape::from(output_dims.clone()).checked_elem_count()?;
    let reduce_len = layout.dims()[dim];
    if reduce_len == 0 {
        return Err(Error::EmptyReduction {
            op: if variance { "var" } else { "mean" },
            dim,
        });
    }
    if variance && reduce_len < 2 {
        return Err(Error::InvalidReduction {
            op: "var",
            dim,
            minimum: 2,
            actual: reduce_len,
        });
    }
    let values = ValidatedValues::new(values, layout)?;
    if let Some(output) = reduce_contiguous_axis(&values, layout, dim, output_len, |row| {
        let sum = row.iter().fold(0.0, |sum, &value| sum + value.to_f64());
        let mean = sum / reduce_len as f64;
        let value = if variance {
            let squared_error = row.iter().fold(0.0, |sum, &value| {
                let delta = value.to_f64() - mean;
                sum + delta * delta
            });
            sample_variance(row.iter().copied(), reduce_len, mean, squared_error)
        } else {
            mean
        };
        T::from_f64(value)
    })? {
        return Ok(output);
    }
    let mut builder = AlignedBufferBuilder::new(output_len)?;
    for output_index in 0..output_len {
        let coordinates = output_coordinates(&output_dims, output_index);
        let base = input_base_index(layout, dim, &coordinates, keepdim)?;
        let mut sum = 0.0;
        for offset in 0..reduce_len {
            let index = base
                .checked_add(
                    offset
                        .checked_mul(layout.stride()[dim])
                        .ok_or(Error::StorageOutOfBounds)?,
                )
                .ok_or(Error::StorageOutOfBounds)?;
            sum += values.read(index).to_f64();
        }
        let mean = sum / reduce_len as f64;
        let value = if variance {
            let mut squared_error = 0.0;
            for offset in 0..reduce_len {
                let index = base
                    .checked_add(
                        offset
                            .checked_mul(layout.stride()[dim])
                            .ok_or(Error::StorageOutOfBounds)?,
                    )
                    .ok_or(Error::StorageOutOfBounds)?;
                let delta = values.read(index).to_f64() - mean;
                squared_error += delta * delta;
            }
            sample_variance(
                (0..reduce_len).map(|offset| values.read(base + offset * layout.stride()[dim])),
                reduce_len,
                mean,
                squared_error,
            )
        } else {
            mean
        };
        builder.write_next(T::from_f64(value))?;
    }
    builder.finish()
}

pub(crate) fn mean_all_map<T: ReduceElement>(
    values: &[T],
    layout: &Layout,
) -> Result<AlignedBuffer<T>> {
    let values = ValidatedValues::new(values, layout)?;
    let mut count = 0usize;
    let mut sum = 0.0;
    for index in layout.strided_index() {
        sum += values.read(index).to_f64();
        count += 1;
    }
    if count == 0 {
        return Err(Error::EmptyReduction {
            op: "mean_all",
            dim: 0,
        });
    }
    aligned_one(T::from_f64(sum / count as f64))
}

impl<T: Copy> ValidatedValues<'_, T> {
    #[inline]
    pub(crate) fn append_run(
        &self,
        output: &mut AlignedBufferBuilder<T>,
        start: usize,
        len: usize,
        step: usize,
    ) -> Result<()> {
        match step {
            1 => output.extend_from_slice(self.block(start, len)?),
            0 => output.extend_repeated(self.read(start), len),
            _ => output.extend_exact((0..len).map(|i| self.read(start + i * step))),
        }
    }

    /// Append a sequence of runs in logical order. Offsets must
    /// come from the validated layout, possibly restricted to a subview.
    pub(crate) fn append_blocks(
        &self,
        output: &mut AlignedBufferBuilder<T>,
        starts: impl ExactSizeIterator<Item = usize>,
        len: usize,
        step: usize,
    ) -> Result<()> {
        if len == 1 {
            output.extend_exact(starts.map(|offset| self.read(offset)))
        } else {
            for start in starts {
                self.append_run(output, start, len, step)?;
            }
            Ok(())
        }
    }

    pub(crate) fn append_layout(
        &self,
        output: &mut AlignedBufferBuilder<T>,
        layout: &Layout,
    ) -> Result<()> {
        if let Some((start, end)) = layout.contiguous_offsets() {
            return output.extend_from_slice(checked_slice(self.values, start, end)?);
        }
        if layout.elem_count() == 0 {
            return Ok(());
        }
        let (split, len, step) = layout.strided_suffix(0);
        self.append_blocks(output, layout.block_offsets(split), len, step)
    }
}

pub(crate) fn copy_logical<T: Copy>(values: &[T], layout: &Layout) -> Result<AlignedBuffer<T>> {
    let values = ValidatedValues::new(values, layout)?;
    let mut output = AlignedBufferBuilder::new(layout.elem_count())?;
    values.append_layout(&mut output, layout)?;
    output.finish()
}

pub(crate) fn cat_map<T: Copy>(
    inputs: &[(&[T], &Layout)],
    output_shape: &[usize],
    dim: usize,
    output: &mut AlignedBufferBuilder<T>,
) -> Result<()> {
    if dim >= output_shape.len() {
        return Err(Error::InvalidConcatDim {
            dim,
            rank: output_shape.len(),
        });
    }
    if output_shape.contains(&0) {
        return Ok(());
    }
    let outer = crate::shape::checked_element_count(&output_shape[..dim])?;
    let mut runs = Vec::with_capacity(inputs.len());
    for &(values, layout) in inputs {
        let values = ValidatedValues::new(values, layout)?;
        if layout.dims().get(dim) == Some(&0) {
            continue;
        }
        // Even a dense input must stop at each prefix of the concat axis.
        let (split, len, step) = layout.strided_suffix(dim);
        let offsets = layout.block_offsets(split);
        let per_prefix = offsets.len() / outer;
        runs.push((values, offsets, len, step, per_prefix));
    }
    for _ in 0..outer {
        for (values, offsets, len, step, per_prefix) in &mut runs {
            values.append_blocks(output, offsets.by_ref().take(*per_prefix), *len, *step)?;
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
mod reduce_simd {
    use super::extreme_slice;
    use std::arch::x86_64::{
        __m256, _CMP_UNORD_Q, _mm256_cmp_ps, _mm256_loadu_ps, _mm256_max_ps, _mm256_min_ps,
        _mm256_movemask_ps, _mm256_set1_ps, _mm256_storeu_ps,
    };

    pub(super) fn f32_extreme(first: f32, rest: &[f32], use_min: bool) -> f32 {
        if rest.len() >= 63 && std::arch::is_x86_feature_detected!("avx") {
            // SAFETY: AVX was detected and the input is a valid shared slice.
            unsafe {
                if use_min {
                    avx_extreme::<true>(first, rest)
                } else {
                    avx_extreme::<false>(first, rest)
                }
            }
        } else {
            extreme_slice(first, rest, use_min)
        }
    }

    #[target_feature(enable = "avx")]
    unsafe fn avx_extreme<const MIN: bool>(first: f32, rest: &[f32]) -> f32 {
        if first.is_nan() {
            return first;
        }

        let (vectors, tail) = rest.as_chunks::<8>();
        let mut best: __m256 = _mm256_set1_ps(first);
        for vector in vectors {
            // SAFETY: the array contains eight readable elements. Alignment is optional.
            let values = unsafe { _mm256_loadu_ps(vector.as_ptr()) };
            let nan_mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(values, values));
            if nan_mask != 0 {
                return vector[nan_mask.trailing_zeros() as usize];
            }
            best = if MIN {
                _mm256_min_ps(best, values)
            } else {
                _mm256_max_ps(best, values)
            };
        }

        let mut lanes = [0.0; 8];
        // SAFETY: the destination contains eight writable elements.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), best) };
        let result = extreme_slice(extreme_slice(first, &lanes, MIN), tail, MIN);

        // The scalar reduction retains the first zero on ties, including its sign.
        if result == 0.0 {
            if first == 0.0 {
                first
            } else {
                rest.iter()
                    .copied()
                    .find(|&value| value == 0.0)
                    .unwrap_or(result)
            }
        } else {
            result
        }
    }
}
